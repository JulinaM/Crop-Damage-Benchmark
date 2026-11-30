"""
Download AlphaEarth Foundations annual embeddings for every AgDamage chip.

AlphaEarth is only released as precomputed output -- the Earth Engine
collection GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL: one 64-dim embedding per
10 m pixel per calendar year (bands A00..A63, unit-length vectors). The model
weights are not public, so the benchmark uses these embeddings as the output
of a frozen encoder.

For a chip whose event starts in year Y this fetches year Y-1 ("before") and
year Y ("after"), resampled onto the chip's own grid (CRS, transform and size
read from its label.tif), so embeddings line up pixel-for-pixel with the label.

Output, one file per chip per year:
    <data_root>/<hazard>/alphaearth/<year>/<chip_id>.tif
int8, 64 bands, value = round(embedding * 127). Dequantize with value / 127.
Files are written atomically, so the script can be rerun to resume; years not
(yet) published in the collection are skipped and listed in fetch_summary.json.

    python3 dataset_construction/fetch_alphaearth.py --project <gcp-project-id>
    python3 dataset_construction/fetch_alphaearth.py --project <id> --limit 4   # smoke test
"""
import argparse
import json
import logging
import os
import random
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import ee
import numpy as np
import pandas as pd
import rasterio
from rasterio.io import MemoryFile

COLLECTION = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
BANDS = [f"A{i:02d}" for i in range(64)]
LOGGER = logging.getLogger("fetch_alphaearth")


def chip_grids(hazard_dir: Path, manifest: pd.DataFrame) -> dict[str, dict]:
    """CRS, transform and shape of every chip, read from its label.tif (one
    pass over each shard tar, label members only)."""
    grids = {}
    for (split, shard), rows in manifest.groupby(["split", "shard"]):
        wanted = set(rows["chip_id"])
        with tarfile.open(hazard_dir / "shards" / split / shard, "r") as tar:
            for member in tar:
                if not member.name.endswith(".label.tif"):
                    continue
                chip_id = member.name[: -len(".label.tif")]
                if chip_id not in wanted:
                    continue
                with MemoryFile(tar.extractfile(member).read()) as mf, mf.open() as src:
                    grids[chip_id] = {
                        "crs": src.crs.to_string(),
                        "transform": src.transform,
                        "height": src.height,
                        "width": src.width,
                        "bounds": tuple(src.bounds),
                    }
    return grids


def available_years(years: set[int]) -> set[int]:
    collection = ee.ImageCollection(COLLECTION)
    found = set()
    for year in sorted(years):
        if collection.filterDate(f"{year}-01-01", f"{year + 1}-01-01").limit(1).size().getInfo():
            found.add(year)
    return found


def fetch_one(grid: dict, year: int, out_path: Path, max_retries: int = 6) -> None:
    minx, miny, maxx, maxy = grid["bounds"]
    region = ee.Geometry.Rectangle([minx, miny, maxx, maxy], proj=grid["crs"], geodesic=False)
    image = (
        ee.ImageCollection(COLLECTION)
        .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        .filterBounds(region)
        .mosaic()
        .select(BANDS)
        .unmask(0)
        .multiply(127)
        .round()
        .clamp(-127, 127)
        .toInt8()
    )
    t = grid["transform"]
    request = {
        "expression": image,
        "fileFormat": "NUMPY_NDARRAY",
        "grid": {
            "dimensions": {"width": grid["width"], "height": grid["height"]},
            "affineTransform": {
                "scaleX": t.a, "shearX": t.b, "translateX": t.c,
                "shearY": t.d, "scaleY": t.e, "translateY": t.f,
            },
            "crsCode": grid["crs"],
        },
    }

    for attempt in range(max_retries):
        try:
            pixels = ee.data.computePixels(request)
            break
        except ee.EEException as exc:
            if attempt == max_retries - 1:
                raise
            wait = 2 ** attempt + random.random()
            LOGGER.warning("%s (%d): %s -- retrying in %.0fs", out_path.name, year, exc, wait)
            time.sleep(wait)

    data = np.stack([pixels[band] for band in BANDS]).astype(np.int8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(f".tmp{os.getpid()}.tif")
    profile = {
        "driver": "GTiff",
        "dtype": "int8",
        "count": len(BANDS),
        "height": grid["height"],
        "width": grid["width"],
        "crs": grid["crs"],
        "transform": t,
        "compress": "deflate",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    }
    with rasterio.open(tmp_path, "w", **profile) as dst:
        dst.write(data)
        dst.descriptions = tuple(BANDS)
        dst.update_tags(source=COLLECTION, year=str(year), dequantize="value / 127")
    tmp_path.rename(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", required=True, help="Earth Engine-enabled Google Cloud project ID")
    parser.add_argument("--data-root", default="/fs/ess/PGS0413/AgDamage_Benchmark_v2_resharded")
    parser.add_argument("--hazard", default="Flooded")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="only the first N chips (smoke test)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ee.Initialize(project=args.project)

    hazard_dir = Path(args.data_root) / args.hazard
    out_root = hazard_dir / "alphaearth"
    manifest = pd.read_parquet(hazard_dir / "manifest.parquet")
    if args.limit:
        manifest = manifest.head(args.limit)
    event_year = dict(zip(manifest["chip_id"], pd.to_datetime(manifest["event_date_start"]).dt.year))

    needed_years = {y for year in event_year.values() for y in (year - 1, year)}
    have_years = available_years(needed_years)
    LOGGER.info("Years needed: %s | published in %s: %s", sorted(needed_years), COLLECTION, sorted(have_years))

    jobs, skipped_year = [], []
    for chip_id, year in event_year.items():
        for y in (year - 1, year):
            if y not in have_years:
                skipped_year.append((chip_id, y))
            elif not (out_root / str(y) / f"{chip_id}.tif").exists():
                jobs.append((chip_id, y))
    LOGGER.info("%d chip-years to fetch, %d unavailable year(s) skipped", len(jobs), len(skipped_year))

    LOGGER.info("Reading chip grids from shard labels ...")
    grids = chip_grids(hazard_dir, manifest[manifest["chip_id"].isin({c for c, _ in jobs})])

    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(fetch_one, grids[chip_id], y, out_root / str(y) / f"{chip_id}.tif"): (chip_id, y)
            for chip_id, y in jobs
        }
        for n, future in enumerate(as_completed(futures), start=1):
            chip_id, y = futures[future]
            try:
                future.result()
            except Exception as exc:
                LOGGER.error("FAILED %s (%d): %s", chip_id, y, exc)
                failed.append((chip_id, y))
            if n % 100 == 0 or n == len(futures):
                LOGGER.info("%d/%d done, %d failed", n, len(futures), len(failed))

    summary = {
        "collection": COLLECTION,
        "years_published": sorted(have_years),
        "chips": len(event_year),
        "unavailable_year": [{"chip_id": c, "year": y} for c, y in skipped_year],
        "failed": [{"chip_id": c, "year": y} for c, y in failed],
    }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "fetch_summary.json").write_text(json.dumps(summary, indent=2))
    LOGGER.info("Wrote %s", out_root / "fetch_summary.json")


if __name__ == "__main__":
    main()
