"""Tests for analysis/lib/io.py: synthetic toys, plus one real-data smoke test (skipped when
the dataset root is not reachable)."""
import io as stdio
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

from analysis.lib import io as A
from analysis.lib import metrics as M

REMAP = {1: 2, 2: 1, 3: 0, 4: 0}


def write_tif(path, arr):
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                       dtype="uint8", crs="EPSG:32630", transform=from_origin(0, 0, 10, 10)) as dst:
        dst.write(arr.astype(np.uint8), 1)


class TestPrediction(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def test_crop(self):
        arr = np.zeros((672, 672), np.uint8)
        inner = np.random.default_rng(0).integers(0, 3, size=(512, 512)).astype(np.uint8)
        arr[80:592, 80:592] = inner
        write_tif(self.tmp / "p.tif", arr)
        np.testing.assert_array_equal(A.load_prediction(self.tmp / "p.tif"), inner)

    def test_nonzero_padding_raises(self):
        arr = np.zeros((672, 672), np.uint8)
        arr[0, 0] = 1
        write_tif(self.tmp / "p.tif", arr)
        with self.assertRaises(ValueError):
            A.load_prediction(self.tmp / "p.tif")

    def test_wrong_shape_raises(self):
        write_tif(self.tmp / "p.tif", np.zeros((512, 512), np.uint8))
        with self.assertRaises(ValueError):
            A.load_prediction(self.tmp / "p.tif")


class TestLoaderChips(unittest.TestCase):
    def test_filter_and_order(self):
        m = pd.DataFrame({
            "chip_id": ["c0", "c1", "c2", "c3", "c4", "c5"],
            "split": ["test", "train", "test", "test", "ood_holdout", "test"],
            "has_s1": [True, True, False, True, True, True],
        })
        path = Path(tempfile.mkdtemp()) / "manifest.parquet"
        m.to_parquet(path)
        chips = A.loader_chips(path, "test")
        self.assertEqual(chips["chip_id"].tolist(), ["c0", "c3", "c5"])
        self.assertEqual(chips.index.tolist(), [0, 1, 2])
        self.assertEqual(A.loader_chips(path, "test", require_s1=False)["chip_id"].tolist(),
                         ["c0", "c2", "c3", "c5"])


class TestLabel(unittest.TestCase):
    def test_remap_values(self):
        band = np.array([[1, 2, 3], [4, 255, 7]])
        np.testing.assert_array_equal(A.remap_label(band, REMAP), [[2, 1, 0], [0, 0, 0]])

    def test_load_label_from_tar(self):
        tmp = Path(tempfile.mkdtemp())
        band1 = np.array([[1, 2], [3, 255]], np.uint8)
        tif = tmp / "chipA.label.tif"
        with rasterio.open(tif, "w", driver="GTiff", height=2, width=2, count=2, dtype="uint8",
                           crs="EPSG:32630", transform=from_origin(0, 0, 10, 10)) as dst:
            dst.write(band1, 1)
            dst.write(np.full((2, 2), 9, np.uint8), 2)
        shard_dir = tmp / "Haz" / "shards" / "test"
        shard_dir.mkdir(parents=True)
        with tarfile.open(shard_dir / "s0.tar", "w") as t:
            t.add(tif, arcname="chipA.label.tif")
        row = pd.Series({"chip_id": "chipA", "shard": "s0.tar"})
        y = A.load_label(tmp, "Haz", "test", row, label_band=1, class_remap=REMAP)
        np.testing.assert_array_equal(y, [[2, 1], [0, 0]])


class TestSidecarFields(unittest.TestCase):
    def test_flood_and_burnt_keys(self):
        flood = {"imagery": {"s2_pre": {"date": "2019-12-25", "clear_frac": 0.9},
                             "s1_post": {"date": "2020-01-09", "pass": "ASCENDING", "rel_orbit": 120}},
                 "phenology": {"stage_at_flood": "dormant", "stage_agreement": 0.87, "flood_date": "2020-01-01"},
                 "qc": {"s1_usable": True, "s2_usable": False},
                 "provenance": {"n_independent": 1, "confirmed_by": ["GFM", "IFRC"]}}
        f = A.sidecar_fields(flood)
        self.assertEqual((f["hazard_date"], f["stage_at_event"], f["stage_agreement"]), ("2020-01-01", "dormant", 0.87))
        self.assertEqual((f["s2_pre_date"], f["s2_pre_clear_frac"], f["s1_post_date"], f["s1_rel_orbit"]),
                         ("2019-12-25", 0.9, "2020-01-09", 120))
        self.assertIsNone(f["s2_post_date"])
        self.assertEqual(f["provenance_confirmed_by"], "GFM;IFRC")
        burnt = {"phenology": {"stage_at_burn": "peak/maturity", "burn_date": "2020-02-01"}}
        b = A.sidecar_fields(burnt)
        self.assertEqual((b["hazard_date"], b["stage_at_event"]), ("2020-02-01", "peak/maturity"))
        self.assertIsNone(A.sidecar_fields({})["hazard_date"])


class TestIgnoreAgreement(unittest.TestCase):
    def test_pred_nonzero_on_ignore_raises(self):
        label = np.array([[0, 1], [2, 1]])
        with self.assertRaises(AssertionError):
            A.check_ignore_agreement(np.array([[1, 1], [2, 1]]), label, "x")

    def test_valid_pixel_predicted_zero_is_allowed(self):
        label = np.array([[0, 1], [2, 1]])
        A.check_ignore_agreement(np.array([[0, 0], [2, 1]]), label, "x")  # no raise


SMOKE_RUN, SMOKE_EVAL = "flood_unet", "ood"


def smoke_data_unavailable(registry_path=None):
    """Return a skip reason if anything the real-data test needs is missing, else None.
    Never raises: any missing or unreadable path becomes a skip reason."""
    try:
        reg = A.load_registry(registry_path)
        run = next(r for r in reg["runs"] if r["key"] == SMOKE_RUN)
        if not run["manifest"].is_file():
            return f"manifest not found: {run['manifest']}"
        info = A.eval_info(reg, run, SMOKE_EVAL)
        shards = info["data_root"] / run["hazard"] / "shards" / info["split"]
        if not shards.is_dir():
            return f"shard folder not found: {shards}"
        if not (info["folder"] / "geotiffs").is_dir():
            return f"prediction folder not found: {info['folder'] / 'geotiffs'}"
    except (OSError, StopIteration, KeyError, ValueError) as e:
        return f"real data not available: {type(e).__name__}: {e}"
    return None


class TestSmokeSkipLogic(unittest.TestCase):
    def test_missing_paths_give_skip_reason(self):
        tmp = Path(tempfile.mkdtemp())
        reg = tmp / "runs.yaml"
        reg.write_text(
            f"repo_root: {tmp}\n"
            f"manifests: {{Flooded: {tmp}/nope/manifest.parquet}}\n"
            "evals: {Flooded: {ood: {folder: ood_flood, split: ood_holdout}}}\n"
            "runs:\n  - {key: flood_unet, hazard: Flooded, run_dir: missing_run}\n")
        self.assertIsNotNone(smoke_data_unavailable(reg))           # run dir missing
        (tmp / "missing_run").mkdir()
        self.assertIn("manifest not found", smoke_data_unavailable(reg))
        self.assertIsNotNone(smoke_data_unavailable(tmp / "no_registry.yaml"))


class TestRealDataSmoke(unittest.TestCase):
    """U-Net Flood rx7ao3te, OOD set: counts rebuilt via io + metrics must reproduce metrics.json.
    Skipped (not failed) when the registry, run folder, manifest, shards or rasters are missing."""

    @classmethod
    def setUpClass(cls):
        reason = smoke_data_unavailable()
        if reason:
            raise unittest.SkipTest(reason)
        cls.reg = A.load_registry()
        cls.run_cfg = next(r for r in cls.reg["runs"] if r["key"] == SMOKE_RUN)

    def test_reproduces_metrics_json(self):
        info = A.eval_info(self.reg, self.run_cfg, "ood")
        rows = []
        for idx, row, pred, label in A.iter_eval_chips(self.reg, self.run_cfg, "ood"):
            rows.append({"chip_id": row["chip_id"], "event_id": row["event_id"], **M.confusion_counts(pred, label)})
        chips = pd.DataFrame(rows)
        ref = info["metrics"]
        self.assertEqual(len(chips), ref["n_chips"])
        pe = M.event_counts(chips)
        self.assertEqual(len(pe), ref["n_events"])
        for event_id, m in ref["per_event"].items():
            self.assertLess(abs(pe.loc[event_id, "IoU"] - m["IoU"]), 1e-6, msg=event_id)
            self.assertLess(abs(pe.loc[event_id, "F1"] - m["F1"]), 1e-6, msg=event_id)
        self.assertLess(abs(M.macro(pe) - ref["macro"]["IoU"]), 1e-6)
        self.assertLess(abs(M.micro(chips)["IoU"] - ref["micro"]["IoU"]), 1e-6)


if __name__ == "__main__":
    unittest.main()
