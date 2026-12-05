"""Analysis 1, step 5: validate analysis/data/chip_results.parquet against each run's metrics.json.

For every run x eval set:
- chip and event counts, against metrics.json and against the expected counts in docs/STATUS.md;
- per-event IoU and F1, macro IoU and micro IoU, against metrics.json
  (acceptance: max |diff| < 1e-6);
- 95% CI bounds (seeded event bootstrap here vs the unseeded one in metrics.json): size of the
  difference only, no acceptance test;
- total n_pred_ignore (valid pixels predicted 0, outside TP/FP/FN/TN);
- number of empty-union events, and macro IoU under empty_policy legacy_zero and exclude.

Per hazard: share of chips with null country / place / continent / geo_bucket.

Mismatches are reported, never patched. Writes analysis/reports/01_validation.md and
analysis/tables/01_validation.csv.

    python analysis/02_validate_chip_results.py      # from the repo root, env `lora`
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.lib import io as A  # noqa: E402
from analysis.lib import metrics as M  # noqa: E402

HERE = Path(__file__).resolve().parent
TABLE = HERE / "data" / "chip_results.parquet"
REPORT = HERE / "reports" / "01_validation.md"
CSV = HERE / "tables" / "01_validation.csv"
TOL = 1e-6
# docs/STATUS.md, "How to read the numbers": (chips, events)
EXPECTED = {("Flooded", "test"): (959, 245), ("Flooded", "ood"): (68, 21),
            ("Burnt", "test"): (923, 280), ("Burnt", "ood"): (71, 22)}
NULL_COLS = ("country", "place", "continent", "geo_bucket")


def validate(reg: dict, chips: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for run in reg["runs"]:
        for eval_set in ("test", "ood"):
            sub = chips[(chips.run_key == run["key"]) & (chips.eval_set == eval_set)]
            ref = A.eval_info(reg, run, eval_set)["metrics"]
            pe = M.event_counts(sub)
            exp_chips, exp_events = EXPECTED[(run["hazard"], eval_set)]
            ref_events, our_events = set(ref["per_event"]), set(pe.index)
            common = sorted(ref_events & our_events)
            d_iou = [abs(pe.loc[e, "IoU"] - ref["per_event"][e]["IoU"]) for e in common]
            d_f1 = [abs(pe.loc[e, "F1"] - ref["per_event"][e]["F1"]) for e in common]
            macro_legacy = M.macro(pe, "IoU", "legacy_zero")
            macro_excl = M.macro(pe, "IoU", "exclude")
            lo, hi = M.event_bootstrap_ci(pe, "IoU", "legacy_zero")
            ref_lo, ref_hi = ref["macro_ci"]["IoU"]
            r = {
                "run_key": run["key"], "hazard": run["hazard"], "encoder": run["encoder"],
                "variant": run["variant"], "run_id": run["run_id"], "appendix": run["appendix"],
                "eval_set": eval_set,
                "n_chips": len(sub), "n_chips_json": ref["n_chips"], "n_chips_expected": exp_chips,
                "n_events": len(pe), "n_events_json": ref["n_events"], "n_events_expected": exp_events,
                "events_only_json": len(ref_events - our_events), "events_only_ours": len(our_events - ref_events),
                "max_diff_event_iou": max(d_iou) if d_iou else np.nan,
                "max_diff_event_f1": max(d_f1) if d_f1 else np.nan,
                "macro_iou": macro_legacy, "macro_iou_json": ref["macro"]["IoU"],
                "diff_macro_iou": abs(macro_legacy - ref["macro"]["IoU"]),
                "micro_iou": M.micro(sub)["IoU"], "micro_iou_json": ref["micro"]["IoU"],
                "diff_micro_iou": abs(M.micro(sub)["IoU"] - ref["micro"]["IoU"]),
                "ci_low": lo, "ci_high": hi, "ci_low_json": ref_lo, "ci_high_json": ref_hi,
                "diff_ci_max": max(abs(lo - ref_lo), abs(hi - ref_hi)),
                "n_pred_ignore": int(sub["n_pred_ignore"].sum()), "n_valid": int(sub["n_valid"].sum()),
                "n_empty_union_events": int(pe["empty_union"].sum()),
                "macro_iou_legacy_zero": macro_legacy, "macro_iou_exclude": macro_excl,
            }
            r["counts_ok"] = (r["n_chips"] == r["n_chips_json"] == exp_chips
                              and r["n_events"] == r["n_events_json"] == exp_events
                              and r["events_only_json"] == 0 and r["events_only_ours"] == 0)
            r["metrics_ok"] = bool(r["max_diff_event_iou"] < TOL and r["max_diff_event_f1"] < TOL
                                   and r["diff_macro_iou"] < TOL and r["diff_micro_iou"] < TOL)
            rows.append(r)
    return pd.DataFrame(rows)


def null_shares(chips: pd.DataFrame) -> pd.DataFrame:
    """Share of distinct chips with a null value, per hazard x eval set."""
    uniq = chips.drop_duplicates(["hazard", "eval_set", "chip_id"])
    out = uniq.groupby(["hazard", "eval_set"], observed=True)[list(NULL_COLS)].agg(lambda s: s.isna().mean())
    out["n_chips"] = uniq.groupby(["hazard", "eval_set"], observed=True).size()
    return out.reset_index()


def fmt(x, nd=4):
    if isinstance(x, (bool, np.bool_)):
        return "yes" if x else "**NO**"
    if isinstance(x, float):
        return "nan" if np.isnan(x) else (f"{x:.1e}" if 0 < abs(x) < 1e-3 else f"{x:.{nd}f}")
    return str(x)


def md_table(df: pd.DataFrame, cols: list[str], headers: list[str]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def write_report(v: pd.DataFrame, nulls: pd.DataFrame) -> str:
    n = len(v)
    n_counts_ok, n_metrics_ok = int(v.counts_ok.sum()), int(v.metrics_ok.sum())
    worst = v[["max_diff_event_iou", "max_diff_event_f1", "diff_macro_iou", "diff_micro_iou"]].max().max()
    n_empty = int(v.n_empty_union_events.sum())
    v = v.assign(label=[f"{k} (appendix)" if a else str(k) for k, a in zip(v.run_key, v.appendix)])
    out = [
        "# Analysis 1 validation: chip_results.parquet vs metrics.json",
        "",
        "_Generated by `python analysis/02_validate_chip_results.py` from "
        "`analysis/data/chip_results.parquet` (built by `analysis/01_build_chip_results.py`). "
        "Do not edit by hand._",
        "",
        "## Summary",
        "",
        f"The table covers {v.run_key.nunique()} runs ({int((~v.appendix).sum() / 2)} canonical, "
        f"{int(v.appendix.sum() / 2)} appendix) on two eval sets, {n} run × eval-set pairs in all. "
        f"Chip and event counts match both `metrics.json` and the counts in `docs/STATUS.md` for "
        f"{n_counts_ok} of {n} pairs. Per-event IoU and F1, macro IoU and micro IoU rebuilt from the "
        f"rasters match `metrics.json` within {TOL:g} for {n_metrics_ok} of {n} pairs; the largest "
        f"absolute difference anywhere is {worst:.1e}. "
        + ("All acceptance checks pass. " if n_counts_ok == n_metrics_ok == n else
           "Some checks fail; see the tables below. Nothing has been patched. ")
        + f"Across all pairs there are {n_empty} empty-union events (an event with no damaged pixel "
          "in the label and none predicted).",
        "",
        "## Counts and metric agreement",
        "",
        "Event and chip counts are ours / metrics.json / STATUS.md. Differences are absolute. "
        "Macro and micro are IoU of the damaged class.",
        "",
        md_table(v.assign(chips=v.n_chips.astype(str) + " / " + v.n_chips_json.astype(str) + " / " + v.n_chips_expected.astype(str),
                          events=v.n_events.astype(str) + " / " + v.n_events_json.astype(str) + " / " + v.n_events_expected.astype(str)),
                 ["label", "eval_set", "chips", "events", "max_diff_event_iou", "max_diff_event_f1",
                  "macro_iou", "diff_macro_iou", "micro_iou", "diff_micro_iou", "counts_ok", "metrics_ok"],
                 ["Run", "Eval", "Chips", "Events", "max Δ event IoU", "max Δ event F1",
                  "Macro IoU", "Δ macro", "Micro IoU", "Δ micro", "Counts OK", "Metrics OK"]),
        "",
        "## Confidence intervals",
        "",
        "`metrics.json` used an unseeded 2,000-draw percentile event bootstrap; this table uses the same "
        "method with seed 0, so the bounds differ by bootstrap noise only. No acceptance test applies. "
        f"The largest bound difference is {v.diff_ci_max.max():.4f} (median {v.diff_ci_max.median():.4f}).",
        "",
        md_table(v, ["label", "eval_set", "ci_low", "ci_high", "ci_low_json", "ci_high_json", "diff_ci_max"],
                 ["Run", "Eval", "CI low (ours)", "CI high (ours)", "CI low (json)", "CI high (json)", "max |Δ bound|"]),
        "",
        "## Empty-union events and valid pixels predicted ignore",
        "",
        "Under `legacy_zero` (the `utils.py` behaviour, used in `metrics.json`) an empty-union event "
        "scores IoU 0 and stays in the macro mean; under `exclude` it is dropped. `n_pred_ignore` counts "
        "valid pixels predicted class 0; they fall outside TP/FP/FN/TN in both this table and "
        "`metrics.json`.",
        "",
        md_table(v.assign(pred_ignore_share=v.n_pred_ignore / v.n_valid),
                 ["label", "eval_set", "n_empty_union_events", "macro_iou_legacy_zero", "macro_iou_exclude",
                  "n_pred_ignore", "pred_ignore_share"],
                 ["Run", "Eval", "Empty-union events", "Macro IoU (legacy_zero)", "Macro IoU (exclude)",
                  "n_pred_ignore", "Share of valid px"]),
        "",
        "## Missing geography metadata",
        "",
        "Share of distinct chips with a null value, per hazard and eval set (manifest columns).",
        "",
        md_table(nulls, ["hazard", "eval_set", "n_chips", *NULL_COLS],
                 ["Hazard", "Eval", "Chips", *NULL_COLS]),
        "",
    ]
    return "\n".join(out)


def main() -> None:
    reg = A.load_registry()
    chips = pd.read_parquet(TABLE)
    v = validate(reg, chips)
    nulls = null_shares(chips)
    CSV.parent.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    v.to_csv(CSV, index=False)
    REPORT.write_text(write_report(v, nulls))
    print(f"counts ok {int(v.counts_ok.sum())}/{len(v)}, metrics ok {int(v.metrics_ok.sum())}/{len(v)}, "
          f"empty-union events {int(v.n_empty_union_events.sum())}")
    print(f"wrote {REPORT} and {CSV}")


if __name__ == "__main__":
    main()
