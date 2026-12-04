"""Metric computation for analysis/, mirroring crop_damage/models/utils.py exactly.

Classes: 0 = ignore, 1 = undamaged (negative), 2 = damaged (positive).

Counts (as `utils.calc_confusion_counts`, utils.py:213-232): only pixels whose label is not 0
are counted; TP/FP/FN/TN use classes 1-2 only. A valid pixel predicted 0 falls in none of
TP/FP/FN/TN; it is counted separately as `n_pred_ignore`.

Scores (as `utils.calc_epoch_metrics`, utils.py:111-130), with eps = 1e-7 placed as there:
    precision = TP / (TP + FP + eps)
    recall    = TP / (TP + FN + eps)
    F1        = 2 * precision * recall / (precision + recall + eps)
    IoU       = TP / (TP + FP + FN + eps)
    accuracy  = (TP + TN) / (TP + FP + TN + FN + eps)

Empty-union case. utils.py has no special case: an event with TP = FP = FN = 0 (no damaged
pixel in the label and none predicted) gets IoU = precision = recall = F1 = 0, not NaN, and
accuracy = TN / (TN + eps) ~ 1. The event stays in the event set and counts as 0 in the
event-macro mean. Per-event scores here always follow utils.py; what changes is which events
enter event-level means and bootstraps, chosen by `empty_policy`:
    "legacy_zero" (default) - keep empty-union events, scored 0, exactly as utils.py / metrics.json;
    "exclude"               - drop empty-union events from the mean / bootstrap.
In paired comparisons with "exclude", an event is dropped if it is an empty union for either
model, so both models are compared on the same events. Micro scores pool pixels and are not
affected by the policy.

Event metrics pool counts over an event's chips first, then score (as Evaluator.py).
Macro = unweighted mean over events; micro = scores of counts summed over all chips.
Bootstrap = percentile bootstrap over events, as utils.bootstrap_ci, but seeded by default.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-7  # utils.py writes `.1e-6`
IGNORE, NEG, POS = 0, 1, 2
COUNT_COLS = ("TP", "FP", "FN", "TN", "n_valid", "n_pred_ignore")
METRIC_NAMES = ("Accuracy", "Precision", "Recall", "F1", "IoU")
EMPTY_POLICIES = ("legacy_zero", "exclude")


def _check_policy(empty_policy: str) -> None:
    if empty_policy not in EMPTY_POLICIES:
        raise ValueError(f"empty_policy must be one of {EMPTY_POLICIES}, got {empty_policy!r}")


def confusion_counts(pred: np.ndarray, label: np.ndarray) -> dict[str, int]:
    """Pixel counts for one chip. `pred` and `label` are same-shape integer arrays."""
    pred = np.asarray(pred).astype(np.int64)
    label = np.asarray(label).astype(np.int64)
    if pred.shape != label.shape:
        raise ValueError(f"shape mismatch: pred {pred.shape} vs label {label.shape}")
    valid = label != IGNORE
    p, t = pred[valid], label[valid]
    return {
        "TP": int(((p == POS) & (t == POS)).sum()),
        "FP": int(((p == POS) & (t == NEG)).sum()),
        "FN": int(((p == NEG) & (t == POS)).sum()),
        "TN": int(((p == NEG) & (t == NEG)).sum()),
        "n_valid": int(valid.sum()),
        "n_pred_ignore": int((p == IGNORE).sum()),
    }


def scores(TP, FP, FN, TN) -> dict:
    """Accuracy, Precision, Recall, F1, IoU from counts; scalars or arrays (see module doc)."""
    TP, FP, FN, TN = (np.asarray(x, dtype=np.float64) for x in (TP, FP, FN, TN))
    accuracy = (TP + TN) / (TP + FP + TN + FN + EPS)
    precision = TP / (TP + FP + EPS)
    recall = TP / (TP + FN + EPS)
    f1 = (2 * precision * recall) / (precision + recall + EPS)
    iou = TP / (TP + FP + FN + EPS)
    out = {"Accuracy": accuracy, "Precision": precision, "Recall": recall, "F1": f1, "IoU": iou}
    return {k: (float(v) if v.ndim == 0 else v) for k, v in out.items()}


def event_counts(chips: pd.DataFrame, event_col: str = "event_id") -> pd.DataFrame:
    """Sum the count columns per event, then score each event. One row per event."""
    cols = [c for c in COUNT_COLS if c in chips.columns]
    per_event = chips.groupby(event_col, sort=True)[cols].sum()
    s = scores(per_event["TP"].to_numpy(), per_event["FP"].to_numpy(),
               per_event["FN"].to_numpy(), per_event["TN"].to_numpy())
    for name in METRIC_NAMES:
        per_event[name] = s[name]
    per_event["n_chips"] = chips.groupby(event_col, sort=True).size()
    per_event["empty_union"] = (per_event["TP"] + per_event["FP"] + per_event["FN"]) == 0
    return per_event


def _is_empty(per_event: pd.DataFrame) -> pd.Series:
    if "empty_union" in per_event.columns:
        return per_event["empty_union"].astype(bool)
    return (per_event["TP"] + per_event["FP"] + per_event["FN"]) == 0


def event_values(per_event: pd.DataFrame, metric: str = "IoU",
                 empty_policy: str = "legacy_zero") -> pd.Series:
    """Per-event metric values that enter event-level means and bootstraps under the policy."""
    _check_policy(empty_policy)
    values = per_event[metric]
    return values[~_is_empty(per_event)] if empty_policy == "exclude" else values


def macro(per_event: pd.DataFrame, metric: str = "IoU", empty_policy: str = "legacy_zero") -> float:
    """Unweighted mean over events. legacy_zero: empty-union events count as 0 (utils.py);
    exclude: they are left out. NaN if no event remains."""
    values = event_values(per_event, metric, empty_policy)
    return float(values.mean()) if len(values) else float("nan")


def event_bootstrap_ci(per_event: pd.DataFrame, metric: str = "IoU", empty_policy: str = "legacy_zero",
                       n_boot: int = 2000, ci: float = 0.95, seed: int | None = 0) -> tuple[float, float]:
    """Percentile event bootstrap of the macro mean, over the events kept by the policy."""
    return bootstrap_ci(event_values(per_event, metric, empty_policy).to_numpy(), n_boot, ci, seed)


def micro(chips: pd.DataFrame) -> dict:
    """Scores of the counts summed over all chips."""
    tot = chips[["TP", "FP", "FN", "TN"]].sum()
    return scores(tot["TP"], tot["FP"], tot["FN"], tot["TN"])


def bootstrap_ci(values, n_boot: int = 2000, ci: float = 0.95, seed: int | None = 0) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean over groups (events). Same algorithm as
    utils.bootstrap_ci; identical output for the same seed. (nan, nan) for < 2 values."""
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        boot_means[b] = rng.choice(values, size=len(values), replace=True).mean()
    alpha = (1.0 - ci) / 2.0
    low, high = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return float(low), float(high)


def paired_bootstrap(per_event_a: pd.DataFrame, per_event_b: pd.DataFrame, metric: str = "IoU",
                     n_boot: int = 2000, ci: float = 0.95, seed: int | None = 0,
                     empty_policy: str = "legacy_zero") -> dict:
    """Paired event bootstrap of macro(a) - macro(b). Both frames are indexed by event_id and
    must cover the same events; events are resampled jointly. With empty_policy="exclude", an
    event is dropped if it is an empty union for either model. Also returns n_dropped_empty."""
    _check_policy(empty_policy)
    a, b = per_event_a[metric], per_event_b[metric]
    if set(a.index) != set(b.index):
        only_a = sorted(set(a.index) - set(b.index))[:5]
        only_b = sorted(set(b.index) - set(a.index))[:5]
        raise ValueError(f"event sets differ (only in a: {only_a}..., only in b: {only_b}...)")
    events = sorted(a.index)
    n_dropped = 0
    if empty_policy == "exclude":
        empty = _is_empty(per_event_a).reindex(events) | _is_empty(per_event_b).reindex(events)
        n_dropped = int(empty.sum())
        events = [e for e in events if not empty[e]]
        if not events:
            return {"diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"),
                    "p_positive": float("nan"), "n_events": 0, "n_dropped_empty": n_dropped}
    diff = a.loc[events].to_numpy(np.float64) - b.loc[events].to_numpy(np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        boot[i] = diff[rng.integers(0, n, size=n)].mean()
    alpha = (1.0 - ci) / 2.0
    low, high = np.quantile(boot, [alpha, 1.0 - alpha])
    return {"diff": float(diff.mean()), "ci_low": float(low), "ci_high": float(high),
            "p_positive": float((boot > 0).mean()), "n_events": n, "n_dropped_empty": n_dropped}
