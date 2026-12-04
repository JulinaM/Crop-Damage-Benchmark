"""Tests for analysis/lib/metrics.py: hand-computed toy cases plus parity with
crop_damage/models/utils.py (imported only as a test oracle)."""
import unittest

import numpy as np
import pandas as pd
import torch

from analysis.lib import metrics as M
from crop_damage.models import utils as U

# 4x4 toy. 0 ignore, 1 undamaged, 2 damaged. pred is 0 wherever label is 0 (Evaluator invariant).
LABEL = np.array([[2, 2, 2, 1],
                  [1, 1, 1, 0],
                  [2, 1, 0, 0],
                  [1, 2, 1, 1]])
PRED = np.array([[2, 2, 1, 2],
                 [1, 2, 1, 0],
                 [0, 1, 0, 0],
                 [1, 1, 1, 1]])
# Hand count of (pred, label) over the 13 valid pixels:
#   TP (2,2): 2   FP (2,1): 2   FN (1,2): 2   TN (1,1): 6   pred 0 on valid (0,2): 1
TOY = {"TP": 2, "FP": 2, "FN": 2, "TN": 6, "n_valid": 13, "n_pred_ignore": 1}


class TestCounts(unittest.TestCase):
    def test_toy_counts(self):
        self.assertEqual(M.confusion_counts(PRED, LABEL), TOY)

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            M.confusion_counts(PRED[:3], LABEL)

    def test_parity_with_utils_random(self):
        rng = np.random.default_rng(1)
        for _ in range(50):
            label = rng.integers(0, 3, size=(32, 32))
            pred = rng.integers(0, 3, size=(32, 32))
            ours = M.confusion_counts(pred, label)
            ref = U.calc_confusion_counts(torch.from_numpy(pred), torch.from_numpy(label),
                                          ignore_index=0, positive_class=2, negative_class=1)
            self.assertEqual((ours["TP"], ours["FP"], ours["FN"], ours["TN"]), ref)
            self.assertEqual(ours["n_valid"], int((label != 0).sum()))
            self.assertEqual(ours["n_pred_ignore"], int(((label != 0) & (pred == 0)).sum()))


class TestScores(unittest.TestCase):
    def test_toy_scores_hand_computed(self):
        s = M.scores(2, 2, 2, 6)
        self.assertAlmostEqual(s["IoU"], 2 / 6, places=6)        # 2 / (2+2+2)
        self.assertAlmostEqual(s["Precision"], 0.5, places=6)    # 2 / (2+2)
        self.assertAlmostEqual(s["Recall"], 0.5, places=6)       # 2 / (2+2)
        self.assertAlmostEqual(s["F1"], 0.5, places=6)
        self.assertAlmostEqual(s["Accuracy"], 8 / 12, places=6)  # (2+6) / 12

    def test_parity_with_utils_random_and_edges(self):
        rng = np.random.default_rng(2)
        cases = [tuple(int(x) for x in rng.integers(0, 10_000, size=4)) for _ in range(200)]
        cases += [(0, 0, 0, 0), (0, 0, 0, 5), (0, 3, 0, 0), (0, 0, 3, 0), (5, 0, 0, 0), (1, 0, 0, 1)]
        for c in cases:
            ours, ref = M.scores(*c), U.calc_epoch_metrics(*c)
            for name in M.METRIC_NAMES:
                self.assertEqual(ours[name], ref[name], msg=f"{name} {c}")

    def test_arrays(self):
        s = M.scores(np.array([2, 0]), np.array([2, 0]), np.array([2, 0]), np.array([6, 9]))
        np.testing.assert_allclose(s["IoU"], [2 / 6, 0.0], atol=1e-7)


class TestEmptyUnion(unittest.TestCase):
    """utils.py has no special case: TP=FP=FN=0 gives IoU=P=R=F1=0 (not NaN); the event stays
    in the macro mean as 0."""

    def test_empty_union_is_zero_like_utils(self):
        s = M.scores(0, 0, 0, 100)
        ref = U.calc_epoch_metrics(0, 0, 0, 100)
        for name in ("IoU", "Precision", "Recall", "F1"):
            self.assertEqual(s[name], 0.0)
            self.assertEqual(s[name], ref[name])
        self.assertAlmostEqual(s["Accuracy"], 1.0, places=6)
        self.assertEqual(s["Accuracy"], ref["Accuracy"])

    def test_empty_union_event_counts_in_macro(self):
        chips = pd.DataFrame({
            "event_id": ["empty", "half"],
            "TP": [0, 1], "FP": [0, 1], "FN": [0, 0], "TN": [50, 10],
            "n_valid": [50, 12], "n_pred_ignore": [0, 0],
        })
        per_event = M.event_counts(chips)
        self.assertEqual(per_event.loc["empty", "IoU"], 0.0)
        self.assertAlmostEqual(per_event.loc["half", "IoU"], 0.5, places=6)
        self.assertEqual(per_event["empty_union"].tolist(), [True, False])
        self.assertAlmostEqual(M.macro(per_event), 0.25, places=6)


class TestEmptyPolicy(unittest.TestCase):
    """empty_policy: legacy_zero (default, utils.py) keeps empty-union events as 0; exclude drops them."""

    def setUp(self):
        # Events: E0 empty union (IoU 0 by legacy), E1 IoU 0.5, E2 IoU 1.0, E3 empty union.
        self.chips = pd.DataFrame({
            "event_id": ["E0", "E1", "E2", "E3"],
            "TP": [0, 1, 2, 0], "FP": [0, 1, 0, 0], "FN": [0, 0, 0, 0], "TN": [10, 10, 10, 10],
            "n_valid": [10, 12, 12, 10], "n_pred_ignore": [0, 0, 0, 0],
        })
        self.pe = M.event_counts(self.chips)

    def test_macro_both_policies(self):
        self.assertAlmostEqual(M.macro(self.pe), 1.5 / 4, places=6)                      # default
        self.assertAlmostEqual(M.macro(self.pe, empty_policy="legacy_zero"), 1.5 / 4, places=6)
        self.assertAlmostEqual(M.macro(self.pe, empty_policy="exclude"), 1.5 / 2, places=6)

    def test_event_values(self):
        self.assertEqual(len(M.event_values(self.pe)), 4)
        self.assertEqual(sorted(M.event_values(self.pe, empty_policy="exclude").index), ["E1", "E2"])

    def test_all_empty_exclude_is_nan(self):
        pe = M.event_counts(self.chips[self.chips.event_id.isin(["E0", "E3"])])
        self.assertEqual(M.macro(pe), 0.0)
        self.assertTrue(np.isnan(M.macro(pe, empty_policy="exclude")))

    def test_bootstrap_both_policies(self):
        lo, hi = M.event_bootstrap_ci(self.pe)
        self.assertEqual((lo, hi), M.bootstrap_ci(self.pe["IoU"].to_numpy()))
        self.assertLessEqual(lo, 0.0 + 1e-12)          # legacy can resample only empty events
        lo_x, hi_x = M.event_bootstrap_ci(self.pe, empty_policy="exclude")
        self.assertEqual((lo_x, hi_x), M.bootstrap_ci(self.pe.loc[["E1", "E2"], "IoU"].to_numpy()))
        self.assertGreaterEqual(lo_x, 0.5 - 1e-6)      # only events with IoU 0.5 and 1.0 remain

    def test_paired_bootstrap_both_policies(self):
        # b: E0 non-empty (IoU 0.2), E1 0.5, E2 1.0, E3 empty. Differences a-b: -0.2, 0, 0, 0.
        b_chips = self.chips.copy()
        b_chips.loc[0, ["TP", "FP"]] = [1, 4]
        pe_b = M.event_counts(b_chips)
        legacy = M.paired_bootstrap(self.pe, pe_b)
        self.assertAlmostEqual(legacy["diff"], -0.2 / 4, places=6)
        self.assertEqual((legacy["n_events"], legacy["n_dropped_empty"]), (4, 0))
        excl = M.paired_bootstrap(self.pe, pe_b, empty_policy="exclude")
        # E0 (empty in a) and E3 (empty in both) are dropped.
        self.assertEqual((excl["n_events"], excl["n_dropped_empty"]), (2, 2))
        self.assertEqual((excl["diff"], excl["ci_low"], excl["ci_high"]), (0.0, 0.0, 0.0))

    def test_invalid_policy_raises(self):
        with self.assertRaises(ValueError):
            M.macro(self.pe, empty_policy="drop")
        with self.assertRaises(ValueError):
            M.paired_bootstrap(self.pe, self.pe, empty_policy="nan")


class TestAggregation(unittest.TestCase):
    def setUp(self):
        # Event A: chip IoUs 1.0 and 0.25 (mean 0.625); pooled TP=2, FP=3, FN=0 -> 0.4.
        # Event B: one chip, TP=1, FP=1, FN=2 -> 0.25.
        self.chips = pd.DataFrame({
            "event_id": ["A", "A", "B"],
            "TP": [1, 1, 1], "FP": [0, 3, 1], "FN": [0, 0, 2], "TN": [9, 5, 6],
            "n_valid": [10, 9, 10], "n_pred_ignore": [0, 0, 0],
        })

    def test_event_pooling(self):
        pe = M.event_counts(self.chips)
        self.assertAlmostEqual(pe.loc["A", "IoU"], 2 / 5, places=6)
        self.assertNotAlmostEqual(pe.loc["A", "IoU"], 0.625, places=3)
        self.assertAlmostEqual(pe.loc["B", "IoU"], 1 / 4, places=6)
        self.assertEqual(int(pe.loc["A", "n_chips"]), 2)
        self.assertEqual(int(pe.loc["A", "TN"]), 14)

    def test_macro_and_micro(self):
        pe = M.event_counts(self.chips)
        self.assertAlmostEqual(M.macro(pe), (0.4 + 0.25) / 2, places=6)
        # micro: TP=3, FP=4, FN=2 -> 3/9
        self.assertAlmostEqual(M.micro(self.chips)["IoU"], 3 / 9, places=6)


class TestBootstrap(unittest.TestCase):
    def test_seeded_parity_with_utils(self):
        vals = np.random.default_rng(3).random(40)
        for seed in (0, 7):
            self.assertEqual(M.bootstrap_ci(vals, seed=seed), U.bootstrap_ci(vals, seed=seed))

    def test_deterministic_and_contains_mean(self):
        vals = np.random.default_rng(4).random(30)
        self.assertEqual(M.bootstrap_ci(vals), M.bootstrap_ci(vals))
        lo, hi = M.bootstrap_ci(vals)
        self.assertLessEqual(lo, vals.mean())
        self.assertGreaterEqual(hi, vals.mean())

    def test_fewer_than_two_values(self):
        self.assertTrue(all(np.isnan(M.bootstrap_ci([0.5]))))
        self.assertTrue(all(np.isnan(M.bootstrap_ci([]))))


class TestPairedBootstrap(unittest.TestCase):
    def setUp(self):
        ev = [f"e{i}" for i in range(25)]
        self.a = pd.DataFrame({"IoU": np.random.default_rng(5).random(25)}, index=ev)

    def test_identical_inputs(self):
        r = M.paired_bootstrap(self.a, self.a.copy())
        self.assertEqual((r["diff"], r["ci_low"], r["ci_high"], r["n_events"]), (0.0, 0.0, 0.0, 25))

    def test_constant_offset(self):
        b = self.a.copy()
        b["IoU"] -= 0.1
        r = M.paired_bootstrap(self.a, b.iloc[::-1])  # order must not matter
        for k in ("diff", "ci_low", "ci_high"):
            self.assertAlmostEqual(r[k], 0.1, places=9)
        self.assertEqual(r["p_positive"], 1.0)

    def test_mismatched_events_raise(self):
        with self.assertRaises(ValueError):
            M.paired_bootstrap(self.a, self.a.iloc[1:])


if __name__ == "__main__":
    unittest.main()
