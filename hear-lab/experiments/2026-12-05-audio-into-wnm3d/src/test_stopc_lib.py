"""Tests of stop C's pure parts on made-up inputs (no RLR, no scene files). Run from src/:
/opt/homebrew/bin/python3.11 -m unittest -v test_stopc_lib test_stopc_paths test_stopc_start test_stopc_analyze"""
import unittest

import numpy as np

import stopc_lib as lib


def st(los, lat, cue, true, step=0):
    return {"step": step, "los": los, "lateral_deg": lat, "cue_side": cue, "true_side": true}


class Unit(unittest.TestCase):
    def test_occluded_counted_rule(self):
        self.assertTrue(lib.is_occluded_counted(st(False, 25.0, 1, 1), 20.0))
        self.assertTrue(lib.is_occluded_counted(st(False, -20.0, 1, -1), 20.0))     # exactly 20 counts, either side
        self.assertFalse(lib.is_occluded_counted(st(False, 19.9, 1, 1), 20.0))
        self.assertFalse(lib.is_occluded_counted(st(True, 60.0, 1, 1), 20.0))       # line of sight: not occluded

    def test_no_cue_is_not_correct(self):
        steps = [st(False, 30, 1, 1), st(False, 30, -1, 1), st(False, 30, 0, 1), st(True, 30, 1, 1), st(False, 5, 1, 1)]
        m = lib.unit_mask(steps, 20.0)
        self.assertEqual(m, [True, True, True, False, False])
        c = lib.count_steps(steps, m)
        self.assertEqual(c, {"n": 3, "correct": 1, "right": 1, "wrong": 1, "no_cue": 1})

    def test_check_same_path(self):
        a = [st(False, 30, 1, 1, 0), st(False, 31, 1, 1, 1)]
        self.assertIsNone(lib.check_same_path(a, [dict(x, los=True) for x in a]))
        self.assertIn("steps", lib.check_same_path(a, a[:1]))
        self.assertIn("lateral", lib.check_same_path(a, [a[0], dict(a[1], lateral_deg=40)]))


class Selection(unittest.TestCase):
    def test_first_until_target(self):
        order = [f"e{i}" for i in range(10)]
        counts = {e: (0 if i in (1, 4) else 3) for i, e in enumerate(order)}
        s = lib.select_episodes(order, counts, target=5, cap=10)
        self.assertEqual(s["selected"], ["e0", "e2", "e3", "e5", "e6"])
        self.assertEqual(s["n_scanned"], 7)
        self.assertTrue(s["reached_target"])
        self.assertEqual(s["positions"]["e5"], 5)

    def test_cap_stops_short(self):
        order = [f"e{i}" for i in range(10)]
        counts = {e: (1 if i % 2 else 0) for i, e in enumerate(order)}
        s = lib.select_episodes(order, counts, target=150, cap=6)
        self.assertEqual(s["selected"], ["e1", "e3", "e5"])
        self.assertEqual(s["n_scanned"], 6)
        self.assertFalse(s["reached_target"])

    def test_missing_record_stops_unless_skipped(self):
        order = ["a", "b", "c"]
        with self.assertRaises(SystemExit):
            lib.select_episodes(order, {"a": 1, "c": 1}, target=3, cap=3)
        s = lib.select_episodes(order, {"a": 1, "c": 1}, target=3, cap=3, skip_failed=True)
        self.assertEqual(s["selected"], ["a", "c"])
        self.assertEqual(s["failed_skipped"], ["b"])

    def test_ids_after_target_are_not_needed(self):
        s = lib.select_episodes(["a", "b", "c"], {"a": 1, "b": 1}, target=2, cap=3)   # c has no record: never read
        self.assertEqual(s["selected"], ["a", "b"])


class Bootstrap(unittest.TestCase):
    def test_pooled_share_is_ratio_of_sums(self):
        self.assertAlmostEqual(lib.pooled_share([10, 30], [10, 0]), 0.25)
        self.assertIsNone(lib.pooled_share([0, 0], [0, 0]))

    def test_constant_share_gives_degenerate_interval(self):
        idx = lib.bootstrap_indices(20, 500, 1)
        iv = lib.bootstrap_interval([4] * 20, [2] * 20, idx, 0.95)
        self.assertAlmostEqual(iv[0], 0.5)
        self.assertAlmostEqual(iv[1], 0.5)

    def test_reproducible_and_paired(self):
        a = lib.bootstrap_indices(30, 1000, 7)
        self.assertTrue(np.array_equal(a, lib.bootstrap_indices(30, 1000, 7)))
        self.assertEqual(a.shape, (1000, 30))

    def test_interval_brackets_point_and_widens_with_spread(self):
        rng = np.random.default_rng(0)
        n = rng.integers(1, 20, size=150)
        k_tight = np.round(n * 0.4).astype(int)
        k_wide = np.where(rng.random(150) < 0.4, n, 0)
        idx = lib.bootstrap_indices(150, 10000, 3)
        t = lib.bootstrap_interval(n, k_tight, idx, 0.95)
        w = lib.bootstrap_interval(n, k_wide, idx, 0.95)
        pt = lib.pooled_share(n, k_wide)
        self.assertLess(w[0], pt)
        self.assertGreater(w[1], pt)
        self.assertGreater(w[1] - w[0], t[1] - t[0])
        # all-or-nothing episodes, true share about 0.4: the half-width is near the amendment's 0.08 target
        self.assertLess((w[1] - w[0]) / 2, 0.1)

    def test_resamples_without_steps_are_dropped(self):
        idx = np.array([[0, 0], [1, 1], [0, 1]])
        self.assertEqual(lib.bootstrap_dropped([0, 5], idx), 1)
        iv = lib.bootstrap_interval([0, 5], [0, 5], idx, 0.95)
        self.assertEqual(iv, [1.0, 1.0])

    def test_index_mismatch_refused(self):
        with self.assertRaises(ValueError):
            lib.bootstrap_interval([1, 1], [1, 0], np.array([[0, 2]]), 0.95)


class Rule(unittest.TestCase):
    def test_outcomes(self):
        self.assertEqual(lib.rule_outcome(0.30, 0.45, 0.5), lib.FAIL)
        self.assertEqual(lib.rule_outcome(0.50, 0.60, 0.5), lib.PASS)        # at the bar passes
        self.assertEqual(lib.rule_outcome(0.45, 0.50, 0.5), lib.NOT_SETTLED)  # upper at the bar: not a fail
        self.assertEqual(lib.rule_outcome(0.45, 0.58, 0.5), lib.NOT_SETTLED)
        self.assertIsNone(lib.rule_outcome(None, None, 0.5))

    def test_combined(self):
        f, p, n = lib.FAIL, lib.PASS, lib.NOT_SETTLED
        self.assertEqual(lib.combined_reading({"indirect_on": f, "mesh_rule": f})["label"], "both_fail")
        self.assertEqual(lib.combined_reading({"indirect_on": p, "mesh_rule": p})["label"], "both_pass")
        self.assertEqual(lib.combined_reading({"indirect_on": p, "mesh_rule": f})["label"], "only_plain_passes")
        self.assertEqual(lib.combined_reading({"indirect_on": f, "mesh_rule": p})["label"], "only_mesh_rule_passes")
        # one passes, the other not settled: the passing render's setting is used (PLAN amendment, build choices (b))
        self.assertEqual(lib.combined_reading({"indirect_on": n, "mesh_rule": p})["label"], "only_mesh_rule_passes")
        self.assertEqual(lib.combined_reading({"indirect_on": p, "mesh_rule": n})["label"], "only_plain_passes")
        self.assertEqual(lib.combined_reading({"indirect_on": f, "mesh_rule": n})["label"], "not_settled")
        self.assertEqual(lib.combined_reading({"indirect_on": n, "mesh_rule": n})["label"], "not_settled")


class R1(unittest.TestCase):
    def test_pick_sorted_first_n(self):
        rows = [{"uid": f"R1-10-test_a-{i:04d}", "level": "R1", "set": "test_a", "length_s": 10.0} for i in (3, 1, 2, 0)]
        rows += [{"uid": "R1-10-train-0000", "level": "R1", "set": "train", "length_s": 10.0}]
        self.assertEqual(lib.r1_pick(rows, "R1", "test_a", 10.0, 2), ["R1-10-test_a-0000", "R1-10-test_a-0001"])
        with self.assertRaises(SystemExit):
            lib.r1_pick(rows, "R1", "test_a", 10.0, 5)

    def test_lateral_rule(self):
        self.assertFalse(lib.is_lateral(5.0, 10.0))
        self.assertTrue(lib.is_lateral(10.0, 10.0))       # exactly 10 away is scored (readout.lr_scorable)
        self.assertTrue(lib.is_lateral(-90.0, 10.0))
        self.assertTrue(lib.is_lateral(170.0, 10.0))
        self.assertFalse(lib.is_lateral(175.0, 10.0))
        self.assertFalse(lib.is_lateral(-179.0, 10.0))

    def test_ild_summary_and_reading(self):
        rows = [{"azimuth_deg": a, "ild_db_all": d, "itd_ms_high_phat": 0.0, "itd_ms_low_phat": 0.1 if a > 0 else -0.1}
                for a, d in ((90, 2.0), (-90, -4.0), (45, -1.0), (0, 9.0), (180, 9.0))]
        s = lib.ild_summary(rows, 10.0)
        self.assertEqual(s["n_lateral"], 3)
        self.assertAlmostEqual(s["median_abs_db"], 2.0)
        self.assertEqual(s["n_sign_as_azimuth"], 2)
        self.assertEqual(s["n_itd_high_phat_zero"], 3)
        self.assertEqual(lib.ild_reading(2.0, 4.0, 2.0)["label"], "indirect_sound")   # exactly twice: clearly larger
        self.assertEqual(lib.ild_reading(2.0, 3.9, 2.0)["label"], "elsewhere")
        self.assertEqual(lib.ild_reading(None, 3.9, 2.0)["label"], "not_readable")


if __name__ == "__main__":
    unittest.main()
