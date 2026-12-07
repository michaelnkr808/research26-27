"""Unit tests for train_data (made-up inputs only; no scene data, no stop D files)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_data as td  # noqa: E402


def row(scene, tid, gb=0.5, vis="0", status="ok"):
    return {"scene": scene, "trajectory_id": str(tid), "goal_to_box_horiz_m": str(gb), "visible_primary": vis,
            "status": status, "depth_tol_primary_m": "0.15"}


class TestPool(unittest.TestCase):
    def test_filters_keep_order_and_visibility(self):
        rows = {}
        for r in (row("A", 1, 0.5, "1"), row("A", 2, 2.0, "0"), row("B", 3, 1.5, "0"), row("M", 4, 0.1, "1"),
                  row("C", 5, 0.2, "1", status="bad"), row("C", 6, 0.3, "0")):
            rows[f"{r['scene']}_{r['trajectory_id']}"] = r
        order = ["C_6", "A_1", "M_4", "A_2", "B_3", "C_5"]
        ids, vis = td.pool_from_order(order, rows, {"M"})
        self.assertEqual(ids, ["C_6", "A_1", "B_3"])      # goal-to-box 1.5 is kept (inclusive), mirrored and not-ok dropped
        self.assertEqual(vis, {"A_1"})

    def test_missing_id_refused(self):
        with self.assertRaises(ValueError):
            td.pool_from_order(["Z_1"], {}, set())

    def test_counts_check(self):
        td.check_pool_counts(510, 282, 228)
        with self.assertRaises(SystemExit):
            td.check_pool_counts(509, 281, 228)

    def test_overlap_by_visibility(self):
        pool = ["a_1", "a_2", "b_3", "c_4"]
        o = td.overlap_counts(pool, {"a_1", "c_4"}, ["a_1", "b_3", "zz_9"])
        self.assertEqual((o["n_pool_in_left_out"], o["n_pool_in_left_out_visible"], o["n_pool_in_left_out_not_visible"]), (2, 1, 1))
        self.assertEqual(o["n_left_out_ids"], 3)


class TestSplit(unittest.TestCase):
    def test_scene_is_before_last_field(self):
        ids = ["0003_839989_41", "0003_839989_54", "0004_840000_1"]
        self.assertEqual(sorted({td.sb.scene_of(e) for e in ids}), ["0003_839989", "0004_840000"])

    def test_k_rounding_half_up(self):
        for n_scenes, k in ((72, 7), (5, 1), (4, 0), (15, 2), (25, 3), (10, 1)):
            ids = [f"s{i:03d}_x_{i}" for i in range(n_scenes)]
            self.assertEqual(len(td.heldout_scenes(ids)), k, n_scenes)    # floor(0.1 n + 0.5): 7.2 -> 7, 2.5 -> 3, 1.5 -> 2

    def test_seeded_and_matches_numpy_call(self):
        ids = [f"s{i:03d}_x_{j}" for i in range(30) for j in range(3)]
        h = td.heldout_scenes(ids)
        self.assertEqual(h, td.heldout_scenes(ids))
        want = np.random.default_rng(20261207).choice(np.array(sorted({f"s{i:03d}_x" for i in range(30)})), 3, replace=False)
        self.assertEqual(h, sorted(str(s) for s in want))

    def test_split_by_scene_keeps_order_and_is_disjoint(self):
        ids = ["a_x_1", "b_x_2", "a_x_3", "c_x_4"]
        tr, ho = td.split_ids(ids, ["a_x"])
        self.assertEqual((tr, ho), (["b_x_2", "c_x_4"], ["a_x_1", "a_x_3"]))

    def test_split_counts(self):
        self.assertEqual(td.split_counts(["a", "b", "c"], {"a", "c", "q"}), {"episodes": 3, "visible": 2, "not_visible": 1})


class TestStats(unittest.TestCase):
    def test_matches_standardizer_definition(self):
        rng = np.random.default_rng(0)
        arrs = {f"e{i}": (rng.normal(3.0 * i, 1.0 + i, size=(4 + i, 10, 192))).astype(np.float32) for i in range(3)}
        mean, std, nw, nr = td.mean_std_two_pass(lambda e: arrs[e], list(arrs))
        X = np.concatenate([a.reshape(-1, 192) for a in arrs.values()]).astype(np.float64)
        np.testing.assert_allclose(mean, X.mean(axis=0), rtol=1e-12)
        np.testing.assert_allclose(std, X.std(axis=0), rtol=1e-12)      # ddof 0, as readout.Standardizer.fit
        self.assertEqual((nw, nr), (4 + 5 + 6, (4 + 5 + 6) * 10))

    def test_constant_value_has_zero_std_and_is_counted(self):
        a = np.ones((3, 10, 192), dtype=np.float32)
        a[..., :64] = np.arange(30, dtype=np.float32).reshape(3, 10, 1)
        mean, std, _, _ = td.mean_std_two_pass(lambda e: a, ["x"])
        s = td.third_summary(mean, std)
        self.assertEqual(s["n_std_below_1e-8"], 128)
        self.assertEqual(s["cos"]["std_max"], 0.0)
        self.assertGreater(s["ild"]["std_min"], 0.0)

    def test_bad_shape_refused(self):
        with self.assertRaises(ValueError):
            td.mean_std_two_pass(lambda e: np.zeros((2, 10, 64)), ["x"])


class TestStoreChecks(unittest.TestCase):
    def arrays(self, n=3):
        return {"tokens": np.zeros((n, 10, 768), np.float32), "tokens_swapped": np.zeros((n, 10, 768), np.float32),
                "feats": np.zeros((n, 10, 192), np.float32), "feats_swapped": np.zeros((n, 10, 192), np.float32)}

    def test_ok(self):
        td.check_store_arrays("e", self.arrays(), 3)

    def test_n_mismatch_nonfinite_dtype_refused(self):
        with self.assertRaises(ValueError):
            td.check_store_arrays("e", self.arrays(), 4)
        a = self.arrays()
        a["feats"][0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            td.check_store_arrays("e", a, 3)
        a = self.arrays()
        a["tokens"] = a["tokens"].astype(np.float64)
        with self.assertRaises(ValueError):
            td.check_store_arrays("e", a, 3)

    def test_bitwise_equal_distinguishes_signed_zero_and_nan_payloads(self):
        a = np.array([0.0, 1.0], np.float32)
        self.assertTrue(td.bitwise_equal(a, a.copy()))
        self.assertFalse(td.bitwise_equal(a, np.array([-0.0, 1.0], np.float32)))      # equal as numbers, not as bits
        self.assertFalse(td.bitwise_equal(a, a.astype(np.float64)))

    def test_npz_round_trip_is_bitwise(self):
        rng = np.random.default_rng(1)
        a = self.arrays(2)
        a["feats"] = rng.normal(size=(2, 10, 192)).astype(np.float32)
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "x.npz"
            np.savez(p, **a)
            b = np.load(p)
            for k, v in a.items():
                self.assertTrue(td.bitwise_equal(b[k], v))


class TestRecheckParts(unittest.TestCase):
    def test_pick_first_middle_last(self):
        self.assertEqual(td.pick_recheck_ids(list("abcdefg")), ["a", "d", "g"])
        self.assertEqual(td.pick_recheck_ids(list("abcd")), ["a", "c", "d"])
        with self.assertRaises(ValueError):
            td.pick_recheck_ids(["a", "b"])

    def test_diff_summary_per_third(self):
        kept = np.zeros((2, 10, 192))
        kept[..., 0] = 20.0
        new = kept.copy()
        new[0, 0, 0] += 2e-5        # ILD, relative 1e-6
        new[1, 3, 100] += 5e-5      # cos, near zero: relative uses the floor (5e-5 / 1e-3)
        d = td.diff_summary(new, kept)
        self.assertAlmostEqual(d["max_abs"], 5e-5)
        self.assertAlmostEqual(d["max_abs_ild"], 2e-5)
        self.assertAlmostEqual(d["max_rel_ild"], 1e-6)
        self.assertAlmostEqual(d["max_rel_cos"], 5e-2)
        self.assertEqual(d["max_abs_sin"], 0.0)
        with self.assertRaises(ValueError):
            td.diff_summary(new[:1], kept)

    def test_tolerance_is_set_and_tight(self):
        self.assertEqual(td.RECHECK_ATOL, 1e-4)
        self.assertLess(td.RECHECK_ATOL, 0.01 * 0.0588)      # far below the smallest std of the stats file


class TestFiles(unittest.TestCase):
    def test_refuse_existing(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(SystemExit):
                td.refuse_existing(Path(t))
            td.refuse_existing(Path(t) / "new")

    def test_update_counts_once_per_key_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as t:
            td.update_counts(Path(t), "pool", {"n": 1})
            td.update_counts(Path(t), "split", {"n": 2})
            self.assertEqual(json.loads((Path(t) / "counts.json").read_text()), {"pool": {"n": 1}, "split": {"n": 2}})
            with self.assertRaises(SystemExit):
                td.update_counts(Path(t), "pool", {"n": 3})

    def test_manifest_covers_every_file_relative_and_skips_itself(self):
        with tempfile.TemporaryDirectory() as t:
            r = Path(t)
            (r / "store").mkdir()
            (r / "a.txt").write_text("a")
            (r / "store" / "b.npz").write_bytes(b"bb")
            (r / "manifest.sha256").write_text("old")
            lines = td.manifest_lines(r).splitlines()
            self.assertEqual([l.split("  ")[1] for l in lines], ["a.txt", "store/b.npz"])
            self.assertEqual(lines[0].split("  ")[0], td.sha256_file(r / "a.txt"))

    def test_committed_stats_file_has_the_agreed_shape(self):
        # one committed file per split (splitrun --stats-out); each must be the file its split's committed counts name
        for name in ("h10", "h20"):
            p = td.HERE / f"train_feature_stats_{name}.json"
            s = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual((len(s["mean"]), len(s["std"])), (192, 192))
            self.assertEqual(s["n_rows"], s["n_windows"] * 10)
            for k in ("n_episodes", "train_ids_sha256", "source", "std_definition"):
                self.assertIn(k, s)
            self.assertTrue(all(np.isfinite(s["mean"])) and all(np.isfinite(s["std"])))
            c = json.loads((td.HERE.parent / "results" / f"train-split-v2-{name}" / "counts.json").read_text(encoding="utf-8"))
            self.assertEqual(c["splitrun"]["stats"]["stats_file_sha256"], td.sha256_file(p))
            self.assertEqual(c["splitrun"]["train_ids_sha256"], s["train_ids_sha256"])


class TestSplitRunParts(unittest.TestCase):
    def test_share_changes_k(self):
        ids = [f"s{i:03d}_x_{j}" for i in range(72) for j in range(2)]
        self.assertEqual(len(td.heldout_scenes(ids, fraction=0.10)), 7)
        self.assertEqual(len(td.heldout_scenes(ids, fraction=0.20)), 14)

    def test_overfit_pick_is_seeded_sorted_and_from_train(self):
        train = [f"s{i:03d}_x_{i}" for i in range(50)]
        a, b = td.overfit_pick(train), td.overfit_pick(train)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 8)
        self.assertEqual(len(set(a)), 8)
        idx = [train.index(e) for e in a]
        self.assertEqual(idx, sorted(idx))
        want = sorted(int(i) for i in np.random.default_rng(td.HELDOUT_SEED).choice(50, 8, replace=False))
        self.assertEqual(idx, want)


if __name__ == "__main__":
    unittest.main()
