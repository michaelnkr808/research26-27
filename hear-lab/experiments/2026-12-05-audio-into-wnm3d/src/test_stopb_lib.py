"""Unit tests for stopb_lib (synthetic rows only; no scene data)."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stopb_lib as sb  # noqa: E402


def row(scene, tid, gb, vis="0", status="ok"):
    return {"scene": scene, "trajectory_id": str(tid), "goal_to_box_horiz_m": str(gb), "visible_primary": vis,
            "status": status, "depth_tol_primary_m": "0.15"}


def scene_line(scene, i, mx, my, mxy):
    return json.dumps({"scene": scene, "frame_diag": {"identity": {"total": i}, "mirror_x": {"total": mx},
                                                      "mirror_y": {"total": my}, "mirror_xy": {"total": mxy}}})


class TestStopB(unittest.TestCase):
    def test_mirrored_rule(self):
        lines = [scene_line("A", 10, 1, 1, 1), scene_line("B", 1, 10, 1, 1), scene_line("C", 5, 5, 0, 0),
                 scene_line("D", 0, 0, 0, 0), scene_line("E", 1, 1, 1, 9), ""]
        self.assertEqual(sb.mirrored_scenes(lines), {"B", "E"})  # tie C goes to identity, D all zero skipped

    def test_ids(self):
        self.assertEqual(sb.episode_id("0001_839920", 49), "0001_839920_49")
        self.assertEqual(sb.scene_of("0001_839920_49"), "0001_839920")
        with self.assertRaises(ValueError):
            sb.index_rows([row("S", 1, 0.1), row("S", 1, 0.2)])

    def test_quantiles(self):
        q = sb.quantiles([0, 1, 2, 3, 4])
        self.assertEqual((q["n"], q["q50"], q["q25"], q["max"]), (5, 2.0, 1.0, 4.0))
        self.assertEqual(sb.quantiles([]), {"n": 0})

    def test_eligible_boundary(self):
        self.assertTrue(sb.eligible(row("S", 1, 1.5), set(), 1.5, None))     # inclusive
        self.assertFalse(sb.eligible(row("S", 1, 1.5001), set(), 1.5, None))
        self.assertFalse(sb.eligible(row("S", 1, 0.0), {"S"}, 1.5, None))     # mirrored
        self.assertFalse(sb.eligible(row("S", 1, 0.0, status="err"), set(), 1.5, None))
        self.assertFalse(sb.eligible(row("S", 1, 0.0, vis="1"), set(), 1.5, "0"))

    def test_filter_counts_and_dev(self):
        rows = [row("S1", 1, 0.2, "0"), row("S1", 2, 2.0, "0"), row("M", 3, 0.1, "0"), row("S2", 4, 0.3, "1"),
                row("S3", 5, 1.0, "0"), row("S4", 6, 0.0, "0")]
        by = sb.index_rows(rows)
        order = ["S4_6", "S1_2", "M_3", "S1_1", "S2_4", "S3_5"]
        fc = sb.filter_counts(order, by, {"M"}, 1.5)
        self.assertEqual(fc["n_in_mirrored_scenes"], 1)
        self.assertEqual(fc["all"]["n_kept_by_all_filters"], 4)
        self.assertEqual(fc["not_visible"]["n_kept_by_all_filters"], 3)
        self.assertEqual(fc["not_visible"]["n_goal_box_over_max_not_mirrored"], 1)
        dev, n = sb.dev_set(order, by, {"M"}, 1.5, 2)
        self.assertEqual((dev, n), (["S4_6", "S1_1"], 3))   # order kept, visible and far and mirrored dropped
        rem = sb.test_remainder(by, dev, {"M"}, 1.5)
        # dev scenes S4, S1 removed (3 episodes); left: M_3 (mirrored), S2_4 (visible, kept), S3_5 (kept)
        self.assertEqual(rem["n_test_unseen_episodes_in_dev_scenes"], 3)
        self.assertEqual(rem["n_left_after_filters"], 2)
        self.assertEqual(rem["n_left_after_filters_not_visible"], 1)
        self.assertEqual(rem["n_left_in_mirrored_scenes_after_filters"], 0)
        with self.assertRaises(ValueError):
            sb.filter_counts(["nope_1"], by, set(), 1.5)

    def test_batch_item1(self):
        eps = [{"enclosed": True, "los_start": False, "ever_los": False, "visible_start": True, "n_label_entries": 1},
               {"enclosed": False, "los_start": True, "ever_los": True, "visible_start": True, "n_label_entries": 2},
               {"enclosed": False, "los_start": False, "ever_los": True, "visible_start": False, "n_label_entries": 1}]
        b = sb.batch_item1(eps)
        self.assertEqual((b["n_source_inside_another_box"], b["n_los_at_start"], b["n_never_los"],
                          b["n_label_entries_over_1"]), (1, 1, 1, 1))
        self.assertEqual(sum(b["crosstab"].values()), 3)
        self.assertEqual(b["crosstab"]["enclosed|no_los_at_start|visible_start"], 1)

    def test_wall_time(self):
        by = sb.index_rows([row("A", 1, 0, "1"), row("B", 2, 0, "0"), row("C", 3, 0, "0")])
        res = [{"id": "A_1", "wall_s": 10, "success": 1.0}, {"id": "B_2", "wall_s": 20, "success": 0.0},
               {"id": "C_3", "wall_s": 40, "success": 1.0}]
        w = sb.wall_time_summary(res, by)
        self.assertEqual((w["not_visible"]["n"], w["not_visible"]["wall_s_mean"], w["not_visible"]["n_success"]),
                         (2, 30.0, 1))
        self.assertEqual(sb.wall_time_summary(res, by, ["A_1"])["all"]["n"], 1)


if __name__ == "__main__":
    unittest.main()
