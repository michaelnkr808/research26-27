"""stop C addition: the two episode lists, the counts, and the check against the pose export (made-up inputs)."""
import json
import tempfile
import unittest
from pathlib import Path

import stopc_start as ss


def row(scene, tid, ins, vis, gb, status="ok"):
    return {"scene": scene, "trajectory_id": str(tid), "label_ins_id": str(ins), "visible_primary": vis,
            "goal_to_box_horiz_m": str(gb), "status": status}


class Lists(unittest.TestCase):
    def test_pool_filters_and_dev_checks(self):
        train = [row("s1", 1, 10, "1", 0.5), row("s1", 2, 11, "0", 1.6), row("m", 3, 12, "0", 0.1), row("s2", 4, 13, "0", 1.5)]
        test = [row("t1", 9, 20, "0", 0.2), row("t1", 8, 21, "1", 0.2)]
        items = ss.build_lists(["s1_1", "s1_2", "m_3", "s2_4"], train, test, {"m"}, ["t1_9"], 1.5)
        self.assertEqual([x["episode_id"] for x in items], ["s1_1", "s2_4", "t1_9"])   # 1.5 m inclusive; mirrored out
        self.assertEqual([x["set"] for x in items], ["pool", "pool", "dev"])
        self.assertEqual(items[0]["target_ins_id"], "10")
        c = ss.list_counts(items)
        self.assertEqual(c["pool"], {"n": 2, "n_visible_start": 1, "n_scenes": 2})
        self.assertTrue(ss.matches_expected(c, {"pool": {"n": 2}, "dev": {"n": 1, "n_scenes": 1}}))
        self.assertFalse(ss.matches_expected(c, {"pool": {"n": 3}}))
        with self.assertRaises(SystemExit):        # a visible development id is refused
            ss.build_lists([], train, test, set(), ["t1_8"], 1.5)

    def test_counts(self):
        recs = [{"set": "pool", "enclosed": True, "los_start": False, "los_start_mesh_rule": True, "visible_start": True},
                {"set": "pool", "enclosed": False, "los_start": True, "los_start_mesh_rule": True, "visible_start": False},
                {"set": "dev", "enclosed": True, "los_start": False, "los_start_mesh_rule": False, "visible_start": False}]
        c = ss.start_counts(recs)
        self.assertEqual((c["pool"]["n"], c["pool"]["n_enclosed"], c["pool"]["n_los_start"], c["pool"]["n_los_start_mesh_rule"]),
                         (2, 1, 1, 2))
        self.assertEqual(c["pool"]["crosstab"]["enclosed|no_los_at_start|visible_start"], 1)
        self.assertEqual(c["dev"]["crosstab"]["enclosed|no_los_at_start|not_visible_start"], 1)
        self.assertEqual(sum(c["dev"]["crosstab"].values()), 1)


class ExportCheck(unittest.TestCase):
    def test_compare(self):
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "poses").mkdir()
            (Path(t) / "poses" / "a_1.json").write_text(json.dumps({"frames": [{"gs_eye": [1.0, 2.0, 1.3], "gs_forward": [1.0, 0.0, 0.0]}]}))
            rd = Path(t) / "render" / "episodes" / "a_1"
            rd.mkdir(parents=True)
            (rd / "steps.jsonl").write_text(json.dumps({"step": 0, "los": True}) + "\n")
            recs = [{"episode_id": "a_1", "eye_gs": [1.0, 2.001, 1.3], "forward_gs": [0.0, 1.0, 0.0], "los_start": False},
                    {"episode_id": "b_2", "eye_gs": [0, 0, 1.3], "forward_gs": [1, 0, 0], "los_start": True}]
            c = ss.compare_with_export(recs, Path(t), Path(t) / "render")
            self.assertEqual(c["n_compared"], 1)
            self.assertAlmostEqual(c["max_eye_diff_m"], 0.001, places=6)
            self.assertAlmostEqual(c["max_forward_diff_deg"], 90.0, places=6)
            self.assertEqual((c["n_los_same_as_render_step0"], c["n_los_differs_from_render_step0"]), (0, 1))


if __name__ == "__main__":
    unittest.main()
