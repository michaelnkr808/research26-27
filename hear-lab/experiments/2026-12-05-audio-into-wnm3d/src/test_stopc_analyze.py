"""stop C reading on a made-up run: three renders, the fixed step set, own line of sight, outcomes, the reading."""
import json
import tempfile
import unittest
from pathlib import Path

import stopc_analyze as sa
import stopc_paths as sp


def write_render(root, v, eps):
    for eid, (steps, enclosed) in eps.items():
        d = root / "paths" / v / "episodes" / eid
        d.mkdir(parents=True)
        (d / "steps.jsonl").write_text("".join(json.dumps(s) + "\n" for s in steps))
        (d / "episode.json").write_text(json.dumps({"source_inside_other_boxes": ["9"] if enclosed else []}))


def s(i, los, cue, lat=40.0, counted=None, correct=False):
    return {"step": i, "los": los, "lateral_deg": lat, "true_side": 1, "cue_side": cue,
            "counted": bool(los and abs(lat) >= 20) if counted is None else counted, "correct": correct}


class Analyse(unittest.TestCase):
    def test_outcomes_and_step_sets(self):
        cfg = sp.load_cfg()
        s2cfg, _ = sp.load_step2(cfg)
        ids = ["a_1", "b_2", "c_3"]
        with tempfile.TemporaryDirectory() as t:
            run = Path(t)
            (run / "selection.json").write_text(json.dumps({"selected": ids, "positions": {e: i for i, e in enumerate(ids)},
                                                            "n_selected": 3, "n_scanned": 3, "target": 150, "cap": 200,
                                                            "reached_target": False, "failed_skipped": []}))
            # plain render: every occluded lateral step gives no cue; one line-of-sight step counted and right
            plain = {e: ([s(0, True, 1, correct=True), s(1, False, 0), s(2, False, 0), s(3, False, 1, lat=5.0)], e == "a_1")
                     for e in ids}
            off = {e: ([s(0, True, 1, correct=True), s(1, False, 1), s(2, False, -1), s(3, False, 1, lat=5.0)], e == "a_1")
                   for e in ids}
            # mesh rule: the cue comes back right; in a_1 step 1 now has line of sight (own test differs)
            mr = {e: ([s(0, True, 1, correct=True), s(1, e == "a_1", 1), s(2, False, 1), s(3, False, 1, lat=5.0)], e == "a_1")
                  for e in ids}
            for v, eps in (("indirect_on", plain), ("indirect_off", off), ("mesh_rule", mr)):
                write_render(run, v, eps)
            res, table = sa.analyse_paths(run, cfg, s2cfg)
        r = res["renders"]
        self.assertEqual((r["indirect_on"]["plain_mesh"]["n_steps"], r["indirect_on"]["plain_mesh"]["n_correct"]), (6, 0))
        self.assertEqual(r["indirect_on"]["plain_mesh"]["outcome"], "fail")
        self.assertEqual(r["mesh_rule"]["plain_mesh"]["n_correct"], 6)          # same 6 steps, all right now
        self.assertEqual(r["mesh_rule"]["plain_mesh"]["outcome"], "pass")
        self.assertEqual(r["mesh_rule"]["own_los"]["n_steps"], 5)               # a_1 step 1 left the unit
        self.assertNotIn("outcome", r["indirect_off"]["plain_mesh"])            # a deviation: reported, not ruled
        self.assertEqual(r["indirect_off"]["plain_mesh"]["n_correct"], 3)
        self.assertEqual(r["indirect_on"]["plain_mesh"]["cue_kinds"], {"right": 0, "wrong": 0, "no_cue": 6})
        self.assertEqual(r["indirect_on"]["plain_mesh"]["enclosed"]["n_episodes"], 1)
        self.assertEqual(r["indirect_on"]["line_of_sight_counted"], {"n_steps": 3, "n_correct": 3, "share": 1.0})
        self.assertEqual(res["reading"]["label"], "only_mesh_rule_passes")
        self.assertEqual(len(table), 3)

    def test_different_paths_stop(self):
        cfg = sp.load_cfg()
        s2cfg, _ = sp.load_step2(cfg)
        with tempfile.TemporaryDirectory() as t:
            run = Path(t)
            (run / "selection.json").write_text(json.dumps({"selected": ["a_1"], "positions": {"a_1": 0}, "n_selected": 1,
                                                            "n_scanned": 1, "target": 1, "cap": 1, "reached_target": True,
                                                            "failed_skipped": []}))
            write_render(run, "indirect_on", {"a_1": ([s(0, False, 1)], False)})
            write_render(run, "indirect_off", {"a_1": ([s(0, False, 1), s(1, False, 1)], False)})
            write_render(run, "mesh_rule", {"a_1": ([s(0, False, 1)], False)})
            with self.assertRaises(SystemExit):
                sa.analyse_paths(run, cfg, s2cfg)


if __name__ == "__main__":
    unittest.main()
