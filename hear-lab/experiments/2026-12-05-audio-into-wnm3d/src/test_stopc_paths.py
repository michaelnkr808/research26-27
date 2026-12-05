"""stop C path part: variant settings, S3-9's mesh-rule wrapper, the selection command, the run's allow list."""
import json
import subprocess
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

import stopc_paths as sp


class Variant(unittest.TestCase):
    def setUp(self):
        self.s2 = {"rlr": {"overrides": {"transmission": True, "indirectRayCount": 500}},
                   "source": {"exclude_target_box_from_mesh": True}}

    def test_indirect_on_leaves_step2_untouched(self):
        c = sp.variant_cfg(self.s2, {"indirect": None, "mesh_rule": False})
        self.assertEqual(c["rlr"]["overrides"], {"transmission": True, "indirectRayCount": 500})
        self.assertNotIn("indirect", self.s2["rlr"]["overrides"])      # the input is not changed

    def test_indirect_off_sets_the_flag_only(self):
        c = sp.variant_cfg(self.s2, {"indirect": False, "mesh_rule": False})
        self.assertEqual(c["rlr"]["overrides"], {"transmission": True, "indirectRayCount": 500, "indirect": False})

    def test_mesh_rule_needs_target_exclusion(self):
        s = json.loads(json.dumps(self.s2))
        s["source"]["exclude_target_box_from_mesh"] = False
        with self.assertRaises(ValueError):
            sp.variant_cfg(s, {"indirect": None, "mesh_rule": True})

    def test_config_variants(self):
        cfg = sp.load_cfg()
        self.assertEqual(cfg["renders"]["indirect_off"]["indirect"], False)
        self.assertIsNone(cfg["renders"]["indirect_on"]["indirect"])
        self.assertTrue(cfg["renders"]["mesh_rule"]["mesh_rule"])
        self.assertEqual(cfg["stop_rule"]["candidates"], ["indirect_on", "mesh_rule"])


class MeshRule(unittest.TestCase):
    def test_wrapper_adds_containing_boxes(self):
        calls = []
        labels = [{"ins_id": "5", "bounding_box": "B5"}, {"ins_id": "7", "bounding_box": "B7"}]

        def orig(scene_dir, mat, fmap, exclude_ins_ids=()):
            calls.append(list(exclude_ins_ids))
            return "mesh"

        corners = np.array([[0, 0, 0], [2, 2, 2]] * 4, dtype=float)
        geo = types.SimpleNamespace(build_scene_mesh=orig, load_scene_files=lambda d: ({}, labels),
                                    boxes_containing=lambda p, lab, skip: ["7"] if np.allclose(p, [1, 1, 1]) else [])
        c3 = types.SimpleNamespace(box_corners=lambda e: corners if e["bounding_box"] == "B5" else None)
        sp.install_mesh_rule(geo, c3)
        self.assertEqual(geo.build_scene_mesh("scene", "mat", None, exclude_ins_ids=["5"]), "mesh")
        self.assertEqual(calls, [["5", "7"]])
        self.assertEqual(sp._MESH_RULE_LAST["extra_excluded"], ["7"])
        first = geo.build_scene_mesh
        sp.install_mesh_rule(geo, c3)                 # installed once only
        self.assertIs(geo.build_scene_mesh, first)
        with self.assertRaises(RuntimeError):
            geo.build_scene_mesh("scene", "mat", None, exclude_ins_ids=[])


class Select(unittest.TestCase):
    def test_select_command_on_made_up_records(self):
        _s2cfg, order = sp.load_step2(sp.load_cfg())
        with tempfile.TemporaryDirectory() as t:
            rd = Path(t) / "render"
            occ = {order[0]: [False, True], order[1]: [True, True], order[2]: [False, False]}
            for eid, los in occ.items():
                d = rd / "episodes" / eid
                d.mkdir(parents=True)
                (d / "steps.jsonl").write_text("".join(json.dumps({"step": i, "los": l, "lateral_deg": 30.0,
                                                                   "cue_side": 0, "true_side": 1}) + "\n"
                                                       for i, l in enumerate(los)))
            (rd / "episode_records.jsonl").write_text("".join(json.dumps({"episode_id": e}) + "\n" for e in occ))
            out = Path(t) / "selection.json"
            rc = sp.main(["select", "--render-dir", str(rd), "--out", str(out), "--ids-out", str(Path(t) / "ids.txt"),
                          "--cap", "3", "--target", "5"])
            self.assertEqual(rc, 0)
            s = json.loads(out.read_text())
            self.assertEqual(s["selected"], [order[0], order[2]])
            self.assertEqual(s["n_occluded_counted"], {order[0]: 1, order[1]: 0, order[2]: 2})
            self.assertEqual((Path(t) / "ids.txt").read_text().split(), [order[0], order[2]])
            with self.assertRaises(SystemExit):        # never overwritten
                sp.main(["select", "--render-dir", str(rd), "--out", str(out), "--cap", "3"])


class AllowList(unittest.TestCase):
    def test_committed_and_local_files(self):
        with tempfile.TemporaryDirectory() as t:
            subprocess.run(["git", "init", "-q", t], check=True)
            run = Path(t) / "stopc-v1"
            sp.main(["init-run", str(run)])

            def ignored(rel):
                return subprocess.run(["git", "-C", t, "check-ignore", "-q", f"stopc-v1/{rel}"]).returncode == 0
            for rel in ("summary.json", "selection.json", "manifest.sha256", ".gitignore", "env/pip-freeze.txt",
                        "paths/mesh_rule/episode_records.jsonl", "r1/indirect_off/render.jsonl",
                        "start/start_counts.json", "export/export_meta.json"):
                self.assertFalse(ignored(rel), rel)
            for rel in ("paths/indirect_on/episodes/x/steps.jsonl", "paths/indirect_on/clips/x_two_ear.wav",
                        "r1/indirect_on/audio/R1.wav", "r1/indirect_on/placements.jsonl",
                        "r1/indirect_on/cues/r1_cues.csv", "summary_episode_table.csv", "export/poses/x.json",
                        "start/start_records.jsonl", "start_lists.jsonl", "steps.log"):
                self.assertTrue(ignored(rel), rel)


if __name__ == "__main__":
    unittest.main()
