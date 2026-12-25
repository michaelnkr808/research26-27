#!/usr/bin/env python3
"""Tests of the repaired acoustic mesh (geometry.opening_linings, repaired_excludes, both callers) and of mesh_check.py.

  python -m unittest test_mesh_check
"""
import copy
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mesh_check as M  # noqa: E402
import geometry as G  # noqa: E402
import stopc_paths as sp  # noqa: E402


def box(ident, label, lo, hi, turn=0.0):
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    c, s = np.cos(turn), np.sin(turn)
    pts = [(x, y, z) for z in (z0, z1) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    return {"ins_id": ident, "label": label,
            "bounding_box": [{"x": c * x - s * y, "y": s * x + c * y, "z": z} for x, y, z in pts]}


def scene(turn=0.0):
    c, s = np.cos(turn), np.sin(turn)
    r = lambda x, y, z=0.0: [c * x - s * y, s * x + c * y, z]
    walls = [{"location": [r(-3, 0)[:2], r(3, 0)[:2]], "thickness": 0.2, "height": 2.8}]
    holes = [{"type": "DOOR", "thickness": 0.2, "profile": [r(0, 0, 0), r(0.9, 0, 0), r(0.9, 0, 2.1), r(0, 0, 2.1)]},
             {"type": "WINDOW", "thickness": 0.2, "profile": [r(-2, 0, 0.9), r(-1, 0, 0.9), r(-1, 0, 2.0), r(-2, 0, 2.0)]}]
    labels = [box("1", "other", (0, -0.1, 0), (0.9, 0.1, 2.1), turn),
              box("2", "curtain", (-0.5, -0.1, 0), (1.4, 0.1, 2.1), turn),
              box("3", "cabinet", (0, -0.1, 0), (0.9, 0.1, 1.2), turn),
              box("4", "wardrobe", (0, 0.4, 0), (0.9, 0.6, 2.1), turn),
              box("5", "other", (-2, -0.1, 0.9), (-1, 0.1, 2.0), turn),
              box("6", "wardrobe", (1.5, 0.5, 0), (2.5, 1.5, 2.0), turn),
              box("7", "cup", (1.9, 0.9, 1.0), (2.1, 1.1, 1.2), turn)]
    return {"walls": walls, "holes": holes, "rooms": []}, labels


class Repair(unittest.TestCase):
    def test_a_walk_through_hole_counts_and_a_hatch_does_not(self):
        structure, labels = scene()
        structure["holes"][0]["type"] = structure["holes"][1]["type"] = "HOLE"
        self.assertEqual(G.opening_linings(structure, labels), ["1"])

    def test_only_the_box_that_fills_the_door_is_a_lining(self):
        for turn in (0.0, 0.4, 1.57):
            self.assertEqual(G.opening_linings(*scene(turn)), ["1"])

    def test_the_repair_takes_out_target_container_and_lining(self):
        structure, labels = scene()
        src = G.box_corners(labels[6]).mean(0)
        self.assertEqual(G.repaired_excludes(structure, labels, "7", src), ["7", "1", "6"])

    def test_both_callers_build_the_same_mesh(self):
        import c3lib
        import stope_audio_service as SV
        structure, labels = scene()
        with tempfile.TemporaryDirectory() as d:
            sc = Path(d) / "s"
            sc.mkdir()
            (sc / "structure.json").write_text(json.dumps(structure))
            (sc / "labels.json").write_text(json.dumps(labels))
            mat = Path(d) / "RLRAudioPropagationPkg" / "data" / "mp3d_material_config.json"
            mat.parent.mkdir(parents=True)
            mat.write_text(json.dumps({"materials": [{"name": "Default", "labels": ["default"]}]}))
            b = object.__new__(SV.RLRBackend)
            b.cfg, b.scenes_root, b.rlr_root = {"source": {"exclude_target_box_from_mesh": True}}, Path(d), Path(d)
            b.mesh_rule = None
            old = b.scene_mesh("s", "7")[1]
            b.mesh_rule = "repair"
            live = b.scene_mesh("s", "7")[1]
            self.assertEqual(b.boxes_left_out, 3)
            geo = types.SimpleNamespace(**vars(G))
            sp.install_mesh_rule(geo, c3lib, "repair")
            path = geo.build_scene_mesh(sc, mat, lambda q: np.asarray(q, dtype=np.float64), exclude_ins_ids=["7"])
            self.assertEqual([p.ident for p in live.parts if p.kind == "box"], ["2", "3", "4", "5"])
            self.assertEqual([p.ident for p in old.parts if p.kind == "box"], ["1", "2", "3", "4", "5", "6"])
            np.testing.assert_array_equal(live.vertices, path.vertices)
            np.testing.assert_array_equal(live.faces, path.faces)
            with self.assertRaises(RuntimeError):
                sp.install_mesh_rule(geo, c3lib, True)
            with self.assertRaises(ValueError):
                sp.install_mesh_rule(types.SimpleNamespace(**vars(G)), c3lib, "repiar")


def tables(cfg, quiet_repaired=0.0, agree_500=0.5, agree_5000=0.9, los_right=1.0):
    rng, T = np.random.default_rng(0), {}
    keys = [(f"s{i % 20}_{i}", k) for i in range(100) for k in range(10)]
    los = {k: k[1] < 3 for k in keys}
    true = {k: 1 if rng.random() < 0.5 else -1 for k in keys}
    first = {k: 1.0 if rng.random() < 0.5 else -1.0 for k in keys}
    u, v, w = ({k: rng.random() for k in keys} for _ in range(3))
    for m in ("old", "repaired"):
        for r in (500, 5000):
            for d in (1, 2):
                a = agree_500 if m == "old" or r == 500 else agree_5000
                q = 0.4 if m == "old" else quiet_repaired
                T[M.name_of(m, r, d)] = {k: {
                    "episode_id": k[0], "k": k[1], "scene": k[0].split("_")[0], "los": los[k], "lateral_deg": 40.0 * true[k],
                    "true_side": true[k], "cue_side": true[k] if not (m == "repaired" and w[k] > los_right) else -true[k],
                    "level_dbfs": -20.0 if los[k] else -200.0 if u[k] < q else -50.0,
                    "newest_dbfs": -20.0 if los[k] else -200.0 if u[k] < q else -50.0,
                    "ear_db": first[k] if d == 1 or v[k] < a else -first[k]} for k in keys}
    known = [{x: r[x] for x in ("episode_id", "k", "level_dbfs", "los", "cue_side")} for r in T["old-r500-d1"].values()]
    return T, known


class Read(unittest.TestCase):
    def setUp(self):
        self.cfg = M.load_cfg()
        self.cfg["reading"]["boot"]["resamples"] = 500

    def go(self, **kw):
        T, known = tables(self.cfg, **kw)
        return M.read(T, known, 0.0, self.cfg)

    def test_more_rays_only_when_they_help(self):
        a = self.go()
        self.assertEqual((a["choice"]["mesh"], a["choice"]["rays"], a["choice"]["side_repeats"]), ("repaired", 5000, True))
        b = self.go(agree_500=0.9)
        self.assertEqual((b["choice"]["rays"], b["choice"]["side_repeats"]), (500, True))
        c = self.go(agree_5000=0.5)
        self.assertIn("no claim may rest on it", c["reading"])

    def test_the_repair_can_fail(self):
        self.assertIn("not enough", self.go(quiet_repaired=0.3)["reading"])
        self.assertIn("harms the line-of-sight", self.go(los_right=0.9)["reading"])

    def test_the_noise_figures_sit_beside_the_bars(self):
        n = self.go()["beside_noise"]["repaired-r5000"]
        self.assertEqual(n["line_of_sight"]["share_below_dbfs"], {"-67.4": 0.0, "-57.4": 0.0, "-47.4": 0.0})
        self.assertEqual(n["out_of_sight"]["share_below_dbfs"], {"-67.4": 0.0, "-57.4": 0.0, "-47.4": 1.0})
        self.assertEqual(n["line_of_sight"]["time_cue_on_the_true_side"]["mean"], 1.0)
        self.assertAlmostEqual(n["out_of_sight"]["louder_ear_same_in_both_draws"]["mean"], 0.9, delta=0.05)

    def test_a_wrong_known_answer_stops_the_reading(self):
        T, known = tables(self.cfg)
        for r in known:
            r["level_dbfs"] = -20.0
        out = M.read(T, known, 0.0, self.cfg)
        self.assertIn("not read", out["reading"])
        self.assertNotIn("choice", out)
        with self.assertRaises(SystemExit):
            M.read(T, known[1:], 0.0, self.cfg)

    def test_the_louder_ear_has_the_sign_of_step_2(self):
        import step2lib as s2
        left = s2.source_direction(np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))["true_side"]
        self.assertEqual(left, 1)
        self.assertGreater(M.ear_difference_db(np.array([[1.0, -1.0], [0.1, -0.1]])), 0)

    def test_the_rays_are_multiples_of_the_base(self):
        import yaml
        s2 = yaml.safe_load((M.EXP / self.cfg["step2"]["config"]).read_text())
        for r in self.cfg["conditions"]["rays"]:
            self.assertEqual(r % s2["rlr"]["overrides"]["indirectRayCount"], 0)


if __name__ == "__main__":
    unittest.main()
