import json
import math
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

import teacher_turns as TT


def arc_path(n, radius, left=True, step=0.05):
    pts = []
    for i in range(n):
        a = i * step / radius
        y = radius * (1 - math.cos(a))
        pts.append((radius * math.sin(a), y if left else -y))
    return np.array(pts)


class TeacherTurns(unittest.TestCase):
    def test_straight_path_has_no_turn(self):
        p = np.column_stack([np.arange(60) * 0.05, np.zeros(60)])
        ext = TT.build_extrinsics(p[::3], 0.0)
        bt = TT.block_turn(ext, 0)
        self.assertAlmostEqual(bt["turn_deg"], 0.0, places=4)
        self.assertAlmostEqual(bt["move_bearing_deg"], 0.0, places=4)

    def test_left_arc_turns_left_and_right_arc_right(self):
        for left, sign in ((True, 1), (False, -1)):
            p = arc_path(120, 2.0, left=left)
            ext = TT.build_extrinsics(p[::3], 0.0)
            turn = TT.block_turn(ext, 2)["turn_deg"]
            self.assertEqual(int(np.sign(turn)), sign)
            self.assertGreater(abs(turn), 5.0)

    def test_toward_and_zero(self):
        self.assertEqual(TT.toward(10.0, 30.0), 1)
        self.assertEqual(TT.toward(-10.0, 30.0), 0)
        self.assertEqual(TT.toward(0.0, 30.0), 0)
        self.assertEqual(TT.toward(-3.0, -25.0), 1)

    def test_smoothing_keeps_a_straight_line(self):
        p = np.column_stack([np.arange(10) * 0.15, np.zeros(10), np.zeros(10)]).astype(np.float32)
        s = TT.smooth_nav_xy(p)
        self.assertTrue(np.allclose(s, p, atol=1e-6))

    def test_pairs_by_level(self):
        base = {"t": 0, "bearing": 0.0}
        s = [
            dict(base, episode="A_1", scene="A", lateral=30.0, los=False, turn=20.0, xy=(0.0, 0.0), yaw=0.0),
            dict(base, episode="A_2", scene="A", lateral=-30.0, los=False, turn=-20.0, xy=(0.1, 0.0), yaw=5.0),
            dict(base, episode="A_3", scene="A", lateral=-30.0, los=False, turn=20.0, xy=(0.0, 0.1), yaw=-5.0),
            dict(base, episode="A_1", scene="A", lateral=-30.0, los=False, turn=-20.0, xy=(0.0, 0.05), yaw=0.0),
            dict(base, episode="B_1", scene="B", lateral=-30.0, los=False, turn=-20.0, xy=(0.0, 0.0), yaw=0.0),
            dict(base, episode="A_4", scene="A", lateral=-30.0, los=False, turn=-20.0, xy=(2.0, 0.0), yaw=0.0),
        ]
        r = TT.count_pairs(s, 0.3, 15.0)
        self.assertEqual(r["pose_matched"]["pairs"], 5)
        self.assertEqual(r["P1"]["pairs"], 2)
        self.assertEqual(r["P2"]["pairs"], 1)
        self.assertEqual(r["P3"]["pairs"], 1)
        self.assertEqual(r["P3"]["scenes"], 1)
        self.assertEqual(TT.pair_sentence(r["P3"]), "few usable pairs exist")

    def test_source_placement_round_trip(self):
        p = arc_path(90, 3.0, left=True)
        ext = TT.build_extrinsics(p[::3], 0.0)
        lat = TT.lateral_along(ext, TT.source_local(40.0, 4.0))
        self.assertAlmostEqual(lat[0], 40.0, places=4)
        self.assertGreater(lat[0], lat[5])

    def test_resample_path_endpoints_and_count(self):
        raw = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
        r = TT.resample_path(raw, 21)
        self.assertEqual(r.shape, (21, 2))
        self.assertTrue(np.allclose(r[0], [0, 0]) and np.allclose(r[-1], [1, 1]))
        self.assertTrue(np.allclose(r[10], [1, 0]))


RESULTS = Path(os.environ.get("HEARLAB_RESULTS", Path(__file__).resolve().parents[1] / "results"))
ACTIONS = RESULTS / "train-fs1" / "actions" / "actions.jsonl"
POSES = RESULTS / "stopd-v1" / "export" / "poses"


@unittest.skipUnless(ACTIONS.exists() and POSES.exists(), "saved labels and kept poses are local to the main checkout")
class SavedLabels(unittest.TestCase):
    def test_rebuilt_labels_match_the_saved_ones(self):
        cache = {}

        def ext_of(e):
            if e not in cache:
                cache[e] = TT.collector_ext(json.loads((POSES / f"{e}.json").read_text(encoding="utf-8")))
            return cache[e]

        v = TT.validate_saved(RESULTS, ext_of)
        self.assertEqual(v["n"], 544)
        self.assertTrue(v["passes"])
        self.assertLess(v["median_abs_err"]["dyaw_rad"], 0.05)


if __name__ == "__main__":
    unittest.main()
