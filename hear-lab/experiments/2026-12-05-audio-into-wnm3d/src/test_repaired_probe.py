"""Tests of the probe on the repaired sound and its side readings.  Run: python3.11 -m unittest test_repaired_probe"""
import unittest

import numpy as np

import repaired_detours as D
import repaired_probe as P


def block(mean, lo):
    return {"balanced": {"mean": mean, "lo": lo}}


class Decision(unittest.TestCase):
    def test_levels(self):
        self.assertEqual(P.decide(block(0.65, 0.55)), "GO")
        self.assertEqual(P.decide(block(0.65, 0.549)), "goes to hear-planning")
        self.assertEqual(P.decide(block(0.60, 0.57)), "goes to hear-planning")
        self.assertEqual(P.decide(block(0.599, 0.58)), "NO")


class Detours(unittest.TestCase):
    def test_straight_walk_is_one_and_groups(self):
        self.assertAlmostEqual(D.detour([[0, 0, 1], [1, 0, 1]], [3, 0, 0]), 1.0)
        self.assertAlmostEqual(D.detour([[0, 0, 1], [0, 3, 1]], [4, 0, 0]), 2.0)
        self.assertEqual([D.group(x) for x in (1.49, 1.5, 2.0, 2.01)], ["under 1.5", "1.5 to 2", "1.5 to 2", "over 2"])


class Ring(unittest.TestCase):
    def test_first_arrival_left_then_louder_right(self):
        clip = np.full((2, D.SR * 2), 1e-5, dtype=np.float32)
        s = D.SR // 2 + 20 * (D.SR // 1000)
        clip[0, s:s + 441] = 0.1
        clip[1, s + 441:s + 20000] = 0.5
        r = D.ring(clip, D.SR // 2, D.SR * 2)
        self.assertGreater(r["first_10_ms"], 10)
        self.assertLess(r["second"], -10)

    def test_no_rise_is_none(self):
        self.assertEqual(D.ring(np.full((2, D.SR * 2), 0.1, dtype=np.float32), D.SR // 2, D.SR * 2), {})


class Sight(unittest.TestCase):
    def test_a_wall_blocks_and_the_picture_has_edges(self):
        wall = np.array([[[1, -1, -1], [1, 1, -1], [1, 0, 3]]], dtype=float)
        self.assertTrue(D.blocked(wall, np.zeros(3), np.array([2.0, 0, 0])))
        self.assertFalse(D.blocked(wall, np.zeros(3), np.array([0.9, 0, 0])))
        got = D.in_frame(np.array([[2.0, 0, 0], [2.0, 1.8, 0], [2.0, 1.9, 0], [-2.0, 0, 0]]), [0, 0, 0], [1, 0, 0])
        self.assertEqual(got.tolist(), [True, True, False, False])


if __name__ == "__main__":
    unittest.main()
