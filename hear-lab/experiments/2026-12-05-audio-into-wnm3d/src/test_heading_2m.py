"""Run: python3.11 -m unittest test_heading_2m"""
import unittest

import numpy as np

import heading_2m as H


def walk(turn_deg, metres, step=0.1):
    a = np.radians(turn_deg)
    return [[k * step * np.cos(a), k * step * np.sin(a), 1.3] for k in range(int(round(metres / step)) + 1)]


class Heading(unittest.TestCase):
    def left(self):
        return np.sign(H.s2.source_direction(np.array([0, 0, 1.3]), np.array([1.0, 0, 0]), np.array([1.0, 1.0, 1.3]))["lateral_deg"])

    def test_the_side_after_two_metres(self):
        s = self.left()
        self.assertEqual(H.toward_after(walk(10, 3), [1.0, 0, 0], 40 * s), 1)
        self.assertEqual(H.toward_after(walk(-10, 3), [1.0, 0, 0], 40 * s), 0)

    def test_a_walk_that_turns_back_is_read_at_two_metres(self):
        s = self.left()
        path = walk(-30, 0.5) + [[p[0] + 0.43, p[1] - 0.25, 1.3] for p in walk(60, 2.5)[1:]]
        self.assertEqual(H.toward_after(path, [1.0, 0, 0], 40 * s, 0.4), 0)
        self.assertEqual(H.toward_after(path, [1.0, 0, 0], 40 * s), 1)

    def test_a_short_walk_has_no_side(self):
        self.assertIsNone(H.toward_after(walk(10, 1.9), [1.0, 0, 0], 40.0))

    def pair(self, intact, exchanged):
        ids = [str(k) for k in range(len(intact))]
        return H.contrast(dict(zip(ids, intact)), dict(zip(ids, exchanged)), {e: e for e in ids})

    def test_the_outcomes_have_their_sentences(self):
        r = self.pair([1] * 100 + [0] * 50, [0] * 60 + [1] * 40 + [0] * 50)
        self.assertTrue(r["sentence"].startswith("passes"))
        self.assertIn("no sign", self.pair([1, 0] * 75, [1, 0] * 75)["sentence"])
        self.assertIn("goes away", self.pair([0] * 100 + [1] * 50, [1] * 150)["sentence"])
        self.assertIn("below the bar", self.pair([1] * 80 + [0] * 70, [0] * 10 + [1] * 70 + [0] * 70)["sentence"])
        self.assertIn("underpowered, 80", self.pair([1, 0] * 40, [1, 0] * 40)["sentence"])

    def test_a_miss_says_when_few_walks_reach_2_m(self):
        words = "; few walks reach 2 m: only 76 of 180 starts do in both, so a miss says little"
        for both, says in ((76, True), (77, False)):
            v = [1, 0] * (both // 2) + [1] * (both % 2)
            r = self.pair(v + [None] * (180 - both), v + [None] * (180 - both))
            self.assertEqual((r["reached"]["both"], r["sentence"].startswith("does not pass"), r["sentence"].endswith(words)), (both, True, says))
            self.assertNotIn("underpowered", r["sentence"])
        r = self.pair([1] * 60 + [0] * 16 + [None] * 104, [0] * 60 + [1] * 16 + [None] * 104)
        self.assertEqual((r["reached"]["both"], r["sentence"]), (76, "passes: the side of the sound moves the heading"))
        r = self.pair([None] * 100 + [1] * 80, [None] * 180)
        self.assertIn("heading not shown", r["sentence"])
        self.assertIn("only 0 of 180", r["sentence"])

    def test_stops_alone_do_not_pass_as_a_heading(self):
        r = self.pair([1, 0] * 75, [None, None, None] * 20 + [1, 0] * 45)
        self.assertGreaterEqual(r["intact_minus_exchanged"]["mean"], 0.10)
        self.assertEqual(r["on_pairs_that_reach"]["mean"], 0.0)
        self.assertIn("heading not shown", r["sentence"])

    def test_audio_off_needs_the_pairs_too(self):
        ids = [str(k) for k in range(150)]
        d = lambda v: dict(zip(ids, v))   # noqa: E731
        read = lambda a, b: H.contrast(d(a), d(b), {e: e for e in ids}, H.sentence_off)["sentence"]   # noqa: E731
        self.assertIn("not shown", read([1, 0] * 75, [None] * 60 + [1, 0] * 45))
        self.assertIn("heads to", read([1] * 100 + [0] * 50, [0] * 60 + [1] * 40 + [0] * 50))
        self.assertIn("no gain", read([1, 0] * 75, [1, 0] * 75))

    def test_the_raster_route_side(self):
        row = {"path_raster_world_x": [0, 0, -1, -2], "path_raster_world_y": [0, 1, 2, 3], "start_facing_heading_degrees": 90.0}
        self.assertEqual(H.raster_toward(row, 30.0, 2.0), 1)
        self.assertEqual(H.raster_toward(row, -30.0, 2.0), 0)

    def test_power_of_no_effect_is_small_and_grows_with_the_effect(self):
        p = [H.power(150, 0.35, d, draws=20000) for d in (0.0, 0.10, 0.20)]
        self.assertLess(p[0], 0.04)
        self.assertLess(p[1], p[2])


if __name__ == "__main__":
    unittest.main()
