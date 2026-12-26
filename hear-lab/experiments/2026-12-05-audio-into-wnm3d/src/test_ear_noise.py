"""Tests of ear_noise_trial.py. Run from this folder: /opt/homebrew/bin/python3.11 -m unittest test_ear_noise"""
import unittest

import numpy as np

import ear_noise_trial as T


class Hiss(unittest.TestCase):
    def test_level_and_independent_ears(self):
        h = T.hiss("a_1_1", 441000, -44.0)
        self.assertEqual((h.shape, h.dtype), ((2, 441000), np.float32))
        for ear in h:
            self.assertAlmostEqual(20 * np.log10(ear.std()), -44.0, delta=0.1)
        self.assertLess(abs(np.corrcoef(h)[0, 1]), 0.01)

    def test_one_draw_per_episode_that_runs_on(self):
        a = T.hiss("a_1_1", 5000, -44.0)
        self.assertTrue(np.array_equal(a, T.hiss("a_1_1", 5000, -44.0)))
        self.assertTrue(np.array_equal(a, T.hiss("a_1_1", 9000, -44.0)[:, :5000]))
        for other in (T.hiss("a_1_2", 5000, -44.0), T.hiss("a_1_1", 5000, -44.0, draw=1)):
            self.assertLess(abs(np.corrcoef(a[0], other[0])[0, 1]), 0.1)

    def test_a_window_needs_both_levels_above_the_hiss(self):
        row = {"los": True, "distance_m": 3.0, "azimuth_deg": 90.0}
        got = T.shares([{**row, "level_dbfs": -20.0, "newest_dbfs": -20.0}, {**row, "level_dbfs": -20.0, "newest_dbfs": -50.0}, {**row, "los": False, "level_dbfs": -20.0, "newest_dbfs": -20.0}], -44.0)
        self.assertEqual(got["in acoustic sight"], {"windows": 2, "above": 0.5})
        self.assertEqual(got["out of it"]["above"], 1.0)


if __name__ == "__main__":
    unittest.main()
