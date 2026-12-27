import unittest

import numpy as np

import heading_2m as H
import side_sizing as Z


class Sizing(unittest.TestCase):
    def test_one_start_per_room_is_the_merged_guard(self):
        got = Z.chances((150, 0), 0.2, 0.775, 0.0, 20000)
        self.assertAlmostEqual(got["bar"], H.guard(150, (0.775, 0.775), 0.2)["bar_and_pairs"], delta=0.02)
        self.assertLess(got["gain_over_silence_too"], got["bar"])

    def test_both_parts_ask_for_more(self):
        got = Z.chances((150, 0), 0.2, 0.775, 0.0, 5000)
        self.assertLess(got["bar_in_both_parts"], got["bar"])
        self.assertLess(got["gain_over_silence_too_in_both_parts"], got["gain_over_silence_too"])
        self.assertGreater(Z.chances((150, 0), 0.6, 0.775, 0.0, 5000)["bar_in_both_parts"], 0.95)

    def test_no_effect_rarely_passes(self):
        self.assertLess(Z.chances((193, 69), 0.0, 0.775, 0.5, 5000)["bar"], 0.03)

    def test_second_starts_that_end_alike_add_nothing(self):
        one, apart, alike = (Z.chances(s, 0.2, 0.775, a, 10000)["bar"] for s, a in (((60, 0), 0.0), ((60, 60), 0.0), ((60, 60), 1.0)))
        self.assertAlmostEqual(alike, one, delta=0.02)
        self.assertGreater(apart, one + 0.1)

    def test_rooms_are_the_unit(self):
        x = np.array([[1.0, 0.0, 1.0, 0.0]])
        self.assertLess(Z.lower(x, np.array([0, 1, 0, 1]), 2)[1][0], Z.lower(x, np.arange(4), 4)[1][0])

    def test_hours(self):
        self.assertEqual(Z.hours(150, 3.5), 4.5)


if __name__ == "__main__":
    unittest.main()
