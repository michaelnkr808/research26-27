"""Unit tests for m2_power (exact arithmetic checks; no data). Run from src/:
    /opt/homebrew/bin/python3.11 -m unittest test_m2_power
"""
import io
import math
import sys
import unittest
from contextlib import redirect_stdout
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m2_power as mp  # noqa: E402


def exact_pass_probability(n, s, d):
    """Independent check: exact rational sum over every trinomial cell, with the pass rule written out again."""
    p10, p01, pr = (s + d) / 2, (s - d) / 2, 1 - s
    total = Fraction(0)
    for b in range(n + 1):
        for c in range(n - b + 1):
            m, k = b + c, min(b, c)
            p = Fraction(1) if m == 0 else min(Fraction(1), 2 * Fraction(sum(math.comb(m, i) for i in range(k + 1)), 2 ** m))
            if Fraction(b - c, n) >= Fraction(5, 100) and p < Fraction(5, 100):
                coef = math.comb(n, b) * math.comb(n - b, c)
                total += coef * p10 ** b * p01 ** c * pr ** (n - b - c)
    return total


def conditional_pass_probability(n, s, d):
    """Second route: P = sum_m P(M = m) P(pass | m), M ~ Binomial(n, s), B | m ~ Binomial(m, (s + d) / (2 s))."""
    q = (s + d) / (2 * s)
    total = 0.0
    for m in range(n + 1):
        pm = math.comb(n, m) * s ** m * (1 - s) ** (n - m)
        for b in range(m + 1):
            if mp.passes(b, m - b, n):
                total += pm * math.comb(m, b) * q ** b * (1 - q) ** (m - b)
    return total


class TestMcNemar(unittest.TestCase):
    def test_known_values(self):
        self.assertAlmostEqual(mp.mcnemar_p(10, 1), 2 * (1 + 11) / 2048, places=15)   # m = 11
        self.assertEqual(mp.mcnemar_p(5, 5), 1.0)
        self.assertEqual(mp.mcnemar_p(0, 0), 1.0)
        self.assertTrue(mp.mcnemar_below_alpha(6, 0))      # 2 / 64 = 0.03125
        self.assertFalse(mp.mcnemar_below_alpha(5, 0))     # 2 / 32 = 0.0625
        self.assertFalse(mp.mcnemar_below_alpha(0, 0))

    def test_integer_test_matches_float(self):
        for b in range(61):
            for c in range(61):
                self.assertEqual(mp.mcnemar_below_alpha(b, c), mp.mcnemar_p(b, c) < 0.05, (b, c))

    def test_symmetric(self):
        for b, c in ((3, 12), (20, 7), (0, 9)):
            self.assertEqual(mp.mcnemar_p(b, c), mp.mcnemar_p(c, b))


class TestBar(unittest.TestCase):
    def test_five_points_boundary(self):
        self.assertTrue(mp.passes(15, 0, 300))
        self.assertFalse(mp.passes(14, 0, 300))
        self.assertTrue(mp.passes(19, 0, 369))      # 5 % of 369 is 18.45
        self.assertFalse(mp.passes(18, 0, 369))

    def test_significance_needed(self):
        self.assertFalse(mp.passes(45, 30, 300))     # 15 net, p about 0.1
        self.assertTrue(mp.passes(35, 15, 300))      # 20 net, p about 0.007

    def test_bad_counts(self):
        with self.assertRaises(ValueError):
            mp.passes(200, 200, 300)


class TestProbability(unittest.TestCase):
    def test_exact_rational_small_n(self):
        for s, d in ((Fraction(1, 5), Fraction(1, 10)), (Fraction(2, 5), Fraction(3, 20)), (Fraction(3, 10), Fraction(0))):
            want = float(exact_pass_probability(30, s, d))
            got = mp.pass_probability(30, float(s), float(d))
            self.assertAlmostEqual(got, want, places=12, msg=(s, d))

    def test_conditional_route_agrees(self):
        for n, s, d in ((80, 0.2, 0.075), (120, 0.1, 0.05), (60, 0.4, 0.4)):
            self.assertAlmostEqual(mp.pass_probability(n, s, d), conditional_pass_probability(n, s, d), places=12)

    def test_difference_outside_share_refused(self):
        with self.assertRaises(ValueError):
            mp.pass_probability(50, 0.10, 0.15)
        with self.assertRaises(ValueError):
            mp.pass_probability(50, 0.10, -0.01)

    def test_monotone_in_difference(self):
        cells = mp.pass_cells(100)
        ps = [mp.pass_probability(100, 0.3, k / 200, cells) for k in range(0, 61)]
        self.assertTrue(all(a <= b + 1e-15 for a, b in zip(ps, ps[1:])))

    def test_smallest_difference_is_the_first_on_the_grid(self):
        cells = mp.pass_cells(150)
        d = mp.smallest_difference(150, 0.2, 0.8, cells)
        self.assertIsNotNone(d)
        self.assertGreaterEqual(mp.pass_probability(150, 0.2, d, cells), 0.8)
        self.assertLess(mp.pass_probability(150, 0.2, d - 0.005, cells), 0.8)

    def test_planning_cross_check_value(self):
        # planning's separate computation (brief, 2026-12-07): n 300, share 0.20, difference 0.075 gave 0.808
        self.assertEqual(round(mp.pass_probability(300, 0.20, 0.075), 3), 0.808)


class TestCli(unittest.TestCase):
    def test_main_prints_table(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = mp.main(["--n", "40", "--shares", "0.2", "--diffs", "0.1", "0.3"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("smallest d with P>=0.80", out)
        self.assertIn("n/a", out)


if __name__ == "__main__":
    unittest.main()
