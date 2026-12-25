import unittest

import numpy as np

import near_silent_why as W


def box(lo, hi):
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], dtype=float)
    q = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    return np.array([[c[a], c[b], c[d]] for a, b, d, _ in q] + [[c[a], c[d], c[e]] for a, _, d, e in q])


class TestWhy(unittest.TestCase):
    def names(self, tri, listener, end, source, cell):
        g = W.Grid([0, 0, 0], [4, 4, 3], cell)
        r = g.regions(g.flat(W.surface_points(tri, cell / 4)))
        return W.name_of(*(g.place(r, p) for p in (listener, end, source)))

    def test_a_closed_box_seals_and_an_open_one_does_not(self):
        tilt = np.array([[np.cos(0.4), -np.sin(0.4), 0], [np.sin(0.4), np.cos(0.4), 0], [0, 0, 1]])
        for cell in W.CELLS:
            b = (box([1.0, 1.0, 0.5], [2.0, 2.0, 1.5]) - [1.5, 1.5, 0]) @ tilt.T + [1.5, 1.5, 0]
            self.assertEqual(self.names(b, [3.5, 3.5, 1.3], [3, 1, 1.3], [1.5, 1.5, 1.0], cell), "boxed_in")
            self.assertEqual(self.names(b[1:], [3.5, 3.5, 1.3], [3, 1, 1.3], [1.5, 1.5, 1.0], cell), "open")
            self.assertEqual(self.names(b, [1.5, 1.5, 1.0], [3, 1, 1.3], [3.5, 3.5, 1.3], cell), "walk_cut")

    def test_a_long_thin_triangle_is_covered(self):
        t = np.array([[[0, 0, 0], [3, 0, 0], [3, 0.2, 0]]], dtype=float)
        p = W.surface_points(t, 0.02)
        self.assertLess(len(p), 5000)
        for q in ([1.5, 0.05, 0], [2.99, 0.19, 0], [3, 0.1, 0]):
            self.assertLess(np.linalg.norm(p - q, axis=1).min(), 0.02)

    def test_crossings_name_the_first_surface(self):
        eyes = np.array([[0.0, 1.5, 1.0], [0.5, 1.5, 1.0], [3.0, 1.5, 1.0], [3.5, 1.5, 1.0]])
        c = W.crossings(eyes, box([1.0, 1.0, 0.5], [2.0, 2.0, 1.5]))
        self.assertEqual([x[0] for x in c], [1])
        self.assertAlmostEqual(c[0][2][0], 1.0)

    def test_ahead_is_positive_on_the_left(self):
        eyes = np.array([[0, 0, 1.3], [1, 0, 1.3], [1, 1, 1.3], [1, 5, 1.3]], dtype=float)
        self.assertAlmostEqual(W.ahead(eyes, [1, 0, 0], 0, 2.0), 45.0)
        self.assertEqual(W.ahead(eyes, [1, 0, 0], 3, 2.0), 0.0)

    def test_a_cue_that_follows_the_way_is_read_as_that(self):
        rng = np.random.default_rng(0)
        units = []
        for i in range(400):
            s, w = rng.choice([-1, 1], 2)
            units.append({"scene": str(i % 20), "enclosed": bool(i % 2), "source": int(s), "cue": int(w if i % 10 else -w),
                          **{f"ahead_{m:g}": int(w) for m in W.AHEAD_M}, **{f"turn_{h}": int(w) for h, _ in W.TURNS},
                          "t1": [int(s)] * 3, "ild_ipd": None})
        b = W.read_b(units)
        self.assertEqual(b["reading"], "the audible cue points at the way there, not at the source")
        self.assertEqual(b["ahead_2"]["opposite_probe_t1_on_the_way"]["share"], 0.0)
        self.assertEqual(W.reading_b({"n": 99, "n_scenes": 20, "lo": 0.9, "hi": 1.0}), "not read: too few windows or scenes")

    def test_a_door_leaf_is_thin_tall_and_at_a_door(self):
        hole = [np.array([[0.0, 0.0], [0.9, 0.0]])]
        a = 0.6
        turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        leaf = box([0, -0.05, 0], [0.9, 0.05, 2.1]).reshape(-1, 3)
        self.assertTrue(W.is_door_leaf(leaf, hole))
        self.assertTrue(W.is_door_leaf(leaf @ turn.T, [hole[0] @ turn[:2, :2].T]))
        self.assertFalse(W.is_door_leaf(leaf + [3, 0, 0], hole))
        self.assertFalse(W.is_door_leaf(leaf * [1, 1, 0.5], hole))
        self.assertFalse(W.is_door_leaf(leaf * [1, 6, 1], hole))

    def test_reading_a(self):
        s = lambda **k: {**{n: 0.0 for n in W.NAMES}, "n": 10, **k}
        t = {"line_of_sight": s(open=1.0), "quiet": s(boxed_in=0.7, walk_cut=0.2, open=0.1), "audible": s(open=0.9, boxed_in=0.1)}
        self.assertEqual(W.reading_a({"0.05": t, "0.1": t}), "sound through walls only; mostly our source placement")
        self.assertIn("settings", W.reading_a({"0.05": {**t, "quiet": s(open=0.5, boxed_in=0.5)}, "0.1": {**t, "quiet": s(open=0.5, boxed_in=0.5)}}))
        self.assertIn("cell size", W.reading_a({"0.05": t, "0.1": {**t, "audible": s(open=0.5, boxed_in=0.5)}}))
        self.assertIn("line-of-sight", W.reading_a({"0.05": {**t, "line_of_sight": s(open=0.5)}, "0.1": t}))


if __name__ == "__main__":
    unittest.main()
