"""Tests of side_floor.py. Run from this folder: /opt/homebrew/bin/python3.11 -m unittest test_side_floor"""
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

import side_floor as F


def simulators_inflated(free, margin):
    """inflate_obstacles of GN-Bench-Tools, cell by cell."""
    out = free.copy()
    for by, bx in np.argwhere(~free):
        for y in range(max(by - margin, 0), min(by + margin, free.shape[0] - 1) + 1):
            for x in range(max(bx - margin, 0), min(bx + margin, free.shape[1] - 1) + 1):
                if (x - bx) ** 2 + (y - by) ** 2 <= margin * margin:
                    out[y, x] = False
    return out


def simulators_pixel(wx, wy, o, w, h):
    """transform_from_world_to_pixel of GN-Bench-Tools."""
    sx, sy = (o["upper"][0] - o["lower"][0]) / w, (o["upper"][1] - o["lower"][1]) / h
    px, py = int(round((-wx - o["lower"][0]) / sx - 0.5)), int(round((o["upper"][1] + wy) / sy - 0.5))
    return max(0, min(px, w - 1)), max(0, min(py, h - 1))


class TheMap(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def floor(self, grey, left=-2.0, top=3.0):
        h, w = grey.shape
        o = {"scale": 0.05, "min": [left, top - h * 0.05, 0.1], "max": [left + w * 0.05, top, 1.0], "lower": [left, top - h * 0.05, 0.1], "upper": [left + w * 0.05, top, 1.0]}
        (self.dir / "occupancy.json").write_text(json.dumps(o))
        Image.fromarray(grey.astype(np.uint8), "L").save(self.dir / "occupancy.png")
        return F.Floor(self.dir), o

    def test_free_cells_and_pixels_are_the_simulators(self):
        rng = np.random.default_rng(0)
        grey = np.where(rng.random((70, 90)) < 0.01, rng.integers(0, 200, (70, 90)), rng.integers(200, 256, (70, 90)))
        f, o = self.floor(grey)
        for margin in (0, 4):
            self.assertTrue(np.array_equal(f.away > margin, simulators_inflated(grey >= 200, margin)))
        world = np.c_[-rng.uniform(-2.5, 3.0, 400), -rng.uniform(-1.0, 3.5, 400)]
        x, y = f.cells(world)
        self.assertEqual([simulators_pixel(a, b, o, 90, 70) for a, b in world], list(zip(x.tolist(), y.tolist())))

    def test_a_place_is_put_where_its_raster_point_is(self):
        f, _ = self.floor(np.full((70, 90), 255))
        px, py = np.arange(5, 45), np.arange(60, 20, -1)
        row = {"path_raster_world_x": (-(f.right - px * 0.05)).tolist(), "path_raster_world_y": (-(f.bottom + py * 0.05)).tolist(), "path_raster_pixel_x": px.tolist(), "path_raster_pixel_y": py.tolist()}
        for k in (0, 17, 39):
            self.assertLess(math.dist(f.simulated(row, (row["path_raster_world_x"][k], row["path_raster_world_y"][k])), f.eye_of((px[k], py[k]))), 1e-4)

    def test_a_map_without_an_obstacle_is_free(self):
        f, _ = self.floor(np.full((20, 20), 255))
        self.assertTrue(f.free(np.zeros((1, 2))).all())

    def test_each_cause(self):
        grey = np.full((200, 200), 255)
        grey[:, 40] = 0
        f, _ = self.floor(grey, left=-5.0, top=5.0)
        wall = -(-5.0 + 40.5 * 0.05)
        line = lambda y0, y1, x=0.0: np.c_[np.full(41, x), np.linspace(y0, y1, 41)]
        safe, near, through = line(0, 3), line(0, 3, wall - 0.15), line(0, 3, wall)
        self.assertTrue(f.free(near, 0).all() and not f.free(near).any() and not f.free(through, 0).any())
        ask = lambda walk, left, right, driven, join=1.0: F.verdict(f, walk, join, {1: left, -1: right}, 1, driven)
        self.assertIsNone(F.cause(ask(safe, safe, safe, True)))
        self.assertEqual(F.cause(ask(near, safe, safe, True)), "own side")
        self.assertEqual(F.cause(ask(safe, near, safe, True)), "own side")
        self.assertEqual(F.cause(ask(safe, safe, near, True)), "other side only")
        late = np.concatenate([line(0, 2.5), near[-3:]])
        gone = np.concatenate([line(0, 2.5), through[-3:]])
        self.assertEqual([F.cause(ask(late, safe, safe, d)) for d in (True, False)], [None, None])
        self.assertEqual(F.cause(ask(gone, safe, safe, False)), "rest of the route only")

    def test_the_first_2_m_count_only_for_a_driven_start(self):
        grey = np.full((200, 200), 255)
        grey[0:62, :] = 0
        f, _ = self.floor(grey, left=-5.0, top=5.0)
        walk = np.c_[np.zeros(61), np.linspace(0, -1.8, 61)]
        self.assertTrue(f.free(walk, 0).all())
        self.assertFalse(f.free(walk).all())
        got = [F.cause(F.verdict(f, walk, 1.0, {1: walk[:5], -1: walk[:5]}, 1, d)) for d in (True, False)]
        self.assertEqual(got, ["first 2 m only", None])

    def test_the_eye_of_a_raster_point(self):
        f, _ = self.floor(np.full((60, 80), 255))
        self.assertTrue(np.allclose(f.eye_of((0, 0)), [-2.0 + 80 * 0.05, 3.0 - 60 * 0.05]))
        self.assertTrue(np.allclose(np.subtract(f.eye_of((1, 1)), f.eye_of((0, 0))), [-0.05, 0.05]))


if __name__ == "__main__":
    unittest.main()
