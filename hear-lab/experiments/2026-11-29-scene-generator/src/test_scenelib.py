"""Known-answer tests of scenelib (Mac, no RLR). Run from this folder:
  /opt/homebrew/bin/python3.11 -m unittest -v test_scenelib test_generate_smoke

Conventions checked against Step 2's own code (step2lib, hear-lab/src/poses.py), not against a copy of them.
The scenes here are made-up rooms written by the tests, not InteriorGS data.
"""
from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scenelib as sl  # noqa: E402
import step2lib as s2  # noqa: E402
import poses  # noqa: E402
import geometry  # noqa: E402

SR = 44100
CFG_SCEN = {"a_gap": {"depth_m": 2.0, "half_width_m": 2.0, "gap_s": [3.5, 6.5]},
            "b_cross": {"depth_m": 2.0, "half_width_m": 2.0},
            "c_same_class": {"n_sources": 3, "azimuth_range_deg": 150.0, "min_separation_deg": 40.0,
                             "distance_m": [1.5, 3.0], "intervals_s": [[0, 4], [3, 7], [6, 10]]}}


def box(x0, y0, x1, y1, z0, z1):
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return [{"x": x, "y": y, "z": z0} for x, y in pts] + [{"x": x, "y": y, "z": z1} for x, y in pts]


def room(size=10.0, boxes=()):
    c = [(0, 0), (size, 0), (size, size), (0, size)]
    walls = [{"location": [list(c[i]), list(c[(i + 1) % 4])], "thickness": 0.1, "height": 2.8} for i in range(4)]
    structure = {"walls": walls, "holes": [], "rooms": [{"profile": [list(p) for p in c], "room_type": "x"}]}
    labels = [{"ins_id": str(i), "label": "thing", "bounding_box": b} for i, b in enumerate(boxes)]
    return structure, labels


def write_room(d: Path, structure, labels):
    d.mkdir(parents=True, exist_ok=True)
    (d / "structure.json").write_text(json.dumps(structure))
    (d / "labels.json").write_text(json.dumps(labels))


def material_json(d: Path) -> Path:
    p = d / "mat.json"
    p.write_text(json.dumps({"materials": [{"name": "Default", "labels": ["default"]}, {"name": "Wall", "labels": ["wall"]},
                                           {"name": "Floor", "labels": ["floor", "ceiling"]}]}))
    return p


class Frames(unittest.TestCase):
    def test_listener_frame_azimuth_sign_matches_step2lib(self):
        for h in range(0, 360, 15):
            eye = np.array([1.0, -2.0, 1.3])
            fwd = sl.heading_forward(h + 0.3)
            for flu, az, side in (((2, 0, 0), 0.0, s2.NONE), ((0, 2, 0), 90.0, s2.LEFT), ((0, -2, 0), -90.0, s2.RIGHT),
                                  ((1, 1, 0), 45.0, s2.LEFT), ((-1, -1, 0), -135.0, s2.RIGHT)):
                p = sl.to_scene(eye, fwd, np.array(flu, float))
                r = sl.relative(eye, fwd, p)
                self.assertAlmostEqual(r["azimuth_deg"], az, places=6)
                self.assertAlmostEqual(r["distance_m"], float(np.linalg.norm(flu)), places=9)
                d = s2.source_direction(eye, fwd, p)
                if side != s2.NONE:
                    self.assertEqual(d["true_side"], side)
            p = sl.to_scene(eye, fwd, np.array([-2.0, 0.0, 0.0]))
            self.assertAlmostEqual(abs(sl.relative(eye, fwd, p)["azimuth_deg"]), 180.0, places=6)

    def test_elevation_sign(self):
        eye, fwd = np.array([0, 0, 1.3]), sl.heading_forward(30)
        self.assertAlmostEqual(sl.relative(eye, fwd, sl.to_scene(eye, fwd, np.array([1.0, 0, 1.0])))["elevation_deg"], 45.0)

    def test_engine_quaternion_left_is_ground_truth_left(self):
        """The RLR listener quaternion (poses.listener_quat_from_forward, what the engine is given) maps the library's
        local -x (the listener's left: local +x is right) onto the direction the ground truth calls azimuth +90."""
        for h in (0, 37, 90, 181, 270, 333):
            fwd = sl.heading_forward(h)
            m = poses.quat_wxyz_to_matrix(poses.listener_quat_from_forward(fwd))
            left_world = m @ np.array([-1.0, 0.0, 0.0])
            eye = np.zeros(3)
            self.assertAlmostEqual(sl.relative(eye, fwd, eye + 2 * left_world)["azimuth_deg"], 90.0, places=6)
            np.testing.assert_allclose(m @ np.array([0, 0, -1.0]), fwd, atol=1e-12)   # local -z = forward


class Designs(unittest.TestCase):
    def d(self, sc, seed=0):
        return sl.design_pair(sc, CFG_SCEN[sc], 10.0, 0.1, 0.0, np.random.default_rng(seed))

    def test_a_gap(self):
        for seed in range(6):
            d = self.d("a_gap", seed)
            p = d.tracks["path"].flu
            self.assertEqual(p.shape, (100, 3))
            np.testing.assert_allclose(np.diff(p[:, 1]), np.diff(p[:, 1])[0])     # constant speed
            self.assertAlmostEqual(abs(p[0, 1]), 2.0)
            self.assertAlmostEqual(abs(np.diff(p[:, 1])[0]) / 0.1, 0.4)           # 0.4 m/s
            h, c = d.variants["hard"][0], d.variants["control"][0]
            self.assertEqual(h.track_per_step, c.track_per_step)                     # same path
            self.assertEqual(h.intervals, [(0.0, 3.5), (6.5, 10.0)])
            self.assertEqual(c.intervals, [(0.0, 10.0)])
            self.assertEqual(d.params["start_side"], "left" if p[0, 1] > 0 else "right")

    def test_b_cross_positions_same_identity_differs(self):
        d = self.d("b_cross")
        eye, fwd = np.array([5.0, 5.0, 1.3]), sl.heading_forward(20)
        pos = {n: sl.to_scene(eye, fwd, t.flu) for n, t in d.tracks.items()}
        km = d.params["meeting_step"]
        self.assertEqual(km, 50)
        np.testing.assert_allclose(pos["left_to_right"][km], pos["right_to_left"][km], atol=1e-12)
        def where(var, sid, k):
            sp = next(s for s in d.variants[var] if s.source_id == sid)
            return pos[sp.track_per_step[k]][k]
        for k in range(100):
            hard = {tuple(np.round(where("hard", s, k), 9)) for s in ("s0", "s1")}
            ctrl = {tuple(np.round(where("control", s, k), 9)) for s in ("s0", "s1")}
            self.assertEqual(hard, ctrl)                                             # same occupied positions
        az = lambda var, sid, k: sl.relative(eye, fwd, where(var, sid, k))["azimuth_deg"]
        self.assertGreater(az("hard", "s0", 0), 0)       # s0 starts on the left
        self.assertLess(az("hard", "s0", 99), 0)         # hard: ends on the right (crossed)
        self.assertGreater(az("control", "s0", 99), 0)   # control: back on the left
        self.assertLess(az("control", "s1", 99), 0)
        for k in range(100):                              # control: never crosses
            self.assertGreaterEqual(az("control", "s0", k), -1e-6)
            self.assertLessEqual(az("control", "s1", k), 1e-6)

    def test_angular_step(self):
        self.assertAlmostEqual(sl.angular_step_deg(0.4, 2.0, 0.1), math.degrees(0.02))
        d = self.d("b_cross")
        eye, fwd = np.zeros(3), sl.heading_forward(0)
        az = [sl.relative(eye, fwd, sl.to_scene(eye, fwd, p))["azimuth_deg"] for p in d.tracks["left_to_right"].flu]
        self.assertLessEqual(np.abs(np.diff(az)).max(), sl.angular_step_deg(0.4, 2.0, 0.1) + 1e-9)
        self.assertGreater(np.abs(np.diff(az)).max(), 0.99 * sl.angular_step_deg(0.4, 2.0, 0.1))

    def test_c_layout(self):
        for seed in range(5):
            d = self.d("c_same_class", seed)
            eye, fwd = np.zeros(3), sl.heading_forward(0)
            az = [sl.relative(eye, fwd, sl.to_scene(eye, fwd, t.flu[0]))["azimuth_deg"] for t in d.tracks.values()]
            dd = [sl.relative(eye, fwd, sl.to_scene(eye, fwd, t.flu[0]))["distance_m"] for t in d.tracks.values()]
            np.testing.assert_allclose(az, d.params["azimuths_deg_design"], atol=1e-9)
            self.assertTrue(all(1.5 <= x <= 3.0 for x in dd))
            a = np.array(az)
            sep = np.abs((a[:, None] - a[None] + 180) % 360 - 180) + 360 * np.eye(3)
            self.assertGreaterEqual(sep.min(), 40.0)
            self.assertEqual(sorted(tuple(s.intervals[0]) for s in d.variants["hard"]), [(0, 4), (3, 7), (6, 10)])
            for h, c in zip(d.variants["hard"], d.variants["control"]):
                self.assertEqual((h.track_per_step, h.intervals), (c.track_per_step, c.intervals))   # same layout


class Signals(unittest.TestCase):
    def test_gate_exact_zero_outside(self):
        g = sl.gate([(0.5, 1.0), (2.0, 2.5)], 3 * SR, SR, 0.01)
        t = np.arange(3 * SR) / SR
        inside = ((t >= 0.5) & (t < 1.0)) | ((t >= 2.0) & (t < 2.5))
        self.assertEqual(float(np.abs(g[~inside]).max()), 0.0)
        self.assertTrue(np.all(g[inside] > 0))
        self.assertTrue(np.all(g[(t >= 0.52) & (t < 0.98)] == 1.0))
        self.assertEqual(int((g[inside] < 1).sum()), 4 * 441)

    def test_constant_ir_matches_full_convolution_both_paths(self):
        rng = np.random.default_rng(1)
        dry = rng.standard_normal(20 * 441)
        ir = rng.standard_normal((2, 700))
        ref = np.stack([np.convolve(dry, ir[c])[: len(dry)] for c in range(2)])
        same = sl.render_source(dry, [ir] * 20, 441, 220)                       # one object: fast path
        copies = sl.render_source(dry, [ir.copy() for _ in range(20)], 441, 220)  # per-step path, equal values
        np.testing.assert_allclose(same, ref, atol=1e-9)
        np.testing.assert_allclose(copies, ref, atol=1e-9)

    def test_matches_step2_synthesize(self):
        """With the looped source as the emitted signal from long before t = 0, render_source equals Step 2's
        synthesize (same crossfade rule), for changing responses."""
        rng = np.random.default_rng(2)
        src = rng.standard_normal(3000)
        irs = [rng.standard_normal((2, 500)) for _ in range(12)]
        N, C, off = 441, 220, 123
        ref = s2.synthesize(src, irs, N, off, C)
        pre = 1000
        dry = s2.looped(src, off - pre, pre + 12 * N)
        got = sl.render_source(dry, irs, N, C, origin=pre)
        np.testing.assert_allclose(got, ref, atol=1e-9)

    def test_crossfade_is_linear_and_continuous(self):
        """Constant emitted signal 1, single-tap responses with gain 1 then gain 3: the output is 1 through step 0,
        then rises linearly to 3 over the C + 1 crossfade samples, then stays at 3 (no jump)."""
        N, C = 100, 40
        dry = np.ones(3 * N)
        a, b = np.array([[1.0], [1.0]]), np.array([[3.0], [3.0]])
        y = sl.render_source(dry, [a, b, b], N, C)
        np.testing.assert_allclose(y[0, :N], 1.0)
        np.testing.assert_allclose(y[0, N: N + C + 1], 1.0 + 2.0 * np.arange(C + 1) / C)
        np.testing.assert_allclose(y[0, N + C:], 3.0)
        self.assertLessEqual(np.abs(np.diff(y[0])).max(), 2.0 / C + 1e-12)

    def test_sounding_intervals_in_output_audio(self):
        """A pure delay of D samples: the source is heard exactly in [start + D, end + D) of each interval and the
        output is zero elsewhere (up to FFT rounding, 1e-12)."""
        rng = np.random.default_rng(3)
        n, D = 100, 300
        N = 441
        clip = rng.standard_normal(SR) + 0.1
        ivs = [(0.0, 3.5), (6.5, 10.0)]
        dry = sl.dry_signal(clip, ivs, n * N, SR, 777, 0.01)
        ir = np.zeros((2, 400)); ir[0, D] = 1.0; ir[1, D + 20] = 0.5
        y = sl.render_source(dry, [ir] * n, N, 220)
        t = np.arange(n * N)
        for ch, d in ((0, D), (1, D + 20)):
            heard = np.zeros(n * N, bool)
            for a_, b_ in ivs:
                heard[(t >= int(a_ * SR) + d) & (t < int(b_ * SR) + d)] = True
            self.assertLess(float(np.abs(y[ch, ~heard]).max()), 1e-12)
            self.assertGreater(float(np.abs(y[ch, heard & (np.abs(np.roll(dry, d)) > 0)]).min()), 0.0)
        chk = sl.interval_check(dry, y, ivs, SR, 10.0)
        self.assertEqual(chk["dry_abs_max_outside_intervals"], 0.0)
        self.assertEqual(chk["silent"][0]["interval_s"], [3.5, 6.5])
        self.assertLess(chk["silent"][0]["rest_db"], -200.0)

    def test_dry_signal_loops_from_offset(self):
        clip = np.arange(10.0) + 1
        d = sl.dry_signal(clip, [(0.0, 1.0)], 25, 25, 7, 0.0)
        np.testing.assert_array_equal(d[:5], [8, 9, 10, 1, 2])


class FreeSpaceAndLos(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.td = tempfile.TemporaryDirectory()
        self.d = Path(self.td.name)
        self.structure, self.labels = room(10.0, [box(4, 4, 6, 6, 0, 2.0)])
        write_room(self.d / "S", self.structure, self.labels)
        self.mesh = geometry.build_scene_mesh(self.d / "S", material_json(self.d), lambda q: np.asarray(q, float))

    def tearDown(self):
        self.td.cleanup()

    def test_free_space(self):
        f = sl.FreeSpace(self.structure, self.labels, 0.3)
        self.assertTrue(f.is_free([2.0, 2.0, 1.3]))
        self.assertFalse(f.is_free([5.0, 5.0, 1.3]))     # inside the box
        self.assertFalse(f.is_free([3.8, 5.0, 1.3]))     # 0.2 m from the box
        self.assertTrue(f.is_free([3.6, 5.0, 1.3]))
        self.assertFalse(f.is_free([0.2, 5.0, 1.3]))     # near a wall
        self.assertFalse(f.is_free([11.0, 5.0, 1.3]))    # outside the room
        self.assertFalse(f.is_free([2.0, 2.0, 2.7]))     # near the ceiling
        self.assertTrue(f.is_free([5.0, 5.0, 2.4]))      # above the box

    def test_segments_blocked(self):
        b = sl.segments_blocked(np.array([2.0, 5.0, 1.3]), np.array([[8.0, 5.0, 1.3], [8.0, 1.0, 1.3], [2.0, 8.0, 1.3]]),
                                self.mesh.vertices, self.mesh.faces, 0.01)
        self.assertEqual(b.tolist(), [True, False, False])
        b = sl.segments_blocked(np.array([2.0, 5.0, 2.5]), np.array([[8.0, 5.0, 2.5]]), self.mesh.vertices, self.mesh.faces, 0.01)
        self.assertEqual(b.tolist(), [False])            # over the box
        b = sl.segments_blocked(np.array([2.0, 5.0, 1.3]), np.array([[4.0, 5.0, 1.3]]), self.mesh.vertices, self.mesh.faces, 0.01)
        self.assertEqual(b.tolist(), [False])            # ends on the face: inside the end margin

    def test_place_pair(self):
        f = sl.FreeSpace(self.structure, self.labels, 0.3)
        for sc in sl.SCENARIOS:
            d = sl.design_pair(sc, CFG_SCEN[sc], 10.0, 0.1, 0.0, np.random.default_rng(0))
            p1 = sl.place_pair(d, f, self.mesh.vertices, self.mesh.faces, 1.3, True, 1.0, 0.01, 3000, np.random.default_rng(5))
            p2 = sl.place_pair(d, f, self.mesh.vertices, self.mesh.faces, 1.3, True, 1.0, 0.01, 3000, np.random.default_rng(5))
            self.assertIsNotNone(p1, sc)
            self.assertEqual(p1.tries, p2.tries)
            np.testing.assert_array_equal(p1.eye, p2.eye)
            self.assertTrue(f.is_free(p1.eye))
            for n, pos in p1.positions.items():
                self.assertTrue(all(f.is_free(q) for q in pos))
                self.assertFalse(sl.segments_blocked(p1.eye, pos, self.mesh.vertices, self.mesh.faces, 0.01).any())
                self.assertTrue(p1.los[n].all())
                np.testing.assert_allclose(pos[:, 2], 1.3)
        tiny, _ = room(3.0)
        f2 = sl.FreeSpace(tiny, [], 0.3)
        d = sl.design_pair("b_cross", CFG_SCEN["b_cross"], 10.0, 0.1, 0.0, np.random.default_rng(0))
        self.assertIsNone(sl.place_pair(d, f2, np.zeros((0, 3)), np.zeros((0, 3), int), 1.3, True, 1.0, 0.01, 50,
                                        np.random.default_rng(0)))


class Clips(unittest.TestCase):
    def test_telephone_only(self):
        tel = [sl.Clip("ss_telephone", "telephone", "none", "listening_only")]
        rules = {"b_cross": "distinct_classes", "c_allow_repeated_clip": True}
        rng = np.random.default_rng(0)
        self.assertEqual([c.clip_id for c in sl.assign_clips("a_gap", "hard", 1, tel, rules, rng)["clips"]], ["ss_telephone"])
        self.assertIn("error", sl.assign_clips("b_cross", "hard", 2, tel, rules, rng))
        r = sl.assign_clips("c_same_class", "hard", 3, tel, rules, rng)
        self.assertTrue(r["repeated_clip"]) ; self.assertEqual(len(r["clips"]), 3)
        self.assertIn("error", sl.assign_clips("c_same_class", "control", 3, tel, rules, rng))
        self.assertIn("error", sl.assign_clips("c_same_class", "hard", 3, tel, dict(rules, c_allow_repeated_clip=False), rng))

    def test_more_clips(self):
        cl = [sl.Clip(f"c{i}", cls, "cc0", "scored") for i, cls in enumerate(["dog", "dog", "dog", "bell", "speech"])]
        rules = {"b_cross": "distinct_classes", "c_allow_repeated_clip": True}
        for s in range(10):
            rng = np.random.default_rng(s)
            b = sl.assign_clips("b_cross", "hard", 2, cl, rules, rng)["clips"]
            self.assertNotEqual(b[0].cls, b[1].cls)
            ctrl = sl.assign_clips("c_same_class", "control", 3, cl, rules, rng)["clips"]
            self.assertEqual(len({c.cls for c in ctrl}), 3)
            h = sl.assign_clips("c_same_class", "hard", 3, cl, rules, np.random.default_rng(s))
            if "repeated_clip" not in h:
                self.assertEqual({c.cls for c in h["clips"]}, {"dog"})
                self.assertEqual(len({c.clip_id for c in h["clips"]}), 3)


class GroundTruth(unittest.TestCase):
    def test_record(self):
        d = sl.design_pair("a_gap", CFG_SCEN["a_gap"], 10.0, 0.1, 0.0, np.random.default_rng(0))
        eye, fwd = np.array([3.0, 4.0, 1.3]), sl.heading_forward(123.0)
        pos = {n: sl.to_scene(eye, fwd, t.flu) for n, t in d.tracks.items()}
        plc = sl.Placement(eye, fwd, 123.0, 1, pos, {n: np.ones(len(p), bool) for n, p in pos.items()}, {})
        clip = sl.Clip("ss_telephone", "telephone", "none", "listening_only")
        gt = sl.ground_truth("a_gap-00-hard", "a_gap-00", "a_gap", "hard", "0000_000000", d.variants["hard"], [clip],
                             plc, d, 10.0, 0.1, None, [5])
        s = gt["sources"][0]
        self.assertEqual(s["sounding_intervals_s"], [[0.0, 3.5], [6.5, 10.0]])
        self.assertEqual(len(s["steps"]), 100)
        self.assertTrue(sl.sounding_at(s, 3.4) and not sl.sounding_at(s, 3.5) and sl.sounding_at(s, 6.5))
        for st in s["steps"]:
            r = sl.relative(eye, fwd, pos["path"][st["k"]])
            self.assertAlmostEqual(st["azimuth_deg"], r["azimuth_deg"], places=3)
            self.assertAlmostEqual(st["distance_m"], r["distance_m"], places=3)
        self.assertEqual(s["steps"][0]["azimuth_deg"] > 0, d.params["start_side"] == "left")
        txt = json.dumps(gt)
        for bad in ("eye", "positions", "gs", "3.0, 4.0"):
            self.assertNotIn(bad, txt)                     # no scene coordinates in the committed record
        self.assertAlmostEqual(s["steps"][50]["azimuth_deg"], 0.0, places=6)   # the middle of the path is ahead


class SceneOrder(unittest.TestCase):
    def test_order_and_mirror_rule(self):
        recs = []
        for i in range(8):
            diag = {"identity": {"total": 10}, "mirror_x": {"total": 20 if i == 3 else 1}, "mirror_y": {"total": 0},
                    "mirror_xy": {"total": 0}}
            recs.append(json.dumps({"split": "InteriorGS_train_seen" if i < 6 else "InteriorGS_test_unseen",
                                    "scene": f"s{i}", "frame_diag": diag}))
        o = sl.scene_order(recs, "InteriorGS_train_seen", 7)
        self.assertEqual(sorted(o), ["s0", "s1", "s2", "s4", "s5"])
        self.assertEqual(o, sl.scene_order(recs, "InteriorGS_train_seen", 7))
        self.assertEqual(o, [["s0", "s1", "s2", "s4", "s5"][int(i)] for i in np.random.default_rng(7).permutation(5)])


# ----------------------------------------------------------------------------- 2026-12-01: options for the scored run
LISTEN_V1 = HERE.parent / "results" / "listen-v1" / "gen"


def _clip(cid, cls, lq=None):
    return sl.Clip(cid, cls, "test", "scored", None, longest_quiet_s=lq)


class QuietStretch(unittest.TestCase):
    """longest_quiet_stretch_s: 10 ms frames, quiet = more than 40 dB below the loudest frame, wrap-around."""

    def sig(self, quiet_spans, n_s=1.0, sr=1000):
        x = np.random.default_rng(1).standard_normal(int(n_s * sr)) * 0.5 + 1.0     # never near zero
        for a, b in quiet_spans:
            x[int(a * sr): int(b * sr)] = 0.0
        return x, sr

    def test_middle_run(self):
        x, sr = self.sig([(0.2, 0.5)])
        self.assertAlmostEqual(sl.longest_quiet_stretch_s(x, sr), 0.3, places=9)

    def test_wraps_around_the_loop(self):
        x, sr = self.sig([(0.0, 0.1), (0.85, 1.0), (0.4, 0.6)])
        self.assertAlmostEqual(sl.longest_quiet_stretch_s(x, sr), 0.25, places=9)   # 0.15 at the end + 0.1 at the start

    def test_partial_last_frame_counts_in_the_loop(self):
        sr = 1000
        x = np.random.default_rng(1).standard_normal(1005) * 0.5 + 1.0   # 100 frames and a 5-sample tail
        x[990:] = 0.0                                       # the last full frame and the tail quiet
        self.assertAlmostEqual(sl.longest_quiet_stretch_s(x, sr), 0.015, places=9)
        y = np.random.default_rng(1).standard_normal(1005) * 0.5 + 1.0
        y[1000:] = 0.0                                      # only the 5-sample tail is quiet
        self.assertAlmostEqual(sl.longest_quiet_stretch_s(y, sr), 0.005, places=9)

    def test_edges(self):
        x, sr = self.sig([])
        self.assertEqual(sl.longest_quiet_stretch_s(x, sr), 0.0)
        self.assertEqual(sl.longest_quiet_stretch_s(np.zeros(1000), 1000), math.inf)
        y = np.ones(1000)
        y[100:200] = 10 ** (-41 / 20)                       # 41 dB down: quiet
        y[300:400] = 10 ** (-39 / 20)                       # 39 dB down: not quiet
        self.assertAlmostEqual(sl.longest_quiet_stretch_s(y, 1000), 0.1, places=9)


class ScoredRunClipRules(unittest.TestCase):
    def test_rules_absent_or_null_draw_as_before(self):
        clips = [_clip(f"c{i}", c, 5.0) for i, c in enumerate(["a", "a", "a", "b", "b", "c"])]
        base = {"b_cross": "distinct_classes", "c_allow_repeated_clip": True}
        new = dict(base, c_hard_class=None, max_quiet_stretch_s=None)
        for sc, v, n in (("a_gap", "hard", 1), ("b_cross", "hard", 2), ("c_same_class", "hard", 3), ("c_same_class", "control", 3)):
            for i in range(50):
                r0 = sl.assign_clips(sc, v, n, clips, base, np.random.default_rng(i))
                r1 = sl.assign_clips(sc, v, n, clips, new, np.random.default_rng(i))
                self.assertEqual([c.clip_id for c in r0["clips"]], [c.clip_id for c in r1["clips"]])

    def test_c_hard_class_and_no_repeat(self):
        clips = [_clip(f"sp{i}", "speech") for i in range(4)] + [_clip(f"d{i}", "dog") for i in range(3)] + [_clip("v", "vac")]
        rules = {"b_cross": "distinct_classes", "c_allow_repeated_clip": False, "c_hard_class": "speech"}
        for i in range(100):
            r = sl.assign_clips("c_same_class", "hard", 3, clips, rules, np.random.default_rng(i))
            ids = [c.clip_id for c in r["clips"]]
            self.assertEqual({c.cls for c in r["clips"]}, {"speech"})
            self.assertEqual(len(set(ids)), 3)
        two = [c for c in clips if c.clip_id not in ("sp2", "sp3")]
        self.assertIn("error", sl.assign_clips("c_same_class", "hard", 3, two, rules, np.random.default_rng(0)))
        self.assertIn("error", sl.assign_clips("c_same_class", "hard", 3, clips, dict(rules, c_hard_class="cat"),
                                               np.random.default_rng(0)))
        # repeats allowed again (the listening batch's rule): the two speech clips repeat
        r = sl.assign_clips("c_same_class", "hard", 3, two, dict(rules, c_allow_repeated_clip=True), np.random.default_rng(0))
        self.assertTrue(r["repeated_clip"])


class Audibility(unittest.TestCase):
    """source_audibility: non-quiet = within 40 dB of the clip's own loudest frame, also on the gated signal."""

    def test_counts_against_the_clip_reference(self):
        sr = 1000
        clip = np.ones(2000)
        clip[1000:] = 10 ** (-45 / 20)                     # second half 45 dB below the loud half: quiet
        dry = sl.dry_signal(clip, [(0.0, 3.5), (6.5, 10.0)], 10 * sr, sr, 0, 0.0)
        r = sl.source_audibility(dry, clip, [(0.0, 3.5), (6.5, 10.0)], sr, {"start": [0, 1], "end": [9, 10]})
        # loud on [0,1), [2,3) in the first interval; [6.5,7), [8,9) in the second (the loop runs on in the gap)
        self.assertAlmostEqual(r["nonquiet_s_by_interval"][0], 2.0, places=6)
        self.assertAlmostEqual(r["nonquiet_s_by_interval"][1], 1.5, places=6)
        self.assertEqual(r["nonquiet_s_window"], {"start": 1.0, "end": 0.0})
        # the same clip at a lower level is judged against its own loudest frame, so the counts do not change
        r2 = sl.source_audibility(dry * 1e-3, clip * 1e-3, [(0.0, 3.5), (6.5, 10.0)], sr, {"start": [0, 1]})
        self.assertEqual(r2["nonquiet_s_by_interval"], r["nonquiet_s_by_interval"])

    def test_pulsed_clip_passes_the_quiet_rule_but_not_the_interval_rule(self):
        sr = 1000
        clip = np.full(1000, 1e-4)
        clip[:100] = 1.0                                    # 0.1 s loud, 0.9 s quiet: longest quiet stretch 0.9 s
        self.assertAlmostEqual(sl.longest_quiet_stretch_s(clip, sr), 0.9, places=9)
        dry = sl.dry_signal(clip, [(0.0, 4.0)], 10 * sr, sr, 0, 0.0)
        r = sl.source_audibility(dry, clip, [(0.0, 4.0)], sr, {})
        self.assertAlmostEqual(r["nonquiet_s_by_interval"][0], 0.4, places=6)   # under the 1.0 s rule


class ListenV1Replaces(unittest.TestCase):
    """The committed listen-v1 records come out again from the changed code with its own config (and with the current
    config.yaml, which does not set the new options): designs and clip choices per pair, and the scene walk."""

    @classmethod
    def setUpClass(cls):
        rc = json.loads((LISTEN_V1 / "run_config.json").read_text())
        cls.cfg = rc["config"]
        cls.clips = [sl.Clip(c["id"], c["class"], c["licence"], c["use"], None) for c in rc["clips"]]
        cls.pairs = [json.loads(l) for l in (LISTEN_V1 / "pairs.jsonl").read_text().splitlines() if l.strip()]
        import yaml
        cls.current = yaml.safe_load((HERE.parent / "config.yaml").read_text())

    def test_designs_and_clips(self):
        import generate_scenes as gs
        self.assertEqual(len(self.pairs), 6)
        for cfg in (self.cfg, self.current):
            for p in self.pairs:
                tm = cfg["timing"]
                d = sl.design_pair(p["scenario"], cfg["scenarios"][p["scenario"]], tm["length_s"], tm["step_s"],
                                   float(cfg["placement"]["source_height_above_ears_m"]),
                                   sl.pair_rng(cfg["seed"], p["scenario"], p["pair_index"], "design"))
                self.assertEqual(json.loads(json.dumps(d.params)), p["design"], p["pair_uid"])
                cc = gs.choose_clips(cfg, p["scenario"], p["pair_index"], d, self.clips)
                got = {v: [x.clip_id for x in c["clips"]] for v, c in cc.items()}
                self.assertEqual(got, p["clips"], p["pair_uid"])

    def test_scene_walk(self):
        import generate_scenes as gs
        order = (HERE.parent / "scene_order.txt").read_text().split()
        no_pose = {s["scene_id"] for p in self.pairs for s in p["scenes_skipped"]}
        got = []

        def try_place(scenario, pidx, scene_id):
            return {"placement": None if scene_id in no_pose else object(), "place_s": 0.0}

        def on_pair(scenario, pidx, uid, scene_id, pr, skipped):
            got.append((uid, scene_id, [s["scene_id"] for s in skipped]))
        for cfg in (self.cfg, self.current):
            got.clear()
            w = gs.walk_pairs(cfg, order, try_place, on_pair, say=lambda *a: None)
            self.assertEqual(w["mode"], "shared")
            self.assertEqual(got, [(p["pair_uid"], p["scene_id"], [s["scene_id"] for s in p["scenes_skipped"]])
                                   for p in self.pairs])


class SceneWalkPerScenario(unittest.TestCase):
    def run_walk(self, n, order, bad_scenes=(), bad_index=(), cap=None):
        import generate_scenes as gs
        got = []
        cfg = {"batch": {"pairs_per_scenario": n, "scene_walk": "per_scenario", **({"max_pair_indices": cap} if cap else {})}}
        prepare = lambda sc, i: {"ok": (sc, i) not in bad_index, "reason": "test"}
        w = gs.walk_pairs(cfg, order, lambda sc, i, s: {"placement": None if s in bad_scenes else 1, "place_s": 0.0},
                          lambda sc, i, uid, s, pr, sk, prep: got.append((uid, s)), say=lambda *a: None, prepare=prepare)
        return w, got

    def test_each_scenario_walks_from_the_start(self):
        w, got = self.run_walk(2, ["s0", "s1", "s2", "s3"], {"s1"})
        self.assertEqual(got, [("a_gap-00", "s0"), ("a_gap-01", "s2"), ("b_cross-00", "s0"), ("b_cross-01", "s2"),
                               ("c_same_class-00", "s0"), ("c_same_class-01", "s2")])
        self.assertFalse(any(v["order_exhausted"] for v in w["scenarios"].values()))

    def test_failed_draw_skips_the_index_not_a_scene(self):
        w, got = self.run_walk(2, ["s0", "s1", "s2"], bad_index={("a_gap", 0), ("b_cross", 1)})
        self.assertEqual(got[:4], [("a_gap-01", "s0"), ("a_gap-02", "s1"), ("b_cross-00", "s0"), ("b_cross-02", "s1")])
        self.assertEqual(w["scenarios"]["a_gap"]["index_skips"], [{"pair_index": 0, "reason": "test"}])

    def test_exhausted_scenario_stops_and_others_go_on(self):
        w, got = self.run_walk(3, ["s0", "s1", "s2"], {"s1"})
        self.assertEqual([u for u, _s in got], ["a_gap-00", "a_gap-01", "b_cross-00", "b_cross-01",
                                                "c_same_class-00", "c_same_class-01"])
        a = w["scenarios"]["a_gap"]
        self.assertEqual((a["pairs_good"], a["pairs_wanted"], a["order_exhausted"], a["scenes_tried"], a["unplaced_pair_index"]),
                         (2, 3, True, 3, 2))

    def test_index_cap(self):
        w, got = self.run_walk(1, ["s0"], bad_index={("a_gap", i) for i in range(10)}, cap=5)
        self.assertTrue(w["scenarios"]["a_gap"]["index_cap_hit"])
        self.assertEqual(len(w["scenarios"]["a_gap"]["index_skips"]), 5)
        self.assertEqual(got, [("b_cross-00", "s0"), ("c_same_class-00", "s0")])

    def test_retry_keeps_index_and_takes_the_next_scene(self):
        import generate_scenes as gs
        got = []
        w = gs.ScenarioWalk("b_cross", ["s0", "s1", "s2", "s3"], 2, 40)
        tp = lambda sc, i, s: {"placement": 1, "place_s": 0.0}
        on = lambda sc, i, uid, s, pr, sk, prep: got.append((uid, s, prep["tag"]))
        prep = lambda sc, i: {"ok": True, "tag": f"clips{i}"}
        w.fill(prep, tp, on, say=lambda *a: None)
        w.retry(0, {"ok": True, "tag": "clips0"}, "failed")
        w.fill(prep, tp, on, say=lambda *a: None)
        self.assertEqual(got, [("b_cross-00", "s0", "clips0"), ("b_cross-01", "s1", "clips1"), ("b_cross-00", "s2", "clips0")])
        self.assertEqual((w.good, w.retries), (2, [{"pair_index": 0, "reason": "failed"}]))
        with self.assertRaises(RuntimeError):
            gs.walk_pairs({"batch": {"pairs_per_scenario": 2}}, ["s0", "s1"], tp, lambda *a: None, say=lambda *a: None)
        with self.assertRaises(ValueError):
            gs.walk_pairs({"batch": {"pairs_per_scenario": 1, "scene_walk": "sideways"}}, ["s0"], tp, lambda *a: None)


if __name__ == "__main__":
    unittest.main()
