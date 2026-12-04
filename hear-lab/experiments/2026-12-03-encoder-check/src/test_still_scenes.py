"""Tests of still_scenes.py on the Mac (no RLR, no InteriorGS files: the rooms here are made-up boxes written by the
tests, the clips made-up arrays, the response function a fake one). Run from this folder:
  /opt/homebrew/bin/python3.11 -m unittest -v test_still_scenes
"""
from __future__ import annotations

import copy
import csv
import itertools
import json
import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

import _paths  # noqa: F401
import common
import still_scenes as ss
import scenelib as sl

CFG = common.load_config()
GCFG = ss.generator_config(CFG)
CLASSES = list(CFG["generator"]["classes"])
UID_RE = re.compile(r"^R[123]-(10|30)-(train|test_a|test_b|test_30)-\d{4}$")


def fake_clip_split():
    """A clip split shaped as the real one (speech 21/14, others 3/2), made-up ids."""
    train, test = {}, {}
    for c in CLASSES:
        n_tr, n_te = (21, 14) if c == "speech" else (3, 2)
        train[c] = [f"{c}_tr{i}" for i in range(n_tr)]
        test[c] = [f"{c}_te{i}" for i in range(n_te)]
    return {"train": train, "test": test}


def clip_samples_of(split):
    return {i: 44100 * 3 + 17 * k for k, i in enumerate(sorted(x for side in split.values() for v in side.values() for x in v))}


def circ(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def room(size=10.0, boxes=()):
    c = [(0, 0), (size, 0), (size, size), (0, size)]
    walls = [{"location": [list(c[i]), list(c[(i + 1) % 4])], "thickness": 0.1, "height": 2.8} for i in range(4)]
    structure = {"walls": walls, "holes": [], "rooms": [{"profile": [list(p) for p in c], "room_type": "x"}]}
    labels = [{"ins_id": str(i), "label": "thing", "bounding_box": b} for i, b in enumerate(boxes)]
    return structure, labels


def box(x0, y0, x1, y1, z0, z1):
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return [{"x": x, "y": y, "z": z0} for x, y in pts] + [{"x": x, "y": y, "z": z1} for x, y in pts]


def write_room(d: Path, structure, labels):
    d.mkdir(parents=True, exist_ok=True)
    (d / "structure.json").write_text(json.dumps(structure))
    (d / "labels.json").write_text(json.dumps(labels))


def material_json(d: Path) -> Path:
    p = d / "mat.json"
    p.write_text(json.dumps({"materials": [{"name": "Default", "labels": ["default"]}, {"name": "Wall", "labels": ["wall"]},
                                           {"name": "Floor", "labels": ["floor", "ceiling"]}]}))
    return p


class Uids(unittest.TestCase):
    def test_uid_format(self):
        self.assertEqual(common.scene_uid("R2", 10.0, "train", 7), "R2-10-train-0007")
        self.assertEqual(common.scene_uid("R1", 30, "test_30", 123), "R1-30-test_30-0123")
        self.assertTrue(UID_RE.match(common.scene_uid("R3", 10, "test_b", 0)))
        self.assertEqual(common.parse_uid("R3-30-test_30-0042"), {"level": "R3", "length_s": 30.0, "set": "test_30", "index": 42})
        with self.assertRaises(ValueError):
            common.scene_uid("R4", 10, "train", 0)


class Designs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.split = fake_clip_split()
        cls.samples = clip_samples_of(cls.split)
        cls.d = {lv: [ss.draw_design(CFG, lv, 10.0, "train", i, cls.split["train"], cls.samples) for i in range(3000)]
                 for lv in common.LEVELS}

    def test_r1_azimuth_distance_class(self):
        az = np.array([d["sources"][0]["azimuth_deg_design"] for d in self.d["R1"]])
        self.assertTrue(np.all((az > -180) & (az <= 180)))
        self.assertLess(az.min(), -170); self.assertGreater(az.max(), 170)
        hist = np.histogram(az, bins=8, range=(-180, 180))[0]
        self.assertTrue(np.all(np.abs(hist - 375) < 375 * 0.25), hist)          # uniform on the circle
        self.assertTrue(all(len(d["sources"]) == 1 for d in self.d["R1"]))
        cnt = Counter(d["sources"][0]["class"] for d in self.d["R1"])
        self.assertEqual(set(cnt), set(CLASSES))
        self.assertTrue(all(abs(v - 600) < 600 * 0.2 for v in cnt.values()), cnt)

    def test_r2_sides(self):
        for d in self.d["R2"]:
            a0, a1 = (s["azimuth_deg_design"] for s in d["sources"])
            self.assertTrue(30.0 <= a0 <= 150.0, a0)
            self.assertTrue(-150.0 <= a1 <= -30.0, a1)

    def test_r3_separation(self):
        seps, signs = [], Counter()
        for d in self.d["R3"]:
            a0, a1 = (s["azimuth_deg_design"] for s in d["sources"])
            self.assertTrue(-180 < a0 <= 180 and -180 < a1 <= 180)
            sep = circ(a0, a1)
            self.assertTrue(30.0 - 1e-9 <= sep <= 60.0 + 1e-9, sep)
            seps.append(sep)
            signs[np.sign((a1 - a0 + 180.0) % 360.0 - 180.0)] += 1
        self.assertTrue(abs(signs[1.0] - signs[-1.0]) < 300, signs)            # random sign
        a0 = np.array([d["sources"][0]["azimuth_deg_design"] for d in self.d["R3"]])
        self.assertTrue(np.all(np.abs(np.histogram(a0, bins=8, range=(-180, 180))[0] - 375) < 375 * 0.25))

    def test_distances(self):
        for lv in common.LEVELS:
            dist = np.array([s["distance_m_design"] for d in self.d[lv] for s in d["sources"]])
            self.assertTrue(np.all((dist >= 1.5) & (dist <= 3.0)))
            self.assertLess(dist.min(), 1.52); self.assertGreater(dist.max(), 2.98)

    def test_class_pairs_uniform_and_distinct(self):
        for lv in ("R2", "R3"):
            pairs = Counter()
            first = Counter()
            for d in self.d[lv]:
                c0, c1 = (s["class"] for s in d["sources"])
                self.assertNotEqual(c0, c1)
                pairs[frozenset((c0, c1))] += 1
                first[c0] += 1
            self.assertEqual(len(pairs), 10)
            self.assertEqual(set(pairs), {frozenset(p) for p in itertools.combinations(CLASSES, 2)})
            for p, v in pairs.items():                                       # 3000 / 10 = 300 each
                self.assertLess(abs(v - 300), 75, (lv, p, v))
            for c, v in first.items():                                       # coin: each class first about 2/5 / 2
                self.assertLess(abs(v - 600), 120, (lv, c, v))

    def test_clips_within_class_and_side_and_offsets(self):
        for lv in common.LEVELS:
            for d in self.d[lv][:500]:
                for s in d["sources"]:
                    self.assertIn(s["clip_id"], self.split["train"][s["class"]])
                    self.assertTrue(0 <= s["start_offset_samples"] < self.samples[s["clip_id"]])

    def test_determinism_and_independent_streams(self):
        for lv in common.LEVELS:
            a = ss.draw_design(CFG, lv, 30.0, "test_30", 5, self.split["test"], self.samples)
            b = ss.draw_design(CFG, lv, 30.0, "test_30", 5, self.split["test"], self.samples)
            self.assertEqual(a, b)
            c = ss.draw_design(CFG, lv, 30.0, "test_30", 6, self.split["test"], self.samples)
            self.assertNotEqual(a, c)
        # the azimuths do not depend on which clips the side has (separate streams)
        a = ss.draw_design(CFG, "R2", 10.0, "test_b", 3, self.split["train"], self.samples)
        b = ss.draw_design(CFG, "R2", 10.0, "test_b", 3, self.split["test"], self.samples)
        self.assertEqual([s["azimuth_deg_design"] for s in a["sources"]], [s["azimuth_deg_design"] for s in b["sources"]])

    def test_pair_design_static(self):
        d = self.d["R2"][0]
        pd = ss.pair_design(d, 0.1, 0.0)
        self.assertEqual(set(pd.tracks), {"s0", "s1"})
        for s in d["sources"]:
            tr = pd.tracks[s["source_id"]]
            self.assertFalse(tr.moving)
            self.assertEqual(tr.flu.shape, (1, 3))
            r = sl.relative(np.array([0.0, 0.0, 1.3]), sl.heading_forward(0.0), sl.to_scene([0.0, 0.0, 1.3], sl.heading_forward(0.0), tr.flu)[0])
            self.assertAlmostEqual(r["azimuth_deg"], s["azimuth_deg_design"], places=6)
            self.assertAlmostEqual(r["distance_m"], s["distance_m_design"], places=6)
        self.assertEqual(len(pd.variants["still"][0].track_per_step), 100)


class Split(unittest.TestCase):
    def test_rooms(self):
        order = [f"r{i:02d}" for i in range(30)]
        un = {"r03": "mesh: x", "r17": "mesh: y"}
        a = ss.split_rooms(order, un, 7, 1)
        self.assertEqual(ss.split_rooms(order, un, 7, 1), a)
        self.assertEqual(len(a["test"]), 7); self.assertEqual(len(a["train"]), 21)
        self.assertFalse(set(a["test"]) & set(a["train"]))
        self.assertEqual(a["unmeshable"], ["r03", "r17"])
        self.assertFalse(set(un) & (set(a["test"]) | set(a["train"])))
        self.assertEqual(a["train"], [r for r in order if r in a["train"]])   # frozen order kept

    def test_clips_counts_and_speakers(self):
        clips = [{"id": f"sp{i}", "class": "speech", "speaker": str(100 + i)} for i in range(35)]
        clips += [{"id": f"{c}{i}", "class": c} for c in CLASSES[1:] for i in range(5)]
        r = ss.split_clips(clips, CLASSES, 0.4, 3)
        self.assertEqual(len(r["test"]["speech"]), 14); self.assertEqual(len(r["train"]["speech"]), 21)
        for c in CLASSES[1:]:
            self.assertEqual((len(r["test"][c]), len(r["train"][c])), (2, 3))
        for c in CLASSES:
            self.assertFalse(set(r["test"][c]) & set(r["train"][c]))
        self.assertEqual(r["multi_clip_speakers"], {})
        # one speaker with three clips: kept on one side, reported
        clips2 = [dict(c, speaker="7") if c["id"] in ("sp0", "sp1", "sp2") else c for c in clips]
        r2 = ss.split_clips(clips2, CLASSES, 0.4, 3)
        side = [("test" if i in r2["test"]["speech"] else "train") for i in ("sp0", "sp1", "sp2")]
        self.assertEqual(len(set(side)), 1)
        self.assertIn("speech", r2["multi_clip_speakers"])

    def test_set_sides_follow_config(self):
        self.assertEqual(ss.set_sides(CFG, "R1", "train"), ("train", "train"))
        self.assertEqual(ss.set_sides(CFG, "R2", "test_a"), ("test", "test"))
        self.assertEqual(ss.set_sides(CFG, "R3", "test_b"), ("test", "train"))
        self.assertEqual(ss.set_sides(CFG, "R1", "test_30"), ("test", "test"))
        self.assertEqual(ss.set_sides(CFG, "R2", "test_30"), ("test", "train"))
        self.assertEqual(ss.set_sides(CFG, "R3", "test_30"), ("test", "train"))
        got = {(b[0], int(b[1]), b[2]): b[3] for b in ss.blocks(CFG)}
        self.assertEqual(got[("R2", 10, "train")], 1000); self.assertEqual(got[("R3", 30, "test_30")], 300)
        self.assertEqual(len(got), 12)

    def test_mesh_skip_cases(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            s, l = room(5.0)
            s["walls"][0]["location"].append([1.0, 1.0])
            write_room(d / "bad", s, l)
            r = ss.mesh_room(d / "bad", material_json(d))
            self.assertIn("skip_reason", r)
            self.assertIn("wall 0 has 3", r["skip_reason"])
            write_room(d / "ok", *room(5.0))
            self.assertIn("mesh", ss.mesh_room(d / "ok", material_json(d)))


class Placement(unittest.TestCase):
    """The whole place step on made-up rooms: two 10 m rooms per side and one 2.5 m room where nothing fits."""

    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        d = Path(cls.td.name)
        for name, size, boxes in (("trA", 10.0, [box(4, 4, 6, 6, 0, 2.0)]), ("trB", 9.0, []), ("tiny", 2.5, []),
                                  ("teA", 10.0, []), ("teB", 8.0, [box(1, 1, 2, 2, 0, 1.0)])):
            write_room(d / "scenes" / name, *room(size, boxes))
        cls.mat = material_json(d)
        cls.cfg = copy.deepcopy(CFG)
        cls.cfg["counts"] = {"10": {"train": 4, "test_a": 3, "test_b": 3}, "30": {"test_30": 2}}
        cls.cfg["placement"]["max_tries_per_room"] = 200
        cls.split = {"rooms": {"train": ["trA", "tiny", "trB"], "test": ["teA", "teB"], "unmeshable": []},
                     "clips": fake_clip_split()}
        cls.samples = clip_samples_of(cls.split["clips"])
        cls.res = cls.run_place()
        cls.res2 = cls.run_place()

    @classmethod
    def run_place(cls):
        cache = ss.RoomCache(Path(cls.td.name) / "scenes", cls.mat, 0.3)
        return ss.place_all(cls.cfg, GCFG, cls.split, cls.samples, cache.get, say=lambda *x: None)

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def test_counts_uids_and_sets(self):
        sc = self.res["scenes"]
        self.assertEqual(len(sc), 3 * (4 + 3 + 3 + 2))
        for s in sc:
            self.assertTrue(UID_RE.match(s["uid"]), s["uid"])
            rs, cs = ss.set_sides(self.cfg, s["level"], s["set"])
            self.assertEqual((s["room_split"], s["clip_split"]), (rs, cs))
            self.assertIn(s["room"], self.split["rooms"][rs])
            for src in s["sources"]:
                self.assertIn(src["clip_id"], self.split["clips"][cs][src["class"]])
        train_rooms = {s["room"] for s in sc if s["set"] == "train"}
        test_rooms = {s["room"] for s in sc if s["set"] != "train"}
        self.assertFalse(train_rooms & test_rooms)
        clips_of = lambda sets: {x["clip_id"] for s in sc if s["set"] in sets for x in s["sources"]}  # noqa: E731
        self.assertFalse(clips_of({"test_a"}) & clips_of({"train", "test_b"}))
        self.assertTrue(clips_of({"test_b"}) <= set(itertools.chain(*self.split["clips"]["train"].values())))
        self.assertNotIn("tiny", {s["room"] for s in sc})
        self.assertTrue(self.res["failures"])                       # the tiny room was tried, recorded, passed over
        self.assertTrue(all(f["room"] == "tiny" for f in self.res["failures"]))
        self.assertTrue(any(s["place"]["rooms_skipped"] == ["tiny"] for s in sc))

    def test_azimuth_is_relative_of_placed_position_and_design(self):
        for s, p in zip(self.res["scenes"], self.res["placements"]):
            lv, L, st, i = s["level"], s["length_s"], s["set"], s["index"]
            _rs, cs = ss.set_sides(self.cfg, lv, st)
            d = ss.draw_design(self.cfg, lv, L, st, i, self.split["clips"][cs], self.samples)
            for src, ds in zip(s["sources"], d["sources"]):
                rel = sl.relative(np.array(p["eye"]), np.array(p["fwd"]), np.array(p["positions"][src["source_id"]]))
                self.assertAlmostEqual(src["azimuth_deg"], round(rel["azimuth_deg"], 4), places=9)
                self.assertLess(circ(rel["azimuth_deg"], ds["azimuth_deg_design"]), 1e-6)
                self.assertAlmostEqual(rel["distance_m"], ds["distance_m_design"], places=6)
                self.assertAlmostEqual(rel["elevation_deg"], 0.0, places=6)
                self.assertEqual((src["class"], src["clip_id"], src["start_offset_samples"]),
                                 (ds["class"], ds["clip_id"], ds["start_offset_samples"]))

    def test_deterministic(self):
        strip = lambda rows: [dict(r, place={k: v for k, v in r["place"].items() if k != "place_s"}) for r in rows]  # noqa: E731
        self.assertEqual(strip(self.res["scenes"]), strip(self.res2["scenes"]))
        self.assertEqual(self.res["placements"], self.res2["placements"])

    def test_limit_gives_the_same_first_scenes(self):
        cache = ss.RoomCache(Path(self.td.name) / "scenes", self.mat, 0.3)
        r = ss.place_all(self.cfg, GCFG, self.split, self.samples, cache.get, limit=1, say=lambda *x: None)
        full = {p["uid"]: p for p in self.res["placements"]}
        self.assertEqual(len(r["placements"]), 12)
        for p in r["placements"]:
            self.assertEqual(p, full[p["uid"]])

    def test_placement_file_hash_check(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            text = ss.jsonl_text(self.res["scenes"])
            (d / "scenes.jsonl").write_text(text, encoding="utf-8")
            h = ss.sha256_bytes(text.encode("utf-8"))
            (d / "placements.jsonl").write_text(ss.jsonl_text([dict(p, scenes_sha256=h) for p in self.res["placements"]]))
            scenes, by = ss.check_placements(d / "scenes.jsonl", d / "placements.jsonl")
            self.assertEqual(len(scenes), len(by))
            (d / "scenes.jsonl").write_text(text.replace('"R1-10-train-0000"', '"R1-10-train-0000" ', 1), encoding="utf-8")
            with self.assertRaises(SystemExit):
                ss.check_placements(d / "scenes.jsonl", d / "placements.jsonl")
            (d / "scenes.jsonl").write_text(text, encoding="utf-8")
            (d / "placements.jsonl").write_text(ss.jsonl_text([dict(p, scenes_sha256=h) for p in self.res["placements"][1:]]))
            with self.assertRaises(SystemExit):
                ss.check_placements(d / "scenes.jsonl", d / "placements.jsonl")


class FakeResponder:
    """A made-up two-ear response per source position (not RLR): a decaying noise, different per ear."""

    def __init__(self, zero=False, blocked=False):
        self.zero, self.blocked = zero, blocked

    def __call__(self, room, eye, fwd, position):
        rng = np.random.default_rng(int(abs(float(np.sum(position))) * 1000) % 10000)
        ir = (rng.standard_normal((2, 400)) * np.exp(-np.arange(400) / 60.0)).astype(np.float32)
        if self.zero:
            ir[:] = 0
        return {"ir": ir, "los_engine": not self.blocked, "all_zero": bool(self.zero), "time_s": 0.0}


class Render(unittest.TestCase):
    def test_static_render_is_plain_convolution(self):
        rng = np.random.default_rng(0)
        ir = rng.standard_normal((2, 300))
        dry = rng.standard_normal(4410 * 10)
        y = ss.mix_static([dry], [ir], 10, 4410, 2205)
        for ch in range(2):
            np.testing.assert_allclose(y[ch], np.convolve(dry, ir[ch])[: len(dry)], atol=1e-9)
        # two sources: the sum of the two convolutions
        ir2, dry2 = rng.standard_normal((2, 250)), rng.standard_normal(4410 * 10)
        y2 = ss.mix_static([dry, dry2], [ir, ir2], 10, 4410, 2205)
        for ch in range(2):
            np.testing.assert_allclose(y2[ch], np.convolve(dry, ir[ch])[: len(dry)] + np.convolve(dry2, ir2[ch])[: len(dry)], atol=1e-9)

    def test_render_run_fake_response(self):
        from scipy.io import wavfile
        p = Placement
        p.setUpClass()
        try:
            scenes = [s for s in p.res["scenes"] if s["length_s"] == 10.0][:3]
            pls = {x["uid"]: x for x in p.res["placements"]}
            rng = np.random.default_rng(1)
            clips = {i: rng.standard_normal(n) * 0.1 for i, n in p.samples.items()}
            st = ss.render_settings(GCFG, CFG)
            fr = FakeResponder()
            with tempfile.TemporaryDirectory() as td:
                run = Path(td)
                r = ss.render_run(run, scenes, pls, clips, fr, st, say=lambda *x: None)
                self.assertEqual(r["rendered"], 3)
                s = scenes[0]
                sr, x = wavfile.read(str(run / "audio" / f"{s['uid']}.wav"))
                self.assertEqual((sr, x.dtype, x.shape), (44100, np.float32, (441000, 2)))
                want = np.zeros((2, 441000))
                for src in s["sources"]:
                    ir = fr(s["room"], None, None, np.array(pls[s["uid"]]["positions"][src["source_id"]])) ["ir"]
                    dry = sl.dry_signal(clips[src["clip_id"]], [(0.0, 10.0)], 441000, 44100, src["start_offset_samples"],
                                        float(GCFG["sound"]["edge_ramp_s"]))
                    for ch in range(2):
                        want[ch] += np.convolve(dry, ir[ch].astype(np.float64))[:441000]
                np.testing.assert_allclose(x.T, want.astype(np.float32), atol=1e-6)
                gt = json.loads((run / "ground_truth" / f"{s['uid']}.json").read_text())
                self.assertEqual([g["azimuth_deg"] for g in gt["sources"]], [g["azimuth_deg"] for g in s["sources"]])
                self.assertTrue(all(g["los_engine"] for g in gt["sources"]))
                # resumable: nothing rendered twice
                r2 = ss.render_run(run, scenes, pls, clips, fr, st, say=lambda *x: None)
                self.assertEqual((r2["skipped_already_rendered"], r2["attempted"]), (3, 0))
                # a subset by uid; the checks of render_pair
                for bad in (FakeResponder(zero=True), FakeResponder(blocked=True)):
                    d2 = run / ("z" if bad.zero else "b")
                    d2.mkdir()
                    r3 = ss.render_run(d2, scenes, pls, clips, bad, st, uids=[s["uid"]], say=lambda *x: None)
                    self.assertEqual((r3["attempted"], r3.get("failed")), (1, 1))
                    self.assertFalse((d2 / "audio" / f"{s['uid']}.wav").exists())
                    rec = ss.read_jsonl(d2 / "render.jsonl")[0]
                    self.assertIn("all-zero" if bad.zero else "line of sight", " ".join(rec["problems"]))
        finally:
            p.tearDownClass()


class Listening(unittest.TestCase):
    def test_select_and_copies(self):
        from scipy.io import wavfile
        scenes = []
        for lv in common.LEVELS:
            for L, sets in ((10.0, ("train", "test_a", "test_b")), (30.0, ("test_30",))):
                for st in sets:
                    for i in range(6):
                        n = 1 if lv == "R1" else 2
                        scenes.append({"uid": common.scene_uid(lv, L, st, i), "level": lv, "length_s": L, "set": st,
                                       "sources": [{"class": "dog", "azimuth_deg": 40.0 - 80.0 * k} for k in range(n)]})
        sel = ss.select_listening(CFG, scenes)
        self.assertEqual(sel, ss.select_listening(CFG, scenes))
        self.assertEqual(len(sel["uids"]), 24)
        by = {s["uid"]: s for s in scenes}
        for u in sel["uids"]:
            s = by[u]
            want = "test_30" if s["length_s"] == 30.0 else {"R1": "test_a", "R2": "test_b", "R3": "test_b"}[s["level"]]
            self.assertEqual(s["set"], want)
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            (run / "audio").mkdir()
            rng = np.random.default_rng(0)
            for k, u in enumerate(sel["uids"]):
                wavfile.write(str(run / "audio" / f"{u}.wav"), 44100, (rng.standard_normal((4410, 2)) * (0.5 + k * 0.1)).astype(np.float32))
            r = ss.listening_copies(CFG, run, run / "lc", sel["uids"], by)
            names = sorted(p.name for p in (run / "lc" / "copies").glob("L*.wav"))
            self.assertEqual(names, [f"L{i:02d}.wav" for i in range(1, 25)])
            peaks = []
            key = json.loads((run / "lc" / "key.json").read_text())
            self.assertFalse((run / "lc" / "copies" / "key.json").exists())          # key kept apart from the copies
            for e in key["files"]:
                sr, y = wavfile.read(str(run / "lc" / "copies" / e["file"]))
                self.assertEqual(y.dtype, np.int16)
                _sr, x = wavfile.read(str(run / "audio" / f"{e['uid']}.wav"))
                np.testing.assert_allclose(y / 32767.0, x * r["gain"], atol=1.0 / 32767)   # one shared gain
                peaks.append(np.abs(y).max())
            self.assertAlmostEqual(max(peaks) / 32767.0, 10 ** (-1 / 20), places=4)
            self.assertNotEqual([e["uid"] for e in key["files"]], sel["uids"])        # shuffled
            with open(run / "lc" / "copies" / "answer_sheet.csv") as fh:
                rows = list(csv.reader(fh))
            self.assertEqual(rows[0], ["file", "how_many_sources", "side_of_source_1", "side_of_source_2"])
            self.assertEqual(len(rows), 25)
            self.assertTrue(all(r[1:] == ["", "", ""] for r in rows[1:]))


if __name__ == "__main__":
    unittest.main()
