"""Smoke test of the bring-up scripts on the Mac, with stand-ins that are named here and never used for results.

- render_known_answer.render_scene runs with Step 2's FakeContext (a stand-in for the Linux-only RLR library that returns
  synthetic KEMAR-like two-ear responses for the listener pose it was given; Step 2's test_render_smoke) on a made-up
  one-room scene written by this test (not InteriorGS data).
- run_model's stages run with FakeModel, a stand-in for the 8B model that answers "left" when the left ear is louder, "right"
  when the right ear is, "ahead" when they are equal. It checks the plumbing (prompts, rotations, conditions, parsing,
  tallies, verdicts, files), not the model.
Says nothing about the real library or the real model; the preflight, the demo and the pins on the rented machine do that.

Run from this folder:  /opt/homebrew/bin/python3.11 -m unittest -v test_pipeline_smoke
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
STEP2 = EXP.parent / "2026-11-26-step2-audio-check" / "src"
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(STEP2))
sys.path.insert(2, str(EXP.parents[1] / "src"))

import midasheng_lib as ml  # noqa: E402
import render_known_answer as rk  # noqa: E402
import run_model as rm  # noqa: E402
import summarize_bringup as sb  # noqa: E402
import check_pins  # noqa: E402
import rlr_binding  # noqa: E402
import render_audio as ra  # noqa: E402
from test_render_smoke import FakeContext, write_scene  # noqa: E402  (Step 2's stand-in and made-up room)

from scipy.io import wavfile  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402


def small_cfg(**over):
    cfg = yaml.safe_load((EXP / "config.yaml").read_text())
    cfg["proposals_confirmed_by_lead"] = "2099-01-01"            # test only
    cfg["part2"].update({"scenes_n": 1, "positions_per_scene": 1, "clip_duration_s": 2.0})
    cfg["part3"].update({"lengths_s": [2, 6], "warmup": 1, "repeats": 2, "dtypes": ["float32"]})
    cfg["part1a"].update({"expected_items": 3, "expected_closed_choice": 2})
    cfg.update(over)
    return cfg


class FakeModel:
    """Stand-in for run_model.ReleaseModel: reads (C, T) arrays or wav paths, answers by the louder ear."""

    def __init__(self, always=None):
        self.always, self.calls, self.peak = always, [], 0

    def load_audio(self, path):
        sr, x = wavfile.read(str(path))
        x = x.astype(np.float32)
        x = x[None, :] if x.ndim == 1 else x.T
        if sr != 16000:
            x = resample_poly(x, 160, 441, axis=-1).astype(np.float32) if sr == 44100 else x
        return np.repeat(x, 2, axis=0) if x.shape[0] == 1 else x

    def generate(self, audio, text, max_new_tokens):
        arr = self.load_audio(audio) if isinstance(audio, str) else np.asarray(audio)
        self.calls.append((arr.shape, text))
        opts = ml.prompt_options(text)
        if not opts:
            return "a caption"
        el, er = float(np.sum(arr[0] ** 2)), float(np.sum(arr[1] ** 2))
        word = self.always or ("ahead" if abs(el - er) < 1e-9 * max(el, er, 1e-12) else ("left" if el > er else "right"))
        for letter, t in opts.items():
            if ml.direction_of_option(t) == word:
                return f"{letter}: {t}"
        return "A: " + next(iter(opts.values()))

    def count_tokens(self, text):
        return max(1, len(text.split()))

    def release_parse(self, response, options):
        return ml.parse_multi_choice_response(response, options)       # the test cannot import the release's function

    def sync(self): pass
    def reset_peak(self): self.peak = 0
    def peak_bytes(self): return 40 * 2**30
    def allocated_bytes(self): return 34 * 2**30
    def gpu_name(self): return "FAKE GPU"
    def close(self): pass


def write_manifest(repo: Path):
    d = repo / "example" / "demo"
    (d / "source_localization").mkdir(parents=True)
    sr = 16000
    t = np.arange(sr) / sr
    items = []
    for i, (name, left_louder) in enumerate((("a.wav", True), ("b.wav", False))):
        x = np.stack([np.sin(2 * np.pi * 440 * t) * (1.0 if left_louder else 0.3), np.sin(2 * np.pi * 440 * t) * (0.3 if left_louder else 1.0)], axis=1)
        wavfile.write(str(d / "source_localization" / name), sr, x.astype(np.float32))
        p = "Where?\n<A>: left side\n<B>: right side\n<C>: directly ahead\n"
        items.append({"filename": f"source_localization/{name}", "prompt": p, "ground-truth": "A: left side" if left_louder else "B: right side",
                      "prediction": "A: left side" if left_louder else "B: right side", "category": "source_localization", "source": "STAR-Bench/x"})
    wavfile.write(str(d / "source_localization" / "c.wav"), sr, np.zeros(sr, dtype=np.float32))
    items.append({"filename": "source_localization/c.wav", "prompt": "Write a caption", "ground-truth": "g", "prediction": "p",
                  "category": "spatial_audio_caption", "source": "synthetic scene"})
    with open(d / "demo_manifest.jsonl", "w") as fh:
        for it in items:
            fh.write(json.dumps(it) + "\n")


class Smoke(unittest.TestCase):
    def render(self, td: Path):
        cfg = small_cfg()
        orig_ctx, orig_lib = rlr_binding.RLRContext, ra._lib
        rlr_binding.RLRContext = FakeContext
        ra._lib = lambda root: None
        try:
            scenes = td / "scenes"
            write_scene(scenes)
            rlr_root = td / "rlr"
            (rlr_root / "RLRAudioPropagationPkg/data").mkdir(parents=True)
            (rlr_root / "RLRAudioPropagationPkg/data/mp3d_material_config.json").write_text(json.dumps(
                {"materials": [{"name": "Default", "labels": ["default"]}, {"name": "Wall", "labels": ["wall"]},
                               {"name": "Floor", "labels": ["floor", "ceiling"]}]}))
            out = td / "run" / "known_answer"
            out.mkdir(parents=True)
            args = SimpleNamespace(scenes_root=scenes, rlr_root=rlr_root, hrtf=td / "x.sofa")
            sr = int(cfg["rlr"]["sample_rate_hz"])
            source = np.random.default_rng(0).standard_normal(sr) * 0.1
            res = rk.render_scene("SCN_000001", 0, cfg, args, source, out)
        finally:
            rlr_binding.RLRContext, ra._lib = orig_ctx, orig_lib
        return cfg, out, res

    def test_render_scene(self):
        with tempfile.TemporaryDirectory() as td:
            cfg, out, res = self.render(Path(td))
            info, rows, geom = res["info"], res["rows"], res["geometry"]
            self.assertNotIn("error", info)
            for k in ("n_rooms", "n_boxes", "n_candidates", "mesh_faces"):
                self.assertIn(k, info)                                   # kept for local/scene_info.json
            kept = rk.committed_scene_info([info])
            self.assertEqual(set(kept[0]), {"scene", "n_positions_picked", "wall_s"})
            self.assertEqual(sorted(rk.committed_scene_info([{"scene": "s", "n_boxes": 5, "error": "e"}])[0]), ["error", "scene"])
            self.assertEqual(len(rows), 6)                                         # 1 position x (+-30, 60, 90)
            self.assertEqual(sorted(r["azimuth_deg"] for r in rows), [-90, -60, -30, 30, 60, 90])
            for r in rows:
                self.assertEqual(r["true_side"], "left" if r["azimuth_deg"] > 0 else "right")
                self.assertTrue(r["los"] and r["itd_sign_matches"], r)               # the fake head is never wrong
                self.assertAlmostEqual(r["duration_s"], 2.0)
            sr = 44100
            r0 = rows[0]
            s_a, two = wavfile.read(str(out / "clips" / f"{r0['clip_id']}_two_ear.wav"))
            s_b, one = wavfile.read(str(out / "clips" / f"{r0['clip_id']}_one_channel.wav"))
            self.assertEqual((s_a, s_b, two.shape), (sr, sr, (2 * sr, 2)))
            np.testing.assert_allclose(one, two.mean(axis=1), atol=1e-6)
            # the nearer ear is the louder one
            for r in rows:
                _, tw = wavfile.read(str(out / "clips" / f"{r['clip_id']}_two_ear.wav"))
                louder_left = np.sum(tw[:, 0] ** 2) > np.sum(tw[:, 1] ** 2)
                self.assertEqual(louder_left, r["true_side"] == "left", r["clip_id"])
            # coordinates stay out of the committed table, are in the local geometry
            self.assertEqual(set(rows[0]), set(rk.CLIPS_CSV_FIELDS))
            self.assertTrue(all(g["clip_id"] and len(g["eye"]) == 3 for g in geom))
            # the geometry respects the rules: 2.0 m, source height 1.3, no source within 2 degrees of a world axis
            for g in geom:
                d = np.hypot(g["source"][0] - g["eye"][0], g["source"][1] - g["eye"][1])
                self.assertAlmostEqual(d, 2.0, places=6)
                self.assertAlmostEqual(g["source"][2], 1.3)
                ang = math.degrees(math.atan2(g["source"][1] - g["eye"][1], g["source"][0] - g["eye"][0]))
                self.assertGreaterEqual(ml.axis_offset_deg(ang), 2.0 - 1e-6)

    def test_a_scene_that_cannot_give_positions_is_reported_not_replaced(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = small_cfg()
            cfg["part2"]["distance_m"] = 6.0                     # no source fits in an 8 m room at 0.5 m clearance
            orig_ctx, orig_lib = rlr_binding.RLRContext, ra._lib
            rlr_binding.RLRContext = FakeContext
            ra._lib = lambda root: None
            try:
                td = Path(td)
                write_scene(td / "scenes")
                rlr_root = td / "rlr"
                (rlr_root / "RLRAudioPropagationPkg/data").mkdir(parents=True)
                (rlr_root / "RLRAudioPropagationPkg/data/mp3d_material_config.json").write_text(json.dumps(
                    {"materials": [{"name": "Default", "labels": ["default"]}]}))
                res = rk.render_scene("SCN_000001", 0, cfg, SimpleNamespace(scenes_root=td / "scenes", rlr_root=rlr_root, hrtf=td / "x.sofa"),
                                      np.ones(44100) * 0.1, td)
            finally:
                rlr_binding.RLRContext, ra._lib = orig_ctx, orig_lib
            self.assertIn("error", res["info"])
            self.assertEqual(res["rows"], [])

    def test_a_scene_with_no_candidate_position_is_a_skip_not_a_crash(self):
        """1b02852: no grid point clears the walls (PLAN amendment 2026-11-29, scene walk): an error entry, no raise."""
        with tempfile.TemporaryDirectory() as td:
            cfg = small_cfg()
            cfg["part2"]["wall_clearance_m"] = 50.0               # no grid point of the made-up room is this far from a wall
            orig_ctx, orig_lib = rlr_binding.RLRContext, ra._lib
            rlr_binding.RLRContext = FakeContext
            ra._lib = lambda root: None
            try:
                td = Path(td)
                write_scene(td / "scenes")
                rlr_root = td / "rlr"
                (rlr_root / "RLRAudioPropagationPkg/data").mkdir(parents=True)
                (rlr_root / "RLRAudioPropagationPkg/data/mp3d_material_config.json").write_text(json.dumps(
                    {"materials": [{"name": "Default", "labels": ["default"]}]}))
                res = rk.render_scene("SCN_000001", 0, cfg, SimpleNamespace(scenes_root=td / "scenes", rlr_root=rlr_root, hrtf=td / "x.sofa"),
                                      np.ones(44100) * 0.1, td)
            finally:
                rlr_binding.RLRContext, ra._lib = orig_ctx, orig_lib
            self.assertEqual(res["info"]["error"], "no candidate listener position")
            self.assertEqual(res["rows"], [])

    def test_model_stages_summary_and_pins(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            cfg, kdir, res = self.render(td)
            run = td / "run"
            clips_dir = run / "known_answer"
            with open(clips_dir / "clips.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=rk.CLIPS_CSV_FIELDS)
                w.writeheader()
                for r in res["rows"]:
                    w.writerow(r)
            # Part 1A
            repo = td / "release"
            write_manifest(repo)
            model = FakeModel()
            demo = rm.stage_demo(model, cfg, repo, run)
            self.assertEqual(demo["verdict"], "PASS")
            self.assertEqual((demo["n_closed_choice"], demo["n_match_authors"], demo["n_open_ended"]), (2, 2, 1))
            with self.assertRaises(FileExistsError):
                rm.stage_demo(model, cfg, repo, run)                      # never overwritten
            bad = rm.stage_demo(FakeModel(always="right"), cfg, repo, td / "run2")
            self.assertEqual(bad["verdict"], "FAIL")                      # a model that answers "right" for both items
            # Part 2: write the clips where the stage expects them (clips_dir/clips/*.wav is already there)
            ka_out = run                                            # the stage adds its files to run/known_answer/ beside the clips
            ka = rm.stage_known_answer(model, cfg, clips_dir, ka_out)
            self.assertEqual(ka["verdict"]["verdict"], "PASS", ka["tally"])
            self.assertEqual(ka["n_runs"], 6 * 3 * 3)
            t = ka["tally"]
            self.assertEqual((t["two_ear"]["share_correct"], t["swapped"]["share_correct"], t["one_channel"]["share_correct"]), (1.0, 1.0, 0.0))
            self.assertEqual(ka["parser_check"]["n_different"], 0)
            self.assertEqual(ka["parser_check"]["n_leading_letter_differs_from_release_parse"], 0)
            dem = [json.loads(l) for l in (run / "demo" / "demo_results.jsonl").read_text().splitlines()]
            self.assertTrue(all(r["gen_s_includes_file_load"] and "level_dbfs_ch0" in r for r in dem))
            self.assertEqual(demo["channel_level_check"]["left_truth_ch0_louder_ch1_louder"], [1, 0])   # the test item a.wav: left truth, louder channel 0
            with open(ka_out / "known_answer" / "ka_runs.csv", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 54)
            self.assertEqual({r["rotate_id"] for r in rows}, {"0", "1", "2"})
            with self.assertRaises(FileExistsError):
                rm.stage_known_answer(model, cfg, clips_dir, ka_out)       # never overwritten
            cheat = rm.stage_known_answer(FakeModel(always="left"), cfg, clips_dir, td / "kaout2")
            self.assertEqual(cheat["verdict"]["verdict"], "FAIL")          # always "left": two-ear and swapped 0.5
            self.assertAlmostEqual(cheat["tally"]["one_channel"]["share_correct"], 0.5)
            # Part 3
            base = model.load_audio(next((clips_dir / "clips").glob("*_two_ear.wav")))
            cost = rm.cost_for_model(model, cfg, base)
            self.assertEqual(set(cost["lengths"]), {"2", "6"})
            self.assertEqual(cost["lengths"]["6"]["n_audio_tokens"], ml.n_audio_tokens(6 * 16000))
            self.assertEqual(cost["gpu"], "FAKE GPU")
            (run / "cost").mkdir()
            (run / "cost" / "cost.json").write_text(json.dumps({"base_clip": "x", "dtypes": {"float32": cost}}))
            # summary
            (run / "demo").mkdir(exist_ok=True)
            (run / "demo" / "demo_summary.json").write_text(json.dumps(demo))
            cfgfile = td / "config.yaml"
            c2 = small_cfg()
            c2["part1b"]["enabled"] = False
            cfgfile.write_text(yaml.safe_dump(c2))
            self.assertEqual(sb.main(["--config", str(cfgfile), "--run-dir", str(run)]), 0)
            s = json.loads((run / "summary.json").read_text())
            self.assertEqual(s["part1"]["verdict"], "REPRODUCED")
            self.assertEqual(s["part2"]["verdict"]["verdict"], "PASS")
            # 1B enabled but not run: incomplete; with the release's performance file: judged
            c2["part1b"]["enabled"] = True
            cfgfile.write_text(yaml.safe_dump(c2))
            sb.main(["--config", str(cfgfile), "--run-dir", str(run)])
            self.assertEqual(json.loads((run / "summary.json").read_text())["part1"]["verdict"], "INCOMPLETE")
            perf = run / "starbench" / "standard" / "sr"
            perf.mkdir(parents=True)
            (perf / "performance.json").write_text(json.dumps({"Total": {"AA": "69.00%", "ACR": "63.00%", "total_runs": 1506, "unique_samples": 502}}))
            sb.main(["--config", str(cfgfile), "--run-dir", str(run)])
            self.assertEqual(json.loads((run / "summary.json").read_text())["part1"]["verdict"], "REPRODUCED")

    def test_known_answer_shared_gain(self):
        """The scored run's check (its PLAN amendment 2026-12-02): one gain on every clip's arrays, recorded; none by default."""
        class Peaks(FakeModel):
            def generate(self, audio, text, max_new_tokens):
                self.peak = max(self.peak, float(np.abs(np.asarray(audio)).max()))
                return super().generate(audio, text, max_new_tokens)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            cfg, kdir, res = self.render(td)
            clips_dir = td / "run" / "known_answer"
            with open(clips_dir / "clips.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=rk.CLIPS_CSV_FIELDS)
                w.writeheader()
                for r in res["rows"]:
                    w.writerow(r)
            plain, loud = Peaks(), Peaks()
            a = rm.stage_known_answer(plain, cfg, clips_dir, td / "plain")
            b = rm.stage_known_answer(loud, cfg, clips_dir, td / "loud", gain_db=6.0)
            self.assertEqual((a["shared_gain_db"], a["shared_gain_linear"]), (None, 1.0))
            self.assertEqual(b["shared_gain_db"], 6.0)
            self.assertAlmostEqual(b["shared_gain_linear"], 10 ** 0.3)
            self.assertAlmostEqual(loud.peak, plain.peak * 10 ** 0.3, places=5)    # every condition's array scaled
            self.assertEqual(b["tally"], a["tally"])                               # the louder ear stays the louder ear
            recs = [json.loads(l) for l in (td / "loud" / "known_answer" / "ka_runs.jsonl").read_text().splitlines()]
            self.assertEqual({r["shared_gain_db"] for r in recs}, {6.0})
        for stages, g in (("demo,ka", "1.0"), ("cost", "1.0"), ("ka", "nan")):
            self.assertEqual(rm.main(["--model-dir", "m", "--repo-dir", "r", "--clips-dir", "c", "--out", "o",
                                      "--stages", stages, "--ka-gain-db", g]), 2)

    def test_check_pins(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            import hashlib
            (td / "m").mkdir()
            (td / "m" / "a.bin").write_bytes(b"abc")
            (td / "m" / "b.py").write_bytes(b"x = 1\n")
            cfg = {"pins": {"model": {"safetensors_sha256": {"a.bin": hashlib.sha256(b"abc").hexdigest()},
                                      "code_and_config_sha256": {"b.py": hashlib.sha256(b"x = 1\n").hexdigest()}},
                            "star_bench": {"meta_file": "meta_info/m.json", "meta_sha256": "0" * 64, "audio_tarball": "t.tgz", "audio_tarball_sha256": "0" * 64}}}
            cf = td / "c.yaml"
            cf.write_text(yaml.safe_dump(cfg))
            self.assertEqual(check_pins.main(["--config", str(cf), "--model-dir", str(td / "m")]), 0)
            (td / "m" / "b.py").write_bytes(b"x = 2\n")
            self.assertEqual(check_pins.main(["--config", str(cf), "--model-dir", str(td / "m")]), 1)
            (td / "m" / "a.bin").unlink()
            self.assertEqual(check_pins.main(["--config", str(cf), "--model-dir", str(td / "m")]), 1)

    def test_boxes_clearance(self):
        def box(x0, y0, z0, x1, y1, z1):
            return np.array([[x, y, z] for z in (z0, z1) for (x, y) in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))], dtype=float)
        sys.path.insert(0, str(EXP.parents[1] / "src"))
        import c3lib
        b = rk.Boxes([box(4.0, 4.0, 0.0, 4.4, 4.4, 0.8)])
        self.assertFalse(b.clear([4.2, 4.2, 0.4], 0.3))              # inside
        self.assertFalse(b.clear([4.6, 4.2, 0.4], 0.3))              # 0.2 m from the box: inside the margin
        self.assertTrue(b.clear([4.8, 4.2, 0.4], 0.3))               # 0.4 m away
        self.assertTrue(b.clear([4.2, 4.2, 1.3], 0.3))               # above a 0.8 m box (0.5 m over)
        self.assertFalse(b.clear([4.2, 4.2, 1.0], 0.3))              # 0.2 m over: inside the margin
        self.assertTrue(rk.Boxes([]).clear([0, 0, 0], 0.3))
        # the prefilter never rejects a point the exact test would: compare on random points and a rotated box
        th = math.radians(33)
        R = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]])
        c = box(-0.5, -0.2, 0.0, 0.5, 0.2, 1.0) @ R.T + np.array([2.0, 2.0, 0.0])
        bb = rk.Boxes([c])
        rng = np.random.default_rng(3)
        for p in rng.uniform([0, 0, 0], [4, 4, 1.6], size=(400, 3)):
            exact = not bool(c3lib.points_in_box(p[None, :], c, margin=0.3)[0])
            self.assertEqual(bb.clear(p, 0.3), exact)

    def test_fetch_helpers(self):
        import fetch
        cfg = yaml.safe_load((EXP / "config.yaml").read_text())
        scenes = fetch.run_scenes(cfg, EXP)
        self.assertEqual(scenes[:4], ["0754_840890", "0180_840102", "0168_840093", "0358_840577"])   # the frozen order's start
        self.assertEqual(len(scenes), cfg["part2"]["scene_walk_max"])                                  # every scene the walk may try
        self.assertEqual(fetch.scene_patterns(["a", "b"]), ["a/structure.json", "a/labels.json", "b/structure.json", "b/labels.json"])
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            (td / "x").mkdir()
            (td / "x" / "a.wav").write_bytes(b"1")
            meta = td / "m.json"
            meta.write_text(json.dumps([{"audio_paths": ["x/a.wav"]}, {"audio_paths": ["x/b.wav"]}]))
            self.assertEqual(fetch.missing_audio(td, meta), ["x/b.wav"])

    def test_the_run_refuses_while_proposals_are_pending(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            cfg = yaml.safe_load((EXP / "config.yaml").read_text())
            # the lead confirmed the PROPOSED values on 2026-11-29 (PLAN amendment); the gate is tested on a pending copy
            self.assertRegex(str(cfg["proposals_confirmed_by_lead"]), r"^\d{4}-\d{2}-\d{2}$")
            cfg["proposals_confirmed_by_lead"] = "pending"
            pend = td / "config-pending.yaml"
            pend.write_text(yaml.safe_dump(cfg))
            self.assertEqual(rk.main(["--config", str(pend), "--scenes-root", str(td), "--rlr-root", str(td), "--hrtf", str(td / "h"),
                                      "--sound", str(td / "s"), "--out", str(td / "o")]), 2)
            self.assertEqual(rm.main(["--config", str(pend), "--model-dir", str(td), "--repo-dir", str(td), "--clips-dir", str(td),
                                      "--out", str(td / "o")]), 2)
            self.assertFalse((td / "o").exists())


if __name__ == "__main__":
    unittest.main()
