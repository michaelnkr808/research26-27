"""Tests of stop D's code on made-up inputs (no RLR, no encoder weights, no scene files). Run from src/:
PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3.11 -m unittest -v test_stopd"""
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

import stopd_lib as lib
import stopd_audio as sa
import stopd_analyze as an

HERE = Path(__file__).resolve().parent
S2_SRC = HERE.parents[1] / "2026-11-26-step2-audio-check" / "src"
X_SRC = HERE.parents[1] / "2026-12-03-encoder-check" / "src"
for p in (str(S2_SRC), str(X_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)
import step2lib as s2  # noqa: E402


class Windows(unittest.TestCase):
    def test_kept_frames_and_preroll(self):
        self.assertEqual(lib.kept_frames(7, 3), [0, 3, 6])
        self.assertEqual(lib.kept_frames(0, 3), [])
        self.assertEqual(lib.preroll_steps(10.08, 10.0), 101)
        self.assertEqual(lib.preroll_steps(1.0, 10.0), 10)
        self.assertEqual(lib.window_samples(10.08, 44100), 444528)
        with self.assertRaises(ValueError):
            lib.window_samples(0.00001, 44100)

    def test_window_end_rules(self):
        self.assertEqual(lib.window_end_sample(0, 101, 4410, "frame_step_end"), 102 * 4410)
        self.assertEqual(lib.window_end_sample(3, 101, 4410, "frame_start"), 104 * 4410)
        with self.assertRaises(ValueError):
            lib.window_end_sample(0, 1, 1, "other")
        clip = np.arange(20, dtype=float).reshape(2, 10)
        np.testing.assert_array_equal(lib.cut_window(clip, 6, 3), clip[:, 3:6])
        with self.assertRaises(ValueError):
            lib.cut_window(clip, 2, 3)

    def test_frame0_window_is_all_preroll_and_its_step(self):
        # the window of frame 0 ends after step 0 and covers exactly the pre-roll and step 0 when window = preroll + 1 steps
        P, N = lib.preroll_steps(1.0, 10.0), 5
        n = 10 * N
        end = lib.window_end_sample(0, P, N, "frame_step_end")
        self.assertEqual(end - n, (P + 1) * N - n)
        self.assertGreaterEqual(end - n, 0)

    def test_preroll_clip_matches_step2_clip_after_the_preroll(self):
        rng = np.random.default_rng(1)
        source = rng.normal(size=300)
        irs = [rng.normal(size=(2, int(L))) for L in (7, 12, 9, 15)]
        N, C, off, P = 10, 4, 37, 6
        step2 = s2.synthesize(source, irs, N, off, C)
        pre = s2.synthesize(source, lib.preroll_irs(irs, P), N, lib.preroll_offset(off, P, N), C)
        self.assertEqual(pre.shape[1], (P + len(irs)) * N)
        np.testing.assert_allclose(pre[:, P * N:], step2, rtol=0, atol=1e-12)
        # the pre-roll is the start pose's response heard before step 0 (the sound playing before the episode)
        np.testing.assert_allclose(pre[:, :N], s2.step_block(source, irs[0], off - P * N, N), atol=1e-12)

    def test_gain_rule(self):
        g = lib.fixed_gain_db([-40.0, -30.0, -20.0, float("-inf")], -20.0, 100.0)
        self.assertAlmostEqual(g["gain_db"], 0.0)
        self.assertEqual(g["n_silent"], 1)
        g = lib.fixed_gain_db(list(np.linspace(-60, -30, 101)), -20.0, 99.0)
        self.assertAlmostEqual(g["level_at_percentile_dbfs"], -30.3, places=6)
        self.assertAlmostEqual(g["gain_db"], 10.3, places=6)
        self.assertAlmostEqual(lib.rms_both_dbfs(np.full((2, 10), 0.1)), -20.0)
        with self.assertRaises(ValueError):
            lib.fixed_gain_db([float("-inf")], -20.0, 99.0)

    def test_bins_t1_and_reference(self):
        t1 = np.arange(252, dtype=float)[:, None] * np.ones((1, 3))
        b = lib.bin_frames(t1, 10, 25)
        self.assertEqual(b.shape, (10, 3))
        self.assertAlmostEqual(float(b[0, 0]), np.mean(np.arange(2, 27)))     # oldest 2 dropped
        self.assertAlmostEqual(float(b[-1, 0]), np.mean(np.arange(227, 252)))  # newest last
        ref = np.arange(1009, dtype=float)[:, None]
        r = lib.bin_frames(ref, 10, 100)
        self.assertAlmostEqual(float(r[0, 0]), np.mean(np.arange(9, 109)))
        with self.assertRaises(ValueError):
            lib.bin_frames(np.zeros((249, 2)), 10, 25)
        toks = np.stack([b, b + 1.0])
        np.testing.assert_allclose(lib.form(toks, "newest"), toks[:, -1])
        np.testing.assert_allclose(lib.form(toks, "mean10"), toks.mean(axis=1), rtol=1e-6)

    def test_reference_frames_of_one_window(self):
        import features as F
        x = np.random.default_rng(2).normal(size=(2, lib.window_samples(10.08, 44100))).astype(np.float32) * 0.1
        fr = F.ref_frames(F.ref_resample_16k(x, 44100, 16000), 512, 160, 64, 16000)
        self.assertEqual(fr["ild_ipd"].shape, (1009, 192))
        self.assertEqual(lib.bin_frames(fr["ild"], 10, 100).shape, (10, 64))

    def test_same_rules_as_stop_a_if_present(self):
        p = HERE / "stopa_audio.py"
        if not p.exists():
            self.skipTest("stopa_audio.py (PR #167) is not on this branch; the cross-check runs once both are merged")
        import stopa_audio as A
        self.assertEqual(A.kept_frames(100, 3), lib.kept_frames(100, 3))
        self.assertEqual(A.preroll_steps(10.08, 10.0), lib.preroll_steps(10.08, 10.0))
        for f in (0, 5, 99):
            self.assertEqual(A.window_end_sample(f, 101, 4410, "frame_step_end"), lib.window_end_sample(f, 101, 4410, "frame_step_end"))
        x = np.random.default_rng(3).normal(size=(252, 4))
        np.testing.assert_allclose(A.bin_frames(x, 10, 25), lib.bin_frames(x, 10, 25), rtol=1e-6)


class SplitAndSets(unittest.TestCase):
    def test_split_forced_disjoint_seeded(self):
        sc = [f"s{i:02d}" for i in range(20)]
        a = lib.split_scenes(sc + sc[:5], ["s03", "s07"], 0.5, 1)
        self.assertEqual(len(a["test"]), 10)
        self.assertIn("s03", a["test"])
        self.assertIn("s07", a["test"])
        self.assertFalse(set(a["test"]) & set(a["train"]))
        self.assertEqual(sorted(a["test"] + a["train"]), sorted(sc))
        self.assertEqual(a, lib.split_scenes(list(reversed(sc)), ["s07", "s03"], 0.5, 1))
        self.assertNotEqual(a["test"], lib.split_scenes(sc, ["s03", "s07"], 0.5, 2)["test"])
        b = lib.split_scenes(sc[:4], ["s00", "s01", "s02"], 0.5, 1)
        self.assertEqual(b["test"], ["s00", "s01", "s02"])
        with self.assertRaises(ValueError):
            lib.split_scenes(sc, ["zz"], 0.5, 1)

    def test_step_sets_and_side_helpers(self):
        rows = [{"los": True, "lateral_deg": 30, "true_side": 1, "cue_side": 1},
                {"los": True, "lateral_deg": -10, "true_side": -1, "cue_side": -1},
                {"los": False, "lateral_deg": -25, "true_side": -1, "cue_side": 0},
                {"los": False, "lateral_deg": 5, "true_side": 1, "cue_side": -1}]
        self.assertEqual(lib.step_set(rows, "los", 20).tolist(), [True, False, False, False])
        self.assertEqual(lib.step_set(rows, "occluded", 20).tolist(), [False, False, True, False])
        self.assertEqual(lib.step_set(rows, "occluded_any", 20).tolist(), [False, False, True, True])
        self.assertEqual(lib.first_wavefront_values(rows).tolist(), [1.0, 1.0, 0.0, 0.0])   # no side = not right
        self.assertAlmostEqual(lib.majority_side_share([1, -1, -1, -1, 0]), 0.75)
        self.assertIsNone(lib.majority_side_share([0]))
        self.assertEqual(lib.wavefront_agreement([0, 1, -1], [0, -1, -1]).tolist(), [1.0, 0.0, 1.0])
        ag = lib.probe_side_agreement(np.array([[30.0, -30.0], [30.0, 30.0]]), np.array([[40.0, 20.0], [-5.0, 170.0]]))
        self.assertEqual(ag.tolist(), [0.5, 0.5])
        self.assertEqual(lib.side_of([180.0, 0.0, 1.0]).tolist(), [-1, -1, 1])


class Checks(unittest.TestCase):
    def test_host_check(self):
        self.assertTrue(lib.host_check("abc", "abc")["passed"])
        self.assertFalse(lib.host_check("abd", "abc")["passed"])
        self.assertFalse(lib.host_check(None, "abc")["passed"])

    def test_failure_rule(self):
        r = lib.allowed_failures({"a": "ValueError('ear clipping failed (polygon not simple?)')"}, "ear clipping failed")
        self.assertTrue(r["ok"])
        r = lib.allowed_failures({"a": "ValueError('ear clipping failed')", "b": "RuntimeError('x')"}, "ear clipping failed")
        self.assertFalse(r["ok"])
        self.assertEqual(list(r["other"]), ["b"])


def s6(lo, flip, one):
    return ({"lr": {"mean": lo + 0.02, "lo": lo, "hi": lo + 0.04}}, {"flip_share": {"mean": flip}}, {"lr": {"mean": one}})


class Readings(unittest.TestCase):
    bars = {"two_ear_lr_lower_min": 0.90, "swapped_flip_min": 0.90, "one_channel_lr_max": 0.60}
    rule = {"metric": "balanced", "carries_lower_min": 0.70, "not_upper_max": 0.60, "one_channel_max": 0.60,
            "one_channel_test": "point"}

    def test_section6_bars(self):
        self.assertTrue(lib.section6_reading(*s6(0.90, 0.90, 0.60), self.bars)["passed"])
        self.assertFalse(lib.section6_reading(*s6(0.899, 0.95, 0.5), self.bars)["passed"])
        self.assertFalse(lib.section6_reading(*s6(0.95, 0.89, 0.5), self.bars)["passed"])
        self.assertFalse(lib.section6_reading(*s6(0.95, 0.95, 0.61), self.bars)["passed"])
        self.assertIsNone(lib.section6_reading(None, *s6(0.9, 0.9, 0.5)[1:], self.bars)["passed"])

    def test_section6_outcomes(self):
        o = lib.section6_outcome({"newest": True, "mean10": False}, {})
        self.assertEqual(o["label"], "pass")
        o = lib.section6_outcome({"newest": False, "mean10": True}, {"ild_ipd": {"newest": True}, "ild": {"newest": False}})
        self.assertEqual(o["label"], "newest_fails_mean_passes")
        self.assertEqual(o["t1_fail_read_as"]["newest"], ("encoder", ["ild_ipd"]))
        o = lib.section6_outcome({"newest": False, "mean10": False}, {"ild_ipd": {"newest": False, "mean10": False}})
        self.assertEqual(o["label"], "fail")
        self.assertEqual(o["t1_fail_read_as"]["mean10"][0], "renders_first")
        self.assertEqual(lib.section6_outcome({"newest": None}, {})["label"], "not_readable")

    def blk(self, m, lo, hi, plain=None):
        return {"balanced": {"mean": m, "lo": lo, "hi": hi}, "plain": plain or {"mean": m, "lo": lo, "hi": hi},
                "majority_side_share": 0.6, "n": 10, "n_scenes": 3}

    def test_occluded_labels(self):
        one = self.blk(0.5, 0.4, 0.63)
        r = lib.occluded_reading(self.blk(0.8, 0.70, 0.9), one, self.rule)
        self.assertEqual((r["label"], r["metric"]), ("carries", "balanced"))
        self.assertEqual(lib.occluded_reading(self.blk(0.5, 0.4, 0.60), one, self.rule)["label"], "does_not")
        r = lib.occluded_reading(self.blk(0.65, 0.55, 0.69), one, self.rule)
        self.assertEqual(r["label"], "partly_above_guessing")
        self.assertAlmostEqual(r["half_width"], 0.07)
        self.assertEqual(lib.occluded_reading(self.blk(0.62, 0.50, 0.74), one, self.rule)["label"],
                         "not_distinguishable_from_guessing")             # contains 0.50 (at the edge)
        self.assertEqual(lib.occluded_reading(self.blk(0.55, 0.30, 0.80), one, self.rule)["label"],
                         "not_distinguishable_from_guessing")             # too wide for "does not": no information
        self.assertEqual(lib.occluded_reading(self.blk(0.55, 0.51, 0.59), one, self.rule)["label"],
                         "does_not_weakly_above_guessing")                # "does not" first, the overlap named
        self.assertEqual(lib.occluded_reading(self.blk(0.55, 0.50, 0.60), one, self.rule)["label"], "does_not")
        self.assertEqual(lib.occluded_reading(self.blk(0.75, 0.70, 0.80), one, self.rule)["label"], "carries")    # at the bar
        self.assertEqual(lib.occluded_reading(self.blk(0.8, 0.75, 0.85), self.blk(0.61, 0.55, 0.7), self.rule)["label"], "void")
        self.assertEqual(lib.occluded_reading(None, one, self.rule)["label"], "not_readable")

    def test_metric_and_one_channel_test_are_parameters(self):
        # balanced 0.5 (a constant guess) but plain 0.75 on an imbalanced set: the metric decides
        acc = self.blk(0.5, 0.45, 0.55, plain={"mean": 0.8, "lo": 0.75, "hi": 0.85})
        one = self.blk(0.5, 0.4, 0.63)
        self.assertEqual(lib.occluded_reading(acc, one, self.rule)["label"], "does_not")
        self.assertEqual(lib.occluded_reading(acc, one, dict(self.rule, metric="plain"))["label"], "carries")
        acc = self.blk(0.8, 0.72, 0.9)
        self.assertEqual(lib.occluded_reading(acc, one, self.rule)["label"], "carries")
        self.assertEqual(lib.occluded_reading(acc, one, dict(self.rule, one_channel_test="upper"))["label"], "void")
        with self.assertRaises(ValueError):
            lib.occluded_reading(acc, one, dict(self.rule, one_channel_test="mean"))
        with self.assertRaises(ValueError):
            lib.occluded_reading(acc, one, dict(self.rule, metric="other"))

    def test_lr_block_balanced_and_baseline(self):
        az = np.array([30.0] * 61 + [-30.0] * 39)
        scenes = [f"s{i % 7}" for i in range(100)]
        b = lib.lr_block(az, np.full((3, 100), 30.0), scenes, 500, 0.95, 1)      # always "left"
        self.assertAlmostEqual(b["plain"]["mean"], 0.61)
        self.assertAlmostEqual(b["balanced"]["mean"], 0.5)
        self.assertAlmostEqual(b["majority_side_share"], 0.61)
        self.assertEqual((b["n_left"], b["n_right"], b["n_scenes"]), (61, 39, 7))
        b = lib.lr_block(az, np.stack([az, az, -az]), scenes, 500, 0.95, 1)      # two of three seeds right
        self.assertAlmostEqual(b["balanced"]["mean"], 2 / 3)
        self.assertLessEqual(b["balanced"]["lo"], 2 / 3 + 1e-12)
        self.assertAlmostEqual(b["balanced"]["half_width"], (b["balanced"]["hi"] - b["balanced"]["lo"]) / 2)
        self.assertEqual(lib.lr_block(az[:0], np.zeros((3, 0)), [], 10, 0.95, 1), {"n": 0})

    def test_crossfit_folds(self):
        sc = [f"s{i:02d}" for i in range(9)] * 3
        cf = lib.crossfit_folds(sc, 7)
        f0, f1 = set(cf["folds"][0]), set(cf["folds"][1])
        self.assertFalse(f0 & f1)
        self.assertEqual(f0 | f1, set(sc))
        self.assertEqual(abs(len(f0) - len(f1)), 1)
        self.assertEqual(cf, lib.crossfit_folds(list(reversed(sc)), 7))

    def test_config_holds_the_plan_numbers(self):
        cfg = sa.load_cfg()
        self.assertEqual(cfg["scoring"]["bars"], {"two_ear_lr_lower_min": 0.90, "swapped_flip_min": 0.90, "one_channel_lr_max": 0.60})
        o = cfg["scoring"]["occluded_rule"]
        self.assertEqual((o["carries_lower_min"], o["not_upper_max"], o["one_channel_max"]), (0.70, 0.60, 0.60))
        self.assertEqual((o["metric"], o["one_channel_test"], o["headline_probe"]), ("balanced", "point", "b"))
        self.assertEqual(cfg["scoring"]["min_lateral_deg"], 20.0)
        self.assertEqual(cfg["split"]["method"], "crossfit_two_fold")
        self.assertEqual(cfg["episodes"]["first_n"], 686)
        self.assertEqual(o["guess_level"], 0.50)
        self.assertIs(cfg["keep_for_step3"]["two_ear_clips"], True)
        self.assertEqual(cfg["host_check"]["episode"], "0710_841546_440")
        self.assertEqual(cfg["host_check"]["two_ear_sha256"], "22670415f9cde669c82e16250f1ace664776319ad50bd25ae9b65b98729daa49")
        self.assertEqual(cfg["renders"]["indirect_on"], {"indirect": None, "mesh_rule": False})
        self.assertEqual(sa.draw_ids(cfg, "draw2"), sa.draw_ids(cfg, "main")[:12])
        self.assertIn("0710_841546_440", sa.draw_ids(cfg, "draw2"))


class AudioCommands(unittest.TestCase):
    def test_gitignore_allow_list(self):
        g = sa.RUN_GITIGNORE
        for keep in ("!summary.json", "!host_check.json", "!gain.json", "!split.json", "!manifest.sha256"):
            self.assertIn(keep, g.splitlines())
        for line in g.splitlines():
            self.assertFalse(line.startswith("!") and any(x in line for x in ("clips/", ".wav", ".npy", ".npz", "windows.jsonl",
                                                                               "predictions", "episodes/")), line)

    def test_inputs_lists_and_poses(self):
        cfg = sa.load_cfg()
        ids = sa.draw_ids(cfg, "main")
        with tempfile.TemporaryDirectory() as d:
            pf = Path(d) / "poses_from"
            pf.mkdir()
            for e in ids[:200]:                       # stop C exported the first 200 only
                (pf / f"{e}.json").write_text("{}", encoding="utf-8")
            out = Path(d) / "inputs"
            sa.cmd_inputs(type("A", (), {"poses_from": pf, "out_dir": out})(), cfg)
            self.assertEqual((out / "ids.txt").read_text().split(), ids)
            self.assertEqual((out / "hostcheck_ids.txt").read_text().split(), ["0710_841546_440"])
            self.assertEqual(len(list((out / "poses" / "poses").glob("*.json"))), 200)
            self.assertEqual((out / "export_n.txt").read_text().split(), [str(len(ids))])
            with self.assertRaises(SystemExit):
                sa.cmd_inputs(type("A", (), {"poses_from": pf, "out_dir": out})(), cfg)

    def test_poses_check(self):
        cfg = sa.load_cfg()
        ids = sa.draw_ids(cfg, "main")

        def pose(e, machine, t):
            return json.dumps({"episode_id": e, "frames": [[0.0, 1.5, 0.25]], "render_s": t, "reset_s": 2 * t,
                               "video": f"/workspace/{machine}/videos/{e}.mp4"})
        with tempfile.TemporaryDirectory() as d:
            exp, up, run = Path(d) / "exp" / "poses", Path(d) / "up" / "poses", Path(d) / "run"
            for p in (exp, up, run):
                p.mkdir(parents=True)
            for e in ids:
                (exp / f"{e}.json").write_text(pose(e, "stopd", 0.5), encoding="utf-8")
            for e in ids[:200]:
                (up / f"{e}.json").write_text(pose(e, "stopc", 0.7), encoding="utf-8")   # timings and video path differ
            A = type("A", (), {"run": run, "exported": exp.parent, "uploaded": up.parent})()
            self.assertEqual(sa.cmd_poses_check(A, cfg), 0)
            r = json.loads((run / "poses_check.json").read_text())
            self.assertEqual(r["files_differing_per_field"], {"render_s": 200, "reset_s": 200, "video": 200})
            with self.assertRaises(SystemExit):                     # never overwritten
                sa.cmd_poses_check(A, cfg)
            (run / "poses_check.json").unlink()
            x = json.loads(pose(ids[5], "stopc", 0.7))
            x["frames"][0][2] = 0.2500001                            # no tolerance
            (up / f"{ids[5]}.json").write_text(json.dumps(x), encoding="utf-8")
            self.assertEqual(sa.cmd_poses_check(A, cfg), 5)
            self.assertEqual(json.loads((run / "poses_check.json").read_text())["differ"],
                             {ids[5]: {"key_sets_differ": [], "fields_differ": ["frames"]}})
            (run / "poses_check.json").unlink()
            x = json.loads(pose(ids[5], "stopc", 0.7))
            x["extra"] = 1                                           # key sets must be equal
            (up / f"{ids[5]}.json").write_text(json.dumps(x), encoding="utf-8")
            self.assertEqual(sa.cmd_poses_check(A, cfg), 5)
            (run / "poses_check.json").unlink()
            (up / f"{ids[5]}.json").write_text(pose(ids[5], "stopc", 0.7), encoding="utf-8")
            (exp / f"{ids[-1]}.json").unlink()
            self.assertEqual(sa.cmd_poses_check(A, cfg), 5)

    def test_episode_clip_end_to_end(self):
        """A made-up render folder in Step 2's layout: the pre-rolled clip, the window rows, the check against the saved
        clip (bit for bit here), and the responses deleted."""
        from scipy.io import wavfile
        rng = np.random.default_rng(4)
        sr, fps = 1000, 10.0
        N = int(sr / fps)
        n_steps = 8
        source = rng.normal(size=500)
        lens = rng.integers(5, 30, size=n_steps)
        irs = [rng.normal(size=(2, int(L))) for L in lens]
        off = 17
        with tempfile.TemporaryDirectory() as d:
            rdir = Path(d) / "paths" / "main"
            edir = rdir / "episodes" / "E_1"
            edir.mkdir(parents=True)
            (rdir / "clips").mkdir()
            padded, L = s2.pad_irs(irs)
            np.save(edir / "brirs.npy", padded)
            np.save(edir / "brir_lengths.npy", L)
            (edir / "episode.json").write_text(json.dumps({"step_samples": N, "start_offset_samples": off,
                                                           "source_inside_other_boxes": ["x"]}))
            steps = [{"step": i, "los": i % 2 == 0, "lateral_deg": 30.0, "azimuth_deg": 30.0, "true_side": 1,
                      "cue_side": 1, "itd_ms": 0.1, "distance_m": 2.0} for i in range(n_steps)]
            (edir / "steps.jsonl").write_text("".join(json.dumps(s) + "\n" for s in steps))
            clip = s2.synthesize(source, irs, N, off, 4)
            wavfile.write(str(rdir / "clips" / "E_1_two_ear.wav"), sr, clip.T.astype(np.float32))
            np.save(Path(d) / "source.npy", source)
            (Path(d) / "out").mkdir()
            audio = {"video_fps": fps, "window_s": 1.0, "source_frame_stride": 3, "window_end": "frame_step_end",
                     "clip_check_rel_tol": 1e-6}
            res = sa.episode_clip({"episode_id": "E_1", "render_dir": str(rdir), "audio": audio, "sr": sr, "draw": "main",
                                   "source_npy": str(Path(d) / "source.npy"), "crossfade": 4, "clips_gain_db": 0.0,
                                   "out_dir": str(Path(d) / "out")})
            self.assertEqual(res["preroll_steps"], 10)
            self.assertEqual([r["frame"] for r in res["rows"]], [0, 3, 6])
            self.assertTrue(res["check"]["within_tol"])
            self.assertTrue(all(r["enclosed"] for r in res["rows"]))
            self.assertFalse((edir / "brirs.npy").exists())
            saved = np.load(Path(d) / "out" / "E_1.npy")
            self.assertEqual(saved.shape, (2, (10 + n_steps) * N))
            r0 = res["rows"][0]
            w = lib.cut_window(saved, r0["window_end_sample"], lib.window_samples(1.0, sr))
            self.assertAlmostEqual(r0["level_dbfs"], lib.rms_both_dbfs(w), places=4)


class AnalysisEndToEnd(unittest.TestCase):
    """The reading on a tiny made-up run (few updates and resamples, so it runs in seconds): the split forces the
    two-draw scenes into the test half, every block is filled, and a clear made-up side signal reads as it should."""

    def test_report_on_made_up_features(self):
        cfg = copy.deepcopy(sa.load_cfg())
        cfg["probe"]["updates"] = 2000
        cfg["scoring"]["bootstrap"]["resamples"] = 300
        ids = sa.draw_ids(cfg, "main")
        d2 = sa.draw_ids(cfg, "draw2")
        rng = np.random.default_rng(5)
        dims = {"t1": 768, "ild_ipd": 192, "ild": 64}
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            for draw, eps, inputs in (("main", ids[:40], cfg["features"]["inputs"]), ("draw2", d2, cfg["two_draw"]["inputs"])):
                wd = run / "windows" / draw
                wd.mkdir(parents=True)
                rows = []
                for e in eps:
                    for k in range(15):
                        az = float(rng.uniform(-180, 180))
                        lat = float(np.degrees(np.arcsin(np.sin(np.radians(az)))))
                        rows.append({"draw": draw, "episode_id": e, "scene": sa.scene_of(e), "k": k, "frame": 3 * k,
                                     "level_dbfs": -30.0, "enclosed": k % 2 == 0, "los": k < 5, "lateral_deg": lat,
                                     "azimuth_deg": az, "true_side": 1 if az > 0 else -1, "cue_side": int(rng.integers(-1, 2))})
                (wd / "windows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
                for what, names in (("e1", ("t1",)), ("ref", ("ild_ipd", "ild"))):
                    fd = run / "features" / draw / what
                    fd.mkdir(parents=True)
                    for e in eps:
                        er = [r for r in rows if r["episode_id"] == e]
                        sig = np.array([3.0 * np.sin(np.radians(r["azimuth_deg"])) for r in er])
                        arr = {}
                        for nm in names:
                            base = 0.3 * rng.normal(size=(len(er), 10, dims[nm])).astype(np.float32)
                            for inp in inputs:
                                x = base.copy()
                                x[:, :, : dims[nm] // 2] += {"two_ear": sig, "swapped": -sig, "one_channel": 0 * sig}[inp][:, None, None]
                                arr[f"{nm}__{inp}"] = x
                        np.savez(fd / f"{e}.npz", **arr)
            (run / "gain.json").write_text(json.dumps({"gain_db": 5.0, "level_at_percentile_dbfs": -25.0, "n_windows": 600}))
            out, split, preds = an.report(run, cfg, "cpu", log=lambda *x: None)
        self.assertEqual(set(split["fold_of_scene"]), {sa.scene_of(e) for e in ids[:40]})
        self.assertEqual(out["test_steps"]["occluded"]["n"], out["lr"]["t1/newest/b/occluded/all/two_ear"]["n"])
        self.assertEqual(len(out["probe_training_windows"]["t1/newest/b"]), 2)
        self.assertEqual(out["two_draw"]["n_pairs"], 15 * len([e for e in d2 if e in ids[:40]]))
        self.assertEqual(out["section6"]["outcome"]["label"], "pass", out["section6"])
        self.assertEqual(out["occluded"]["t1/newest/b"]["label"], "carries")
        self.assertEqual((out["occluded"]["headline"]["probe"], out["occluded"]["headline"]["label"]), ("b", "carries"))
        self.assertLess(out["lr"]["t1/newest/b/occluded/all/one_channel"]["balanced"]["mean"], 0.6)
        self.assertIn("beside", out["section6"]["t1/newest"])
        self.assertIsNotNone(out["section6"]["t1/newest"]["two_ear_lr_half_width"])
        self.assertIsNotNone(out["occluded"]["t1/newest/b"]["half_width"])
        self.assertGreater(out["scores"]["t1/newest/a/los/all/swapped"]["flip_share"]["mean"], 0.9)
        self.assertAlmostEqual(out["level_after_gain_dbfs"]["all"]["median"], -25.0)
        self.assertTrue(preds)


if __name__ == "__main__":
    unittest.main()
