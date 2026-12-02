"""Tests of the model runner's plumbing, the peak check and the run preparation on the Mac, with stand-ins named here
and never used for results: FakeModel answers by the louder ear (as the bring-up's test_pipeline_smoke) and reads
WAV files with scipy (the release's loader is not on the Mac); the generator output is a temporary folder holding the
committed listen-v1 ground truth and short seeded-noise WAV files written by the test; the clips of the clip check are
seeded noise written by the test.
"""
from __future__ import annotations

import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml
from scipy.io import wavfile

import _paths
import midasheng_lib as ml
import peak_check
import prepare_run
import questions as qs
import run_scored as rs

CFG = yaml.safe_load((_paths.EXP / "config.yaml").read_text(encoding="utf-8"))
LV1 = _paths.GENERATOR / "results" / "listen-v1" / "gen"


class FakeModel:
    def __init__(self, clip_loader=False):
        self.clip_loader, self.calls = clip_loader, []

    def load_audio(self, path):
        sr, x = wavfile.read(str(path))
        x = np.asarray(x, dtype=np.float32)
        x = x[None, :] if x.ndim == 1 else x.T
        x = np.repeat(x, 2, axis=0) if x.shape[0] == 1 else x
        return np.clip(x, -1, 1) if self.clip_loader else x

    def generate(self, audio, text, max_new_tokens):
        self.calls.append(text)
        opts = ml.prompt_options(text)
        el, er = float(np.sum(audio[0] ** 2)), float(np.sum(audio[1] ** 2))
        word = "ahead" if abs(el - er) < 1e-9 * max(el, er, 1e-12) else ("left" if el > er else "right")
        for letter, t in opts.items():
            if ml.direction_of_option(t) == word:
                return f"{letter}: {t}"
        return "The answer is " + next(iter(opts))

    def release_parse(self, response, options):
        return ml.parse_multi_choice_response(response, options)

    def sync(self):
        pass


def fake_gen_dir(root: Path, peak=1.0, scored=False) -> Path:
    """scored=True: the copied listen-v1 records are edited into what a scored run would hold (every clip scored, the
    telephone renamed to the dog class, an audibility record of 2 s per interval and 1 s per window). Test inputs."""
    g = root / "gen"
    shutil.copytree(LV1 / "ground_truth", g / "ground_truth")
    if scored:
        for p in (g / "ground_truth").glob("*.json"):
            d = json.loads(p.read_text())
            for s in d["sources"]:
                s["clip_use"] = "scored"
                s["class"] = "dog" if s["class"] == "telephone" else s["class"]
                s["audibility"] = {"nonquiet_s_by_interval": [2.0] * len(s["sounding_intervals_s"]),
                                   "nonquiet_s_window": {"start": 1.0, "end": 1.0}}
            p.write_text(json.dumps(d))
    shutil.copy(LV1 / "scenes.jsonl", g / "scenes.jsonl")
    (g / "clips").mkdir()
    rng = np.random.default_rng(0)
    for p in (g / "ground_truth").glob("*.json"):
        uid = p.stem
        left_louder = json.loads(p.read_text())["sources"][0]["steps"][0]["azimuth_deg"] > 0
        x = rng.standard_normal((4410, 2)) * 0.1
        x[:, 1 if left_louder else 0] *= 0.3
        x *= peak / np.abs(x).max()
        wavfile.write(str(g / "clips" / f"{uid}_two_ear.wav"), 44100, x.astype(np.float32))
        wavfile.write(str(g / "clips" / f"{uid}_one_channel.wav"), 44100, x.mean(axis=1).astype(np.float32))
    return g


class Runner(unittest.TestCase):
    def test_runs_records_and_parser_check(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            g = fake_gen_dir(td)
            built = qs.build_all(qs.load_scenes(g), CFG, require_scored=False, require_audibility=False,
                                 class_names={"telephone": "the telephone"})
            out = td / "model"
            out.mkdir()
            m = FakeModel()
            res = rs.run_all(m, built["runs"], g, out, 1024, say=lambda s: None)
            recs = ml.jsonl_read(out / "runs.jsonl")
            self.assertEqual((res["n_runs"], len(recs), res["n_parser_disagree"]), (built["n_runs"], built["n_runs"], 0))
            self.assertEqual(len({r["run_id"] for r in recs}), len(recs))
            self.assertEqual(m.calls, [r["prompt"] for r in recs])          # one generate call per run
            b2 = [r for r in recs if r["family"] == "B2" and r["input"] == "two_ear"]
            self.assertTrue(all(r["letter"] for r in b2))
            # resume: nothing left to do
            res2 = rs.run_all(m, built["runs"], g, out, 1024, done={r["run_id"] for r in recs}, say=lambda s: None)
            self.assertEqual(res2["n_runs"], 0)

    def test_loader_check(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertFalse(rs.loader_check(FakeModel(), Path(td))["clips"])
            self.assertTrue(rs.loader_check(FakeModel(clip_loader=True), Path(td))["clips"])

    def test_refusals_before_any_model_load(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            args = ["--gen-dir", str(td), "--model-dir", str(td), "--repo-dir", str(td), "--out", str(td / "o")]
            self.assertEqual(rs.main(args), 2)                               # proposals pending
            c = dict(CFG, proposals_confirmed_by_lead="2026-12-01")
            cp = td / "c.yaml"
            cp.write_text(yaml.safe_dump(c))
            self.assertEqual(rs.main(["--config", str(cp)] + args), 2)       # no peaks.json
            ok, why = rs.peaks_ok(td / "o", td)
            self.assertFalse(ok)


class Peaks(unittest.TestCase):
    def test_threshold(self):
        ref = CFG["peak_check"]["bringup_max_two_ear_peak"]
        lim = ref * 10 ** (6 / 20)
        self.assertTrue(peak_check.verdict({"x_two_ear": lim * 0.999, "x_one_channel": 1.0}, ref, 6.0)["pass"])
        v = peak_check.verdict({"x_two_ear": 1.0, "x_one_channel": lim * 1.001}, ref, 6.0)
        self.assertFalse(v["pass"])                                         # one-channel files count too
        self.assertAlmostEqual(v["limit"], 6.9622, places=3)

    def test_on_files(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            c = json.loads(json.dumps(CFG, default=str))
            c["peak_check"]["shared_gain_db"] = None                  # no gain here (test_shared_gain has the gain)
            cp = td / "cfg-nogain.yaml"
            cp.write_text(yaml.safe_dump(c))
            for peak, rc in ((5.0, 0), (8.0, 4)):
                g = fake_gen_dir(td / f"p{peak}", peak, scored=True)
                out = td / f"o{peak}"
                self.assertEqual(peak_check.main(["--config", str(cp), "--gen-dir", str(g), "--out", str(out)]), rc)
                pk = json.loads((out / "peaks.json").read_text())
                self.assertEqual(pk["n_files"], 24)
                self.assertAlmostEqual(pk["max_two_ear"], peak, places=4)
                self.assertEqual(rs.peaks_ok(out, g)[0], rc == 0)
                self.assertEqual(pk["scenes_jsonl_sha256"], peak_check.scenes_sha256(g))
            with open(td / "p5.0" / "gen" / "scenes.jsonl", "a") as fh:      # the generator output changed afterwards
                fh.write("\n")
            ok, why = rs.peaks_ok(td / "o5.0", td / "p5.0" / "gen")
            self.assertFalse(ok)
            self.assertIn("sha256", why)
            g = fake_gen_dir(td / "truth", 1.0)                 # the telephone is listening_only: truth error, exit 5
            self.assertEqual(peak_check.main(["--gen-dir", str(g), "--out", str(td / "otruth")]), 5)
            self.assertFalse((td / "otruth" / "peaks.json").exists())


    def test_shared_gain(self):
        """PLAN S3's one shared gain: null is none; a number scales every file's peak in the check, peaks.json records it,
        the runner refuses a peaks.json made with another gain, and run_all scales the loader's array and records it."""
        self.assertEqual(peak_check.shared_gain({"peak_check": {"shared_gain_db": None}}), (None, 1.0))
        self.assertEqual(peak_check.shared_gain(CFG)[0], -1.0)          # the committed config: PLAN amendment 2026-12-02
        self.assertAlmostEqual(peak_check.shared_gain({"peak_check": {"shared_gain_db": -6.0}})[1], 0.501187, places=5)
        for bad in ("pending", True, float("nan")):
            with self.assertRaises(ValueError):
                peak_check.shared_gain({"peak_check": {"shared_gain_db": bad}})
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            g = fake_gen_dir(td / "p8", 8.0, scored=True)       # 8.0 fails with no gain (test_on_files)
            for gain_db, rc in ((-1.0, 4), (-2.0, 0)):           # 8.0 x 0.891 = 7.13 is over the 6.96 limit; x 0.794 = 6.35 passes
                c = json.loads(json.dumps(CFG, default=str))
                c["peak_check"]["shared_gain_db"] = gain_db
                cp = td / f"cfg{gain_db}.yaml"
                cp.write_text(yaml.safe_dump(c))
                out = td / f"o{gain_db}"
                self.assertEqual(peak_check.main(["--config", str(cp), "--gen-dir", str(g), "--out", str(out)]), rc)
                pk = json.loads((out / "peaks.json").read_text())
                self.assertEqual(pk["shared_gain_db"], gain_db)
                self.assertAlmostEqual(pk["max_two_ear"], 8.0 * 10 ** (gain_db / 20), places=4)
                self.assertAlmostEqual(max(pk["peaks_before_gain"].values()), 8.0, places=4)
                self.assertEqual(rs.peaks_ok(out, g, gain_db)[0], rc == 0)
            ok, why = rs.peaks_ok(td / "o-2.0", g, None)            # made with -2 dB, config without gain: refused
            self.assertFalse(ok)
            self.assertIn("shared gain", why)
            ok, why = rs.peaks_ok(td / "o-2.0", g, -1.0)
            self.assertFalse(ok)
            # run_all applies the gain to what the model gets and records it
            g1 = fake_gen_dir(td / "p1", 1.0)
            built = qs.build_all(qs.load_scenes(g1), CFG, require_scored=False, require_audibility=False,
                                 class_names={"telephone": "the telephone"})
            seen = {}

            class Peeking(FakeModel):
                def generate(self, audio, text, max_new_tokens):
                    seen.setdefault(self._key, float(np.abs(audio).max()))
                    return super().generate(audio, text, max_new_tokens)

                def load_audio(self, path):
                    self._key = Path(path).name
                    return super().load_audio(path)

            for gain_db in (None, -6.0):
                out = td / f"m{gain_db}"
                out.mkdir()
                seen.clear()
                rs.run_all(Peeking(), built["runs"], g1, out, 1024, say=lambda s: None, gain_db=gain_db)
                recs = ml.jsonl_read(out / "runs.jsonl")
                self.assertTrue(all(r["shared_gain_db"] == gain_db for r in recs))
                if gain_db is None:
                    base = dict(seen)
                else:
                    for k, v in seen.items():
                        self.assertAlmostEqual(v, base[k] * 10 ** (-6.0 / 20), places=5)
            m0 = ml.jsonl_read(td / "mNone" / "runs.jsonl")
            m6 = ml.jsonl_read(td / "m-6.0" / "runs.jsonl")
            self.assertEqual([r["letter"] for r in m0], [r["letter"] for r in m6])   # the louder-ear fake is level-blind


class Prepare(unittest.TestCase):
    def test_clip_list(self):
        cl = yaml.safe_load((_paths.EXP / "clips.yaml").read_text())
        ids = [c["id"] for c in cl["clips"]]
        self.assertEqual((len(ids), len(set(ids))), (60, 60))
        sp = [c for c in cl["clips"] if c["class"] == "speech"]
        self.assertEqual((len(sp), len({c["speaker"] for c in sp})), (40, 40))
        self.assertEqual(sorted({c["class"] for c in cl["clips"]} - {"speech"}),
                         ["clock_alarm", "dog", "vacuum_cleaner", "washing_machine"])
        self.assertTrue(all(c["use"] == "scored" and c["path"].endswith(".wav") for c in cl["clips"]))
        self.assertEqual(prepare_run.unfilled(cl), [])   # WAV hashes filled after the conversion (2026-12-01)
        self.assertTrue(all(len(c["sha256"]) == 64 and c["sha256"] != c["flac_sha256"] for c in sp))

    def test_merged_generator_config(self):
        g = prepare_run.merged_generator_config(CFG, _paths.EXP)
        base = yaml.safe_load((_paths.GENERATOR / "config.yaml").read_text())
        for k in base:
            if k not in ("batch", "clip_rules", "sound"):
                self.assertEqual(g[k], base[k], k)                         # geometry, engine, seed unchanged
        self.assertEqual(g["batch"]["scene_walk"], "per_scenario")
        self.assertEqual(g["clip_rules"], {"b_cross": "distinct_classes", "c_allow_repeated_clip": False,
                                           "max_quiet_stretch_s": 1.0, "c_hard_class": "speech"})
        self.assertTrue(g["sound"]["clip_list"].endswith("2026-12-01-scored-run-10s/clips.yaml"))
        import generate_scenes as gs
        self.assertEqual(gs.refusals(g), [])
        bad = json.loads(json.dumps(CFG))
        bad["generator"]["overrides"]["scenarios"] = {"a_gap": {"depth_m": 1.0}}
        with self.assertRaises(ValueError):
            prepare_run.merged_generator_config(bad, _paths.EXP)
        bad = json.loads(json.dumps(CFG))
        bad["generator"]["overrides"]["batch"]["pairs_per_scenario"] = 50
        with self.assertRaises(ValueError):
            prepare_run.merged_generator_config(bad, _paths.EXP)

    def write_clips(self, root: Path, spec):
        import scenelib as sl
        entries = []
        for i, (cls, spk, gappy) in enumerate(spec):
            x = np.random.default_rng(i).standard_normal(44100 * 2) * 0.1
            if gappy:
                x[22050:22050 + 66150] = 0.0                          # 1.5 s of silence
            p = root / f"c{i}.wav"
            wavfile.write(str(p), 44100, x.astype(np.float32))
            entries.append({"id": f"c{i}", "class": cls, "speaker": spk, "path": p.name, "sha256": sl.sha256_file(p),
                            "licence": "test", "source": "seeded noise written by the test", "use": "scored"})
        (root / "clips.yaml").write_text(yaml.safe_dump({"clips": entries}))
        return root / "clips.yaml"

    def test_clip_check(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            g = prepare_run.merged_generator_config(CFG, _paths.EXP)
            g["sound"]["clip_list"] = str(self.write_clips(td, [("speech", "1", False), ("speech", "2", True),
                                                                ("dog", None, False), ("vacuum_cleaner", None, False),
                                                                ("clock_alarm", None, True)]))
            r = prepare_run.clip_check(CFG, g, td)
            self.assertEqual(r["problems"], [])
            self.assertEqual(r["failed"], ["c1", "c4"])
            self.assertEqual(r["nonspeech_classes_kept"], ["dog", "vacuum_cleaner"])
            self.assertFalse(r["enough_classes"])                       # 2 non-speech classes: stop
            self.assertAlmostEqual(next(c for c in r["clips"] if c["id"] == "c1")["longest_quiet_stretch_s"], 1.5, places=2)
            g["sound"]["clip_list"] = str(self.write_clips(td, [("speech", "1", False), ("speech", "1", False),
                                                                ("dog", None, False), ("washing_machine", None, False),
                                                                ("clock_alarm", None, False)]))
            r = prepare_run.clip_check(CFG, g, td)
            self.assertTrue(r["enough_classes"])
            self.assertTrue(any("speaker" in p for p in r["problems"]))   # two clips of one speaker

    def test_refuses_pending(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = (_paths.EXP / "config.yaml").read_text(encoding="utf-8")
            pending = re.sub(r"(?m)^proposals_confirmed_by_lead:.*$", "proposals_confirmed_by_lead: pending", cfg)
            self.assertNotEqual(pending, cfg)
            (Path(td) / "config.yaml").write_text(pending, encoding="utf-8")
            self.assertEqual(prepare_run.main(["--config", str(Path(td) / "config.yaml"),
                                               "gen-config", "--out", str(Path(td) / "g.yaml")]), 2)


def fake_ka_clips(root: Path, n=6, top=3.4894) -> Path:
    """Stand-in known-answer clips (seeded noise, the louder ear on the true side), largest two-ear peak = top. Test only."""
    import csv
    d = root / "ka"
    (d / "clips").mkdir(parents=True)
    rng = np.random.default_rng(1)
    with open(d / "clips.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["clip_id", "scene", "position_index", "azimuth_deg", "true_side"])
        for i in range(n):
            side = ml.LEFT if i % 2 == 0 else ml.RIGHT
            x = rng.standard_normal((4410, 2)) * 0.1
            x[:, 1 if side == ml.LEFT else 0] *= 0.3
            x *= (top if i == 0 else top / 2) / np.abs(x).max()
            wavfile.write(str(d / "clips" / f"k{i}_two_ear.wav"), 44100, x.astype(np.float32))
            wavfile.write(str(d / "clips" / f"k{i}_one_channel.wav"), 44100, x.mean(axis=1).astype(np.float32))
            w.writerow([f"k{i}", "s", 0, 30.0 if side == ml.LEFT else -30.0, side])
    return d


class KnownAnswerCheck(unittest.TestCase):
    def test_check_gain_verdict_and_runner_gate(self):
        """PLAN amendment 2026-12-02, part 2: the gain takes the clips' largest two-ear peak to the scored batch's after
        its gain; the bring-up's stage runs with it; a PASS lets the runner on, anything else stops it (exit 7)."""
        import known_answer_check as kac
        import run_model as brm
        bcfg_path = (_paths.EXP / CFG["model"]["bringup_config"]).resolve()
        bcfg = yaml.safe_load(bcfg_path.read_text())

        def stage(model):
            def run(args):
                a = dict(zip(args[::2], args[1::2]))
                self.assertEqual((a["--stages"], a["--config"]), ("ka", str(bcfg_path)))
                brm.stage_known_answer(model, bcfg, Path(a["--clips-dir"]), Path(a["--out"]), gain_db=float(a["--ka-gain-db"]))
                return 0
            return run

        class Left(FakeModel):
            def generate(self, audio, text, max_new_tokens):
                return next(f"{k}: {t}" for k, t in ml.prompt_options(text).items() if ml.direction_of_option(t) == "left")

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            g = fake_gen_dir(td / "p8", 8.0, scored=True)
            c = json.loads(json.dumps(CFG, default=str))
            c["peak_check"]["shared_gain_db"] = -2.0
            c["known_answer_check"]["n_clips"] = 6
            c["model"]["bringup_config"] = str(bcfg_path)               # the copy lives in a temporary folder
            cp = td / "cfg.yaml"
            cp.write_text(yaml.safe_dump(c))
            ka = fake_ka_clips(td)
            common = ["--config", str(cp), "--gen-dir", str(g), "--clips-dir", str(ka), "--model-dir", "m", "--repo-dir", "r"]
            out = td / "o"
            self.assertEqual(kac.main(common + ["--out", str(out)], run_stage=stage(FakeModel())), 2)   # no peaks.json yet
            self.assertEqual(peak_check.main(["--config", str(cp), "--gen-dir", str(g), "--out", str(out)]), 0)
            self.assertFalse(rs.ka_ok(c, out, -2.0)[0])                                   # no ka_check.json: refused
            self.assertEqual(kac.main(common + ["--out", str(out)], run_stage=stage(FakeModel())), 0)
            k = json.loads((out / "ka_check.json").read_text())
            top = 8.0 * 10 ** (-2.0 / 20)
            self.assertEqual((k["verdict"], k["pass"], k["n_runs"], k["scored_shared_gain_db"]), ("PASS", True, 6 * 3 * 3, -2.0))
            self.assertAlmostEqual(k["scored_max_two_ear_after_gain"], top, places=4)
            self.assertAlmostEqual(k["ka_max_two_ear_peak"] * k["ka_gain_linear"], k["scored_max_two_ear_after_gain"], places=9)
            recs = ml.jsonl_read(out / "known_answer_check" / "known_answer" / "ka_runs.jsonl")
            self.assertTrue(all(r["shared_gain_db"] == k["ka_gain_db"] for r in recs))
            self.assertEqual(rs.ka_ok(c, out, -2.0), (True, ""))
            self.assertFalse(rs.ka_ok(c, out, None)[0])                                   # made for another gain
            self.assertEqual(rs.ka_ok({**c, "known_answer_check": {"required": False}}, out, None), (True, ""))
            self.assertEqual(kac.main(common + ["--out", str(out)], run_stage=stage(FakeModel())), 2)   # never overwritten
            # a model that always says "left": FAIL, exit 7, the runner refuses
            out2 = td / "o2"
            peak_check.main(["--config", str(cp), "--gen-dir", str(g), "--out", str(out2)])
            self.assertEqual(kac.main(common + ["--out", str(out2)], run_stage=stage(Left())), 7)
            ok, why = rs.ka_ok(c, out2, -2.0)
            self.assertFalse(ok)
            self.assertIn("FAIL", why)
            # clips that are not the bring-up's (another peak), or another count: refused before any model run
            for n, pk in ((6, 2.0), (5, 3.4894)):
                o = td / f"o{n}{pk}"
                peak_check.main(["--config", str(cp), "--gen-dir", str(g), "--out", str(o)])
                bad = fake_ka_clips(td / f"bad{n}{pk}", n, pk)
                args = ["--config", str(cp), "--gen-dir", str(g), "--clips-dir", str(bad), "--model-dir", "m", "--repo-dir", "r"]
                self.assertEqual(kac.main(args + ["--out", str(o)], run_stage=stage(FakeModel())), 2)
                self.assertFalse((o / "known_answer_check").exists())
            # a peak check that fails (-1 dB on 8.0): refused
            c1 = dict(c, peak_check=dict(c["peak_check"], shared_gain_db=-1.0))
            cp1 = td / "cfg1.yaml"
            cp1.write_text(yaml.safe_dump(c1))
            o1 = td / "o1"
            self.assertEqual(peak_check.main(["--config", str(cp1), "--gen-dir", str(g), "--out", str(o1)]), 4)
            self.assertEqual(kac.main(["--config", str(cp1)] + common[2:] + ["--out", str(o1)], run_stage=stage(FakeModel())), 2)


if __name__ == "__main__":
    unittest.main()
