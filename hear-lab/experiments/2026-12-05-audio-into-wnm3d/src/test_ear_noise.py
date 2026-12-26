"""Tests of ear_noise.py, where it is used, and of ear_noise_trial.py. Run from this folder: /opt/homebrew/bin/python3.11 -m unittest test_ear_noise"""
import copy
import io
import json
import unittest

import numpy as np

import ear_noise as EN
import ear_noise_trial as T
import stopa_audio as A
import stopd_audio as SD
import stope_audio_service as AS
import stope_lib as L
import test_stope as TS


class Hiss(unittest.TestCase):
    def test_level_and_independent_ears(self):
        h = EN.hiss("a_1_1", 441000)
        self.assertEqual((h.shape, h.dtype), ((2, 441000), np.float32))
        for ear in h:
            self.assertAlmostEqual(20 * np.log10(ear.std()), -44.0, delta=0.1)
        self.assertLess(abs(np.corrcoef(h)[0, 1]), 0.01)

    def test_one_draw_per_episode_that_runs_on(self):
        a = EN.hiss("a_1_1", 5000)
        self.assertTrue(np.array_equal(a, EN.hiss("a_1_1", 5000)))
        self.assertTrue(np.array_equal(a, EN.hiss("a_1_1", 9000)[:, :5000]))
        for other in (EN.hiss("a_1_2", 5000), EN.hiss("a_1_1", 5000, draw=1)):
            self.assertLess(abs(np.corrcoef(a[0], other[0])[0, 1]), 0.1)

    def test_a_drive_draws_the_same_samples_as_a_saved_clip(self):
        whole, run = EN.hiss("a_1_1", 9000), EN.Running("a_1_1", EN.RAW_DBFS, 1000)
        for end in (1000, 1000, 1300, 4300, 9000):
            self.assertTrue(np.array_equal(run.window(end, 1000), whole[:, end - 1000:end]))
        for end, n in ((8000, 1000), (9500, 1001)):
            with self.assertRaises(ValueError):
                run.window(end, n)

    def test_audible_is_louder_than_the_hiss_in_the_window_and_its_newest_second(self):
        self.assertEqual([EN.audible({"level_dbfs": a, "newest_dbfs": b}) for a, b in ((-43, -43), (-43, -45), (-45, -43), (-44, -43))], [True, False, False, False])


class WhereItIsUsed(unittest.TestCase):
    def test_a_drive_hears_what_a_saved_clip_of_the_same_walk_gives(self):
        cfg = copy.deepcopy(TS.CFG)
        cfg["audio"]["ear_noise_dbfs"] = EN.RAW_DBFS
        back, log = TS.FakeBackend(), io.StringIO()
        ep = AS.EpisodeAudio(back, TS.S2CFG, cfg, TS.test_source(), log=log)
        info = ep.start("a_1_1", "a_1", "7", 3, [0.0, 0.0, 1.3], [1.0, 0.0, 0.0])
        heard = [ep.window(0)]
        for j in range(1, 4):
            ep.add_frame(j, [0.1 * j, 0.0, 1.3], [1.0, 0.0, 0.0])
            heard.append(ep.window(j))
        clip = A.preroll_clip(ep.source, back.irs, TS.N, info["start_offset_samples"], ep.C, TS.P).astype(np.float32)
        rows = [{"window_end_sample": A.window_end_sample(3 * j, TS.P, TS.N, "frame_step_end")} for j in range(4)]
        audio = {"window_s": cfg["clock"]["window_s"], "ear_noise_dbfs": EN.RAW_DBFS}
        saved = SD.episode_windows(SD.heard(clip, "a_1_1", audio), rows, audio, TS.SR)
        clean = SD.episode_windows(SD.heard(clip, "a_1_1", {}), rows, audio, TS.SR)
        for h, s, c in zip(heard, saved, clean):
            np.testing.assert_array_equal(h["window"], s)
            self.assertEqual(h["sha256"], L.array_sha256(s))
            self.assertAlmostEqual(20 * np.log10((s - c).std()), EN.RAW_DBFS, delta=0.1)
        first, second = [json.loads(x) for x in log.getvalue().splitlines()[:2]]
        self.assertEqual((first["ear_noise_dbfs"], "ear_noise_dbfs" in second), (EN.RAW_DBFS, False))

    def test_the_driving_tests_config_asks_for_it_and_the_older_ones_do_not(self):
        import yaml
        level = lambda name: yaml.safe_load((SD.EXP / name).read_text(encoding="utf-8"))["audio"].get("ear_noise_dbfs")
        self.assertEqual([level(n) for n in ("config-eval-side.yaml", "config-eval-fs1.yaml", "config-stopd.yaml")], [EN.RAW_DBFS, None, None])


class TheGatesSteps(unittest.TestCase):
    def test_a_quiet_step_is_dropped_and_no_later_one_taken_for_it(self):
        import side_gate as G
        row = {"episode_id": "a_1_1", "frames": 60, "in_picture_from": 40}
        loud = {("a_1_1", k): {"level_dbfs": -20.0, "newest_dbfs": -90.0 if k == 1 else -20.0} for k in range(20)}
        self.assertEqual(G.heard_steps(row, 4, None), [0, 1, 2, 3])
        self.assertEqual(G.heard_steps(row, 4, loud), [0, 2, 3])
        self.assertEqual(G.heard_steps({**row, "in_picture_from": 4}, 4, loud), [0])


class Trial(unittest.TestCase):
    def test_a_window_needs_both_levels_above_the_hiss(self):
        row = {"los": True, "distance_m": 3.0, "azimuth_deg": 90.0}
        got = T.shares([{**row, "level_dbfs": -20.0, "newest_dbfs": -20.0}, {**row, "level_dbfs": -20.0, "newest_dbfs": -50.0}, {**row, "los": False, "level_dbfs": -20.0, "newest_dbfs": -20.0}], -44.0)
        self.assertEqual(got["in acoustic sight"], {"windows": 2, "above": 0.5})
        self.assertEqual(got["out of it"]["above"], 1.0)


if __name__ == "__main__":
    unittest.main()
