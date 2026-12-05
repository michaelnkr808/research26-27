"""Tests of the render noise test's pure parts on made-up inputs (no RLR). Run from src/:
/opt/homebrew/bin/python3.11 -m unittest -v test_stopc_noise"""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import stopc_noise as nz
import stopc_noise_analyze as na


def st(step, los, lat, cue, true, itd=0.1, ild=1.0):
    return {"step": step, "los": los, "lateral_deg": lat, "cue_side": cue, "true_side": true, "itd_ms": itd,
            "ild_db": ild, "onset_index": 5, "ir_samples": 100}


class Conditions(unittest.TestCase):
    def test_ray_mult_changes_only_the_ray_count(self):
        ov = {"transmission": True, "indirectRayCount": 500, "temporalCoherence": True, "threadCount": 1}
        out = nz.noisy_overrides(ov, 16)
        self.assertEqual(out["indirectRayCount"], 8000)
        self.assertEqual({k: v for k, v in out.items() if k != "indirectRayCount"},
                         {k: v for k, v in ov.items() if k != "indirectRayCount"})
        self.assertEqual(ov["indirectRayCount"], 500)          # input untouched
        with self.assertRaises(ValueError):
            nz.noisy_overrides({"threadCount": 1}, 4)

    def test_condition_limits(self):
        nz.check_condition(4, 1.0, 21)
        for bad in ((2, 0.0, 1), (1, 0.5, 1), (1, 0.0, 0)):
            with self.assertRaises(SystemExit):
                nz.check_condition(*bad)

    def test_lift_moves_every_frame_and_the_expected_height(self):
        p = {"listener_height_m": 1.3, "frames": [{"gs_eye": [1.0, 2.0, 1.3]}, {"gs_eye": [3.0, 4.0, 1.3]}]}
        q = nz.lifted_poses(p, 0.001)
        self.assertAlmostEqual(q["listener_height_m"], 1.301)
        self.assertEqual([round(f["gs_eye"][2], 6) for f in q["frames"]], [1.301, 1.301])
        self.assertEqual(q["frames"][1]["gs_eye"][:2], [3.0, 4.0])
        self.assertEqual(p["frames"][0]["gs_eye"][2], 1.3)     # input untouched
        cfg = {"rlr": {"overrides": {"indirectRayCount": 500}}, "poses": {"listener_height_m_expected": 1.3}}
        c = nz.noisy_step2_cfg(cfg, 4, 0.001)
        self.assertEqual(c["rlr"]["overrides"]["indirectRayCount"], 2000)
        self.assertAlmostEqual(c["poses"]["listener_height_m_expected"], 1.301)
        self.assertEqual(cfg["poses"]["listener_height_m_expected"], 1.3)

    def test_r1_lift_and_order(self):
        r = nz.LiftedResponder("rlr", {}, "h.sofa", "scenes", "mat.json", 0.1, lift_m=0.001)
        self.assertEqual([round(x, 6) for x in r.lifted_eye([0.5, 0.25, 1.3])], [0.5, 0.25, 1.301])
        self.assertEqual(nz.ordered([1, 2, 3], True), [3, 2, 1])
        self.assertEqual(nz.ordered([1, 2, 3], False), [1, 2, 3])


class Inputs(unittest.TestCase):
    def test_config_lists_step2s_12_batch_episodes(self):
        c = nz.load_noise_cfg()
        ids = c["path_episodes"]["ids"]
        self.assertEqual(len(ids), 12)
        self.assertEqual(ids[:2], ["0754_840890_138", "0180_840102_232"])
        self.assertEqual(c["r1"]["n"], 10)
        self.assertEqual(len(set(nz.scene_of(x) for x in ids)), 11)       # 0168_840093 holds two

    def test_write_inputs(self):
        c = nz.load_noise_cfg()
        ids = c["path_episodes"]["ids"]
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "cap.txt").write_text("\n".join(ids + ["9999_999999_1"]) + "\n")
            (d / "export").mkdir()
            for x in ids:
                (d / "export" / f"{x}.json").write_text(json.dumps({"id": x}))
            r = nz.write_inputs(c, d / "cap.txt", d / "export", d / "in")
            self.assertEqual((r["n_ids"], r["n_scenes"]), (12, 11))
            self.assertEqual((d / "in" / "ids.txt").read_text().split(), ids)
            self.assertEqual((d / "in" / "scenes.txt").read_text().split()[:2], ["0754_840890", "0180_840102"])
            self.assertEqual(json.loads((d / "in" / "poses" / f"{ids[5]}.json").read_text()), {"id": ids[5]})
            with self.assertRaises(SystemExit):
                nz.write_inputs(c, d / "cap.txt", d / "export", d / "in")            # never overwritten
            (d / "cap2.txt").write_text("\n".join(list(reversed(ids))) + "\n")
            with self.assertRaises(SystemExit):
                nz.write_inputs(c, d / "cap2.txt", d / "export", d / "in2")          # not the first n of the order

    def test_prepare_paths_creates_the_parent_folder(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "poses" / "poses").mkdir(parents=True)
            p = {"listener_height_m": 1.3, "frames": [{"gs_eye": [0.0, 0.0, 1.3]}]}
            for x in ("e1", "e2"):
                (d / "poses" / "poses" / f"{x}.json").write_text(json.dumps(p))
            out = d / "R" / "paths" / "a-w21"                                     # R/paths/ does not exist yet
            f, pd = nz.prepare_paths(out, ["e1", "e2"], False, d / "poses", 0.0)
            self.assertEqual(f.read_text().split(), ["e1", "e2"])
            self.assertEqual(pd, d / "poses")
            f, pd = nz.prepare_paths(d / "R" / "paths" / "b-x1-d2", ["e1", "e2"], True, d / "poses", 0.001)
            self.assertEqual(f.read_text().split(), ["e2", "e1"])
            q = json.loads((pd / "poses" / "e2.json").read_text())
            self.assertAlmostEqual(q["frames"][0]["gs_eye"][2], 1.301)
            out.mkdir()
            with self.assertRaises(SystemExit):
                nz.prepare_paths(out, ["e1"], False, d / "poses", 0.0)


class Compare(unittest.TestCase):
    def test_identical_draws_agree_fully(self):
        A = {"e1": [st(0, False, 30, 1, 1), st(1, True, 30, 1, 1), st(2, False, 5, 0, 1)]}
        c = na.compare_steps(A, json.loads(json.dumps(A)))
        self.assertTrue(c["identical"])
        self.assertEqual((c["occluded"]["side_agree"], c["occluded"]["n"]), (2, 2))
        self.assertEqual(c["occluded"]["side_disagree_share"], 0.0)
        self.assertEqual(c["unit"]["draw_A"], {"right": 1, "wrong": 0, "no_cue": 0})

    def test_differing_draws_split_by_line_of_sight(self):
        A = {"e1": [st(0, False, 30, 1, 1), st(1, False, 30, 0, 1), st(2, True, 30, 1, 1)]}
        B = {"e1": [st(0, False, 30, -1, 1, ild=2.0), st(1, False, 30, 0, 1), st(2, True, 30, 1, 1, ild=1.5)]}
        c = na.compare_steps(A, B)
        self.assertFalse(c["identical"])
        self.assertEqual(c["occluded"]["side_agree"], 1)
        self.assertAlmostEqual(c["occluded"]["side_disagree_share"], 0.5)
        self.assertEqual(c["los"]["side_agree"], 1)
        self.assertAlmostEqual(c["los"]["ild_abs_diff_db_max"], 0.5)
        self.assertEqual(c["unit"]["draw_B"], {"right": 0, "wrong": 1, "no_cue": 1})

    def test_steps_must_match(self):
        with self.assertRaises(SystemExit):
            na.compare_steps({"e": [st(0, False, 30, 1, 1)]}, {"e": [st(1, False, 30, 1, 1)]})

    def test_cues(self):
        A = {"u1": {"azimuth_deg": "90", "ild_db_all": "3.0"}, "u2": {"azimuth_deg": "0", "ild_db_all": "0.5"}}
        B = {"u1": {"azimuth_deg": "90", "ild_db_all": "-1.0"}, "u2": {"azimuth_deg": "0", "ild_db_all": "0.5"}}
        c = na.compare_cues(A, B)
        self.assertEqual(c["n_lateral"], 1)
        self.assertAlmostEqual(c["ild_abs_diff_db_max"], 4.0)
        self.assertEqual(c["n_ild_equal_4dp"], 1)
        self.assertEqual(c["sign_agree_lateral"], 0)

    def test_gap_reading(self):
        self.assertEqual(na.gap_closes({1: 0.4, 4: 0.25, 16: 0.15}), "closes")
        self.assertEqual(na.gap_closes({1: 0.4, 4: 0.3, 16: 0.25}), "does_not_close")   # not halved
        self.assertEqual(na.gap_closes({1: 0.4, 4: 0.45, 16: 0.1}), "does_not_close")   # not falling at each step
        self.assertEqual(na.gap_closes({1: 0.0, 4: 0.0, 16: 0.0}), "no_gap_at_1x")
        self.assertEqual(na.gap_closes({1: 0.4}), "incomplete")
        self.assertEqual(na.gap_closes({}), "not_measured")

    def test_levels(self):
        def c(agree, n):
            return {"occluded": {"side_agree": agree, "n": n}}
        self.assertEqual(na.level_paths(c(60, 100)), "as_low_as_across_hosts")
        self.assertEqual(na.level_paths(c(61, 100)), "between")
        self.assertEqual(na.level_paths(c(89, 100)), "between")
        self.assertEqual(na.level_paths(c(90, 100)), "high_at_500_rays")
        self.assertEqual(na.level_paths(c(0, 0)), "not_measured")
        self.assertEqual(na.level_paths(None), "not_measured")
        self.assertEqual(na.level_r1({"ild_abs_diff_db_median": 0.5}), "as_large_as_across_hosts")
        self.assertEqual(na.level_r1({"ild_abs_diff_db_median": 0.3}), "between")
        self.assertEqual(na.level_r1({"ild_abs_diff_db_median": 0.1}), "small")

    def test_draw2_choice(self):
        same = {"identical": True}
        diff = {"identical": False}
        r_same = {"audio": {"n_compared": 10, "n_bit_identical": 10}}
        r_diff = {"audio": {"n_compared": 10, "n_bit_identical": 9}}
        a = {"paths": {"a-w1": same, "a-w12": diff, "a-w30": diff, "a-w21rev": same},
             "r1": {c: r_same for c in na.ARM_A}}
        ch = na.draw2_choice(a)
        self.assertEqual(ch["paths"], {"from": "a-w12", "workers": 12, "reverse": 0, "lift_mm": 0})
        self.assertEqual(ch["r1"], {"from": "lift", "workers": 21, "reverse": 0, "lift_mm": 1})
        a["r1"]["a-w21rev"] = r_diff
        self.assertEqual(na.draw2_choice(a)["r1"]["from"], "a-w21rev")


class Report(unittest.TestCase):
    def test_report_on_a_made_up_run(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            base = [st(0, False, 30, 1, 1), st(1, False, 30, 0, 1), st(2, True, 30, 1, 1)]
            noisy = {1: [st(0, False, 30, -1, 1), st(1, False, 30, 1, 1), st(2, True, 30, 1, 1)],
                     4: [st(0, False, 30, -1, 1), st(1, False, 30, 0, 1), st(2, True, 30, 1, 1)],
                     16: base}

            def put(cond, steps, ild, audio=0.0):
                import numpy as np
                from scipy.io import wavfile
                e = run / "paths" / cond / "episodes" / "e1"
                e.mkdir(parents=True)
                (run / "paths" / cond / "clips").mkdir()
                wavfile.write(str(run / "paths" / cond / "clips" / "e1_two_ear.wav"), 44100, np.full((8, 2), audio, np.float32))
                (run / "r1" / cond / "audio").mkdir(parents=True)
                wavfile.write(str(run / "r1" / cond / "audio" / "u1.wav"), 44100, np.full((8, 2), audio, np.float32))
                (e / "steps.jsonl").write_text("".join(json.dumps(s) + "\n" for s in steps))
                c = run / "r1" / cond / "cues"
                c.mkdir(parents=True)
                with open(c / "r1_cues.csv", "w", newline="") as fh:
                    w = csv.DictWriter(fh, ["uid", "azimuth_deg", "ild_db_all"])
                    w.writeheader()
                    w.writerow({"uid": "u1", "azimuth_deg": 90, "ild_db_all": ild})
            for c in ("a-w21",) + na.ARM_A:
                put(c, base, 2.0)
            put("b-x1-d2", noisy[1], 4.0, 0.5)
            put("b-x4-d1", base, 2.0)
            put("b-x4-d2", noisy[4], 3.0, 0.5)
            put("b-x16-d1", base, 2.0)
            put("b-x16-d2", noisy[16], 2.2, 0.5)
            na.main(["report", "--run", str(run)])
            s = json.loads((run / "summary.json").read_text())
            self.assertEqual(s["arm_b"]["paths_reading"], "closes")
            self.assertEqual(s["arm_b"]["r1_reading"], "closes")
            self.assertEqual(s["draw2"]["paths"]["from"], "lift")
            self.assertEqual(s["arm_b"]["paths_level_1x"], "as_low_as_across_hosts")   # 0 of 2 occluded agree
            self.assertEqual(s["arm_b"]["r1_level_1x"], "as_large_as_across_hosts")    # 2 dB apart
            self.assertEqual(s["arm_b"]["second_draw_obtained"], {"paths": True, "r1": True})
            self.assertFalse(s["arm_b"]["s3_9_released"])
            with self.assertRaises(SystemExit):
                na.main(["report", "--run", str(run)])          # never overwritten


class Guard(unittest.TestCase):
    def test_hashes(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for sub, files in (("a", {"x.wav": b"1", "y.wav": b"2", "z.wav": b"3"}), ("b", {"x.wav": b"1", "y.wav": b"9"})):
                (d / sub).mkdir()
                for n, b in files.items():
                    (d / sub / n).write_bytes(b)
            self.assertEqual(na.audio_hashes_equal(d / "a", d / "b"),
                             {"n_compared": 2, "n_identical": 1, "all_identical": False})
            self.assertEqual(na.audio_hashes_equal(d / "a", d / "missing")["n_compared"], 0)

    @staticmethod
    def k(side_agree, n, ident, n_cmp=3):
        return {"occluded": {"side_agree": side_agree, "n": n}, "los": {"side_agree": 5, "n": 5},
                "audio_hash": {"n_compared": n_cmp, "n_identical": n_cmp if ident else 0, "all_identical": ident}}

    def test_identical_draws_are_no_second_draw(self):
        k = self.k
        self.assertFalse(na.second_draw_obtained({1: k(95, 100, True), 4: k(95, 100, True), 16: k(95, 100, True)}, "paths"))
        self.assertFalse(na.second_draw_obtained({1: k(100, 100, False), 4: k(100, 100, False)}, "paths"))  # every step agrees
        self.assertFalse(na.second_draw_obtained({1: k(95, 100, True), 4: k(90, 100, False)}, "paths"))     # 1x identical
        self.assertFalse(na.second_draw_obtained({1: k(95, 100, False, n_cmp=0), 4: k(90, 100, False)}, "paths"))
        self.assertTrue(na.second_draw_obtained({1: k(95, 100, False), 4: k(97, 100, True)}, "paths"))
        self.assertFalse(na.second_draw_obtained({}, "paths"))
        r = lambda eq, ident: {"n_ild_equal_4dp": 10 if eq else 3, "n_files": 10,
                               "audio_hash": {"n_compared": 10, "n_identical": 0, "all_identical": ident}}
        self.assertFalse(na.second_draw_obtained({1: r(True, False), 4: r(True, False)}, "r1"))
        self.assertTrue(na.second_draw_obtained({1: r(False, False), 4: r(True, False)}, "r1"))

    def test_report_with_bit_identical_draws_releases_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            steps = [st(0, False, 30, 1, 1), st(1, False, 30, 1, 1), st(2, True, 30, 1, 1)]
            for c in ("a-w21",) + na.ARM_A + ("b-x1-d2", "b-x4-d1", "b-x4-d2", "b-x16-d1", "b-x16-d2"):
                e = run / "paths" / c / "episodes" / "e1"
                e.mkdir(parents=True)
                (e / "steps.jsonl").write_text("".join(json.dumps(s) + "\n" for s in steps))
                (run / "paths" / c / "clips").mkdir()
                (run / "paths" / c / "clips" / "e1_two_ear.wav").write_bytes(b"same")
            na.main(["report", "--run", str(run)])
            b = json.loads((run / "summary.json").read_text())["arm_b"]
            self.assertEqual(b["paths_level_1x"], "no_second_draw")                 # not "high_at_500_rays"
            self.assertEqual(b["paths_reading"], "no_second_draw")
            self.assertFalse(b["s3_9_released"])

    def test_crosshost(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            mine = [st(0, False, 30, 1, 1), st(1, False, 30, -1, 1), st(2, True, 30, 1, 1)]
            theirs = [st(0, False, 30, 1, 1), st(1, False, 30, 1, 1), st(2, True, 30, 1, 1)]
            for root, steps in ((d / "run" / "paths" / "a-w21", mine), (d / "stopc" / "paths" / "indirect_on", theirs)):
                (root / "episodes" / "e1").mkdir(parents=True)
                (root / "episodes" / "e1" / "steps.jsonl").write_text("".join(json.dumps(s) + "\n" for s in steps))
            for root, ild in ((d / "run" / "r1" / "a-w21", 2.0), (d / "stopc" / "r1" / "indirect_on", 2.5)):
                (root / "cues").mkdir(parents=True)
                with open(root / "cues" / "r1_cues.csv", "w", newline="") as fh:
                    w = csv.DictWriter(fh, ["uid", "azimuth_deg", "ild_db_all"])
                    w.writeheader()
                    w.writerow({"uid": "u1", "azimuth_deg": 90, "ild_db_all": ild})
            out = d / "logs" / "crosshost.json"
            na.main(["crosshost", "--run", str(d / "run"), "--stopc", str(d / "stopc"), "--out", str(out)])
            res = json.loads(out.read_text())
            self.assertAlmostEqual(res["paths_vs_stopc"]["occluded_side_agree_share"], 0.5)
            self.assertAlmostEqual(res["across_hosts_step2_vs_stopc"]["share"], 568 / 1169)
            self.assertAlmostEqual(res["r1_vs_stopc"]["ild_abs_diff_db_median"], 0.5)
            with self.assertRaises(SystemExit):
                na.main(["crosshost", "--run", str(d / "run"), "--stopc", str(d / "stopc"), "--out", str(out)])


if __name__ == "__main__":
    unittest.main()
