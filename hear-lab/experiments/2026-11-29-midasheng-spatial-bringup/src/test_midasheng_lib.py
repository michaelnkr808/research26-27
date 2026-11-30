"""Unit tests for the MiDashengLM-Spatial bring-up helpers (Mac, no torch, no RLR library, no scene files).

Run from this folder:  /opt/homebrew/bin/python3.11 -m unittest -v test_midasheng_lib

Covers: the release's prompt form (against a prompt published in the repo's demo manifest) and option rotation; the answer
parsing; the demo scoring and verdict; the STAR-Bench verdict; the room geometry helpers and the position pick; the three
conditions and their truth (the mirrored answer of the swapped condition); the known-answer tally and verdict; the Part 1
rule; the cost arithmetic; and that config.yaml's shared sections equal Step 2's.
"""
from __future__ import annotations

import math
import os
import re
import sys
import unittest
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))

import midasheng_lib as ml  # noqa: E402

STEP2 = EXP.parent / "2026-11-26-step2-audio-check"
OPTIONS = ["Left side", "Right side", "Directly ahead"]


class Prompts(unittest.TestCase):
    def test_matches_a_prompt_published_in_the_repo_demo_manifest(self):
        # source_localization/mix03 of example/demo/demo_manifest.jsonl (STAR-Bench spatial_localization_057)
        want = "What direction is the boy in?\n<A>: Directly ahead\n<B>: Left side\n<C>: Right side\n"
        self.assertEqual(ml.build_prompt("What direction is the boy in?", ["Directly ahead", "Left side", "Right side"]), want)

    def test_rotation_is_the_releases_cyclic_rule(self):
        # eval/starbench/infer.py: prepared = raw_options[-r:] + raw_options[:-r] if r else list(raw_options)
        self.assertEqual(ml.rotate_options(OPTIONS, "Left side", 0)["options"], ["Left side", "Right side", "Directly ahead"])
        self.assertEqual(ml.rotate_options(OPTIONS, "Left side", 1)["options"], ["Directly ahead", "Left side", "Right side"])
        self.assertEqual(ml.rotate_options(OPTIONS, "Left side", 2)["options"], ["Right side", "Directly ahead", "Left side"])
        letters = [ml.rotate_options(OPTIONS, "Right side", r)["answer_letter"] for r in range(3)]
        self.assertEqual(sorted(letters), ["<A>", "<B>", "<C>"])        # the right answer sits at every letter once

    def test_direction_words(self):
        self.assertEqual(ml.direction_of_option("Left side"), "left")
        self.assertEqual(ml.direction_of_option("to the RIGHT of the mic-holder"), "right")
        self.assertEqual(ml.direction_of_option("Directly ahead"), "ahead")
        self.assertEqual(ml.direction_of_option("Remains unchanged"), None)
        self.assertEqual(ml.direction_of_option("left and right"), None)
        self.assertEqual(ml.mirror_direction("left"), "right")
        self.assertEqual(ml.mirror_direction("ahead"), "ahead")


class Parsing(unittest.TestCase):
    def test_leading_letter_and_options(self):
        self.assertEqual(ml.leading_letter("A: left side"), "A")
        self.assertEqual(ml.leading_letter("A. To the right of the mic-holder"), "A")
        self.assertEqual(ml.leading_letter("<B>: Right side"), "B")
        self.assertEqual(ml.leading_letter("(C) in front"), "C")
        self.assertIsNone(ml.leading_letter("The sound is on the left"))
        self.assertEqual(ml.prompt_options("Q?\n<A>: Left side\n<B>: Right side\n"), {"A": "Left side", "B": "Right side"})
        self.assertEqual(ml.prompt_options("Q?\n(A) No\n(B) yes"), {"A": "No", "B": "yes"})

    def test_answer_letter(self):
        self.assertEqual(ml.answer_letter("B: Right side", OPTIONS), "B")
        self.assertEqual(ml.answer_letter("<A>", OPTIONS), "A")
        self.assertEqual(ml.answer_letter("The telephone is on the Left side.", OPTIONS), "A")   # by option text, release parser
        self.assertIsNone(ml.answer_letter("I cannot tell.", OPTIONS))
        self.assertIsNone(ml.answer_letter("", OPTIONS))

    def test_vendored_parser_is_the_releases(self):
        if not os.environ.get("RELEASE_EVAL_PY"):
            self.skipTest("set RELEASE_EVAL_PY to the release's eval/starbench/eval.py to check the vendored parser")
        src = Path(os.environ["RELEASE_EVAL_PY"]).read_text(encoding="utf-8")
        a, b = src.index("def parse_multi_choice_response"), src.index("def _metrics")
        ns: dict = {}
        exec("import re, string\nUPPER = string.ascii_uppercase\n" + src[a:b], ns)
        rng = np.random.default_rng(0)
        words = ["A", "B", "C", "left", "right", "Left side", "answer", "is", "option", "<A>", "(B)", "the", "<C>:", "ahead", "Directly ahead", "Right side", "答案是"]
        for _ in range(300):
            resp = " ".join(rng.choice(words, size=int(rng.integers(0, 9))))
            self.assertEqual(ml.parse_multi_choice_response(resp, OPTIONS), ns["parse_multi_choice_response"](resp, OPTIONS), resp)


def manifest_item(prompt, gt, pred, cat="source_localization", fn="x.wav", src="STAR-Bench/x"):
    return {"filename": fn, "prompt": prompt, "ground-truth": gt, "prediction": pred, "category": cat, "source": src}


class Demo(unittest.TestCase):
    P = "What is the location of this conversation?\n<A>: left side\n<B>: right side\n<C>: directly ahead\n"
    M = "Where is the waiter standing?\n(A) To the right of the mic-holder\n(B) to the left of the mic-holder\n(C) in front of the mic-holder"

    def test_closed_choice_rows(self):
        r = ml.demo_row(manifest_item(self.P, "A: left side", "A: left side"), "A: left side")
        self.assertTrue(r["closed_choice"] and r["match_authors"] and r["correct"] and r["exact_match_authors"])
        r = ml.demo_row(manifest_item(self.P, "A: left side", "A: left side"), "B: right side")
        self.assertFalse(r["match_authors"] or r["correct"])
        # MMAU-Pro form: the ground truth is the option text, the recorded prediction 'A. text'
        r = ml.demo_row(manifest_item(self.M, "To the right of the mic-holder", "A. To the right of the mic-holder"),
                        "A. To the right of the mic-holder")
        self.assertTrue(r["match_authors"] and r["correct"] and r["authors_correct"])
        self.assertEqual((r["letter_truth"], r["letter_authors"], r["letter_model"]), ("A", "A", "A"))

    def test_open_ended_rows_have_no_bar(self):
        r = ml.demo_row(manifest_item("Write a caption", "x", "y", cat="spatial_audio_caption"), "z")
        self.assertFalse(r["closed_choice"])
        self.assertNotIn("match_authors", r)

    def test_verdict_threshold_and_validity(self):
        def rows(n_match, n_closed, n_open):
            out = [{"closed_choice": True, "match_authors": i < n_match, "correct": True, "authors_correct": True,
                    "exact_match_authors": True} for i in range(n_closed)]
            return out + [{"closed_choice": False, "exact_match_authors": False} for _ in range(n_open)]
        self.assertEqual(ml.demo_verdict(rows(20, 22, 8), 0.9, 22)["verdict"], "PASS")       # 2 flips allowed
        self.assertEqual(ml.demo_verdict(rows(19, 22, 8), 0.9, 22)["verdict"], "FAIL")
        self.assertEqual(ml.demo_verdict(rows(21, 21, 8), 0.9, 22)["verdict"], "INVALID")     # not the manifest the rule was written for
        self.assertEqual(ml.demo_verdict(rows(22, 22, 8), 0.9, 22)["n_open_ended"], 8)


class StarBench(unittest.TestCase):
    PUB = {"spatial_acc": 70.3, "option_swap_acr": 64.1, "channel_swap_acr": 72.6}

    def test_verdict(self):
        mk = lambda aa, acr: {"Total": {"AA": f"{aa:.2f}%", "ACR": f"{acr:.2f}%", "total_runs": 1506, "unique_samples": 502}}
        self.assertEqual(ml.starbench_verdict(mk(68.0, 62.0), self.PUB, 5.0)["verdict"], "PASS")
        self.assertEqual(ml.starbench_verdict(mk(75.3, 64.1), self.PUB, 5.0)["verdict"], "PASS")     # exactly 5.0 above
        self.assertEqual(ml.starbench_verdict(mk(75.4, 64.1), self.PUB, 5.0)["verdict"], "FAIL")
        self.assertEqual(ml.starbench_verdict(mk(70.3, 58.0), self.PUB, 5.0)["verdict"], "FAIL")
        self.assertEqual(ml.pct("70.12%"), 70.12)


class Geometry(unittest.TestCase):
    L = np.array([[0, 0], [6, 0], [6, 2], [2, 2], [2, 6], [0, 6]], dtype=float)   # an L-shaped room

    def test_polygon(self):
        pts = np.array([[1, 1], [5, 1], [1, 5], [4, 4], [-1, 1], [2.5, 2.5]])
        self.assertEqual(ml.point_in_polygon(pts, self.L).tolist(), [True, True, True, False, False, False])
        d = ml.distance_to_polygon_edges(np.array([[1.0, 1.0], [5.0, 1.0], [3.0, 3.0]]), self.L)
        np.testing.assert_allclose(d, [1.0, 1.0, 1.0], atol=1e-9)

    def test_grid_clearance(self):
        g = ml.grid_in_room(self.L, 0.25, 0.5)
        self.assertGreater(len(g), 50)
        self.assertTrue(ml.point_in_polygon(g, self.L).all())
        self.assertGreaterEqual(ml.distance_to_polygon_edges(g, self.L).min(), 0.5 - 1e-9)

    def test_axis_offset_and_heading(self):
        self.assertAlmostEqual(ml.axis_offset_deg(0.0), 0.0)
        self.assertAlmostEqual(ml.axis_offset_deg(91.0), 1.0)
        self.assertAlmostEqual(ml.axis_offset_deg(-89.0), 1.0)
        self.assertAlmostEqual(ml.axis_offset_deg(44.0), 44.0)
        azs = ml.azimuth_list([30, 60, 90])
        self.assertEqual(azs, [30.0, -30.0, 60.0, -60.0, 90.0, -90.0])
        rng = np.random.default_rng(1)
        for _ in range(200):
            h = ml.choose_heading(rng, azs, 2.0)
            self.assertTrue(all(ml.axis_offset_deg(h + a) >= 2.0 for a in azs))
        self.assertIsNone(ml.choose_heading(np.random.default_rng(1), azs, 50.0, tries=20))   # impossible margin

    def test_source_position_signs(self):
        eye = [1.0, 2.0, 1.3]
        s = ml.source_position(eye, 0.0, 90.0, 2.0, 1.3)       # heading +x, 90 left: +y
        np.testing.assert_allclose(s, [1.0, 4.0, 1.3], atol=1e-9)
        s = ml.source_position(eye, 0.0, -90.0, 2.0, 1.3)
        np.testing.assert_allclose(s, [1.0, 0.0, 1.3], atol=1e-9)
        s = ml.source_position(eye, 90.0, 60.0, 2.0, 1.0)      # heading +y, 60 left: towards -x and +y
        self.assertLess(s[0], 1.0)
        self.assertGreater(s[1], 2.0)
        self.assertAlmostEqual(math.hypot(s[0] - 1.0, s[1] - 2.0), 2.0)
        self.assertEqual((ml.true_side(30.0), ml.true_side(-30.0)), ("left", "right"))

    def test_left_matches_step2_convention(self):
        sys.path.insert(0, str(STEP2 / "src"))
        sys.path.insert(1, str(EXP.parents[1] / "src"))
        import step2lib as s2
        eye = np.array([0.5, -1.0, 1.3])
        for h in (0.0, 33.0, 123.0, 250.0):
            fwd = np.array([math.cos(math.radians(h)), math.sin(math.radians(h)), 0.0])
            for a in ml.azimuth_list([30, 60, 90]):
                s = ml.source_position(eye, h, a, 2.0, 1.3)
                d = s2.source_direction(eye, fwd, s)
                self.assertEqual(d["true_side"], s2.LEFT if a > 0 else s2.RIGHT)
                self.assertAlmostEqual(d["azimuth_deg"], a, places=6)

    def test_first_scenes_of_the_step2_order(self):
        ids = (STEP2 / "episode_order.txt").read_text().split()
        self.assertEqual(ml.first_distinct_scenes(ids, 4), ["0754_840890", "0180_840102", "0168_840093", "0358_840577"])
        self.assertEqual(ml.first_distinct_scenes(["a_1", "a_2", "b_3"], 5), ["a", "b"])

    def test_walk_scenes_skips_and_keeps_order_index(self):
        calls = []

        def tryer(s, i):
            calls.append((s, i))
            return (s in ("c", "e", "f", "g"), {"scene": s}, None if s in ("c", "e", "f", "g") else "only 1 of 2 positions found")
        w = ml.walk_scenes(["a", "b", "c", "d", "e", "f", "g", "h"], 3, tryer)
        self.assertEqual(w["kept"], ["c", "e", "f"])
        self.assertEqual([s["scene"] for s in w["skipped"]], ["a", "b", "d"])
        self.assertEqual([s["order_index"] for s in w["skipped"]], [0, 1, 3])
        self.assertTrue(w["complete"])
        self.assertEqual(calls[-1], ("f", 5))                      # stops once enough are kept; g is never tried
        short = ml.walk_scenes(["a", "c"], 3, tryer)
        self.assertFalse(short["complete"])
        self.assertEqual(short["kept"], ["c"])

    def test_select_positions(self):
        cand = np.array([[x, 0.0] for x in np.arange(0, 20, 0.25)])
        rng = np.random.default_rng(0)
        seen = []

        def accept(xy):
            seen.append(xy)
            return {"ok": True} if xy[0] < 10 else None
        picked, tested = ml.select_positions(cand, rng, 3, 2.0, accept, 100)
        self.assertEqual(len(picked), 3)
        for i in range(3):
            for j in range(i):
                self.assertGreaterEqual(abs(picked[i][0][0] - picked[j][0][0]), 2.0)
        picked, tested = ml.select_positions(cand, np.random.default_rng(0), 3, 2.0, lambda xy: None, 7)
        self.assertEqual((len(picked), tested), (0, 7))                      # the cap on tests is kept


class Conditions(unittest.TestCase):
    def test_conditions(self):
        two = np.stack([np.arange(5.0), 10 + np.arange(5.0)])
        mono = np.stack([0.5 * (two[0] + two[1])] * 2)
        np.testing.assert_array_equal(ml.make_condition(two, mono, "two_ear"), two)
        np.testing.assert_array_equal(ml.make_condition(two, mono, "swapped"), two[::-1])
        np.testing.assert_array_equal(ml.make_condition(two, mono, "one_channel"), mono)
        np.testing.assert_array_equal(ml.make_condition(two, mono[0], "one_channel"), mono[:1])
        with self.assertRaises(ValueError):
            ml.make_condition(two, mono, "other")

    def test_truth(self):
        self.assertEqual(ml.run_truth("left", "two_ear"), "left")
        self.assertEqual(ml.run_truth("left", "swapped"), "right")
        self.assertEqual(ml.run_truth("right", "swapped"), "left")
        self.assertEqual(ml.run_truth("right", "one_channel"), "right")


def fake_runs(clips, cond_share, rotations=3, seed=0):
    """Scored runs with a chosen share correct per condition (deterministic), for tally and verdict tests."""
    runs = []
    for cond, share in cond_share.items():
        n_total = len(clips) * rotations
        n_right = int(round(share * n_total))
        k = 0
        for c in clips:
            for r in range(rotations):
                rot = ml.rotate_options(OPTIONS, "Left side" if ml.run_truth(c["true_side"], cond) == "left" else "Right side", r)
                truth = ml.run_truth(c["true_side"], cond)
                want_word = truth if k < n_right else ml.mirror_direction(truth)
                text = next(o for o in rot["options"] if ml.direction_of_option(o) == want_word)
                letter = "ABC"[rot["options"].index(text)]
                runs.append(ml.ka_run_record(c, cond, rot, f"{letter}: {text}"))
                k += 1
    return runs


class KnownAnswer(unittest.TestCase):
    CLIPS = [{"clip_id": f"s{i % 2}_p0_az{a:+d}", "scene": f"s{i % 2}", "position_index": 0, "azimuth_deg": float(a),
              "true_side": "left" if a > 0 else "right"} for i, a in enumerate([30, -30, 60, -60, 90, -90] * 8)]
    BAR = {"two_ear_min": 0.90, "swapped_min": 0.90, "one_channel_max": 0.60, "reversed_max": 0.10,
           "reversed_one_channel_lo": 0.40, "reversed_one_channel_hi": 0.60}

    def test_record_scoring(self):
        clip = {"clip_id": "c", "scene": "s", "position_index": 0, "azimuth_deg": 60.0, "true_side": "left"}
        rot = ml.rotate_options(OPTIONS, "Left side", 1)           # ['Directly ahead', 'Left side', 'Right side']
        r = ml.ka_run_record(clip, "two_ear", rot, "B: Left side")
        self.assertTrue(r["correct"] and r["pred"] == "left" and not r["unparsed"])
        r = ml.ka_run_record(clip, "two_ear", rot, "A: Directly ahead")
        self.assertFalse(r["correct"])
        self.assertEqual(r["pred"], "ahead")
        r = ml.ka_run_record(clip, "swapped", rot, "B: Left side")      # the answer is mirrored for swapped audio
        self.assertFalse(r["correct"])
        r = ml.ka_run_record(clip, "swapped", rot, "C: Right side")
        self.assertTrue(r["correct"])
        r = ml.ka_run_record(clip, "two_ear", rot, "no idea")
        self.assertTrue(r["unparsed"] and not r["correct"])

    def test_tally_and_verdict(self):
        t = ml.ka_tally(fake_runs(self.CLIPS, {"two_ear": 1.0, "swapped": 1.0, "one_channel": 0.5}))
        self.assertEqual(t["two_ear"]["n_runs"], 144)
        self.assertAlmostEqual(t["one_channel"]["share_correct"], 0.5)
        self.assertEqual(set(t["two_ear"]["share_correct_by_abs_azimuth"]), {"30.0", "60.0", "90.0"})
        self.assertEqual(set(t["two_ear"]["share_correct_by_scene"]), {"s0", "s1"})
        self.assertEqual(ml.ka_verdict(t, self.BAR)["verdict"], "PASS")
        for shares, want in (({"two_ear": 0.89, "swapped": 1.0, "one_channel": 0.5}, "FAIL"),
                             ({"two_ear": 1.0, "swapped": 0.89, "one_channel": 0.5}, "FAIL"),
                             ({"two_ear": 1.0, "swapped": 1.0, "one_channel": 0.65}, "FAIL"),
                             ({"two_ear": 0.90, "swapped": 0.90, "one_channel": 0.60}, "PASS")):
            self.assertEqual(ml.ka_verdict(ml.ka_tally(fake_runs(self.CLIPS, shares)), self.BAR)["verdict"], want, shares)
        self.assertEqual(ml.ka_verdict(ml.ka_tally(fake_runs(self.CLIPS, {"two_ear": 1.0})), self.BAR)["verdict"], "INCOMPLETE")

    def test_channel_order_reversed_is_its_own_verdict(self):
        bar = self.BAR
        v = lambda s: ml.ka_verdict(ml.ka_tally(fake_runs(self.CLIPS, s)), bar)["verdict"]
        self.assertEqual(v({"two_ear": 0.0, "swapped": 0.0, "one_channel": 0.5}), "CHANNEL_ORDER_REVERSED")
        self.assertEqual(v({"two_ear": 0.10, "swapped": 0.10, "one_channel": 0.40}), "CHANNEL_ORDER_REVERSED")
        self.assertEqual(v({"two_ear": 0.15, "swapped": 0.0, "one_channel": 0.5}), "FAIL")     # not both near zero
        self.assertEqual(v({"two_ear": 0.0, "swapped": 0.0, "one_channel": 0.0}), "FAIL")      # one-channel not near 0.5
        self.assertEqual(v({"two_ear": 1.0, "swapped": 1.0, "one_channel": 0.5}), "PASS")
        cfg = yaml.safe_load((EXP / "config.yaml").read_text())["part2"]["bar"]
        self.assertEqual((cfg["reversed_max"], cfg["reversed_one_channel_lo"], cfg["reversed_one_channel_hi"]), (0.10, 0.40, 0.60))

    def test_channel_level_check(self):
        rows = [{"truth_direction": "left", "level_dbfs_ch0": -10, "level_dbfs_ch1": -20},
                {"truth_direction": "right", "level_dbfs_ch0": -20, "level_dbfs_ch1": -10},
                {"truth_direction": "left", "level_dbfs_ch0": -20, "level_dbfs_ch1": -10}, {"truth_direction": None}]
        c = ml.channel_level_check(rows)
        self.assertEqual((c["left_truth_ch0_louder_ch1_louder"], c["right_truth_ch0_louder_ch1_louder"]), ([1, 1], [0, 1]))

    def test_wilson(self):
        lo, hi = ml.wilson(72, 144)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)
        self.assertIsNone(ml.wilson(0, 0))


class Part1AndCost(unittest.TestCase):
    def test_part1_rule(self):
        P, F = {"verdict": "PASS"}, {"verdict": "FAIL"}
        self.assertEqual(ml.part1_verdict(P, P, True)["verdict"], "REPRODUCED")
        self.assertEqual(ml.part1_verdict(P, None, True)["verdict"], "INCOMPLETE")      # 1B enabled but not run
        self.assertEqual(ml.part1_verdict(P, None, False)["verdict"], "REPRODUCED")
        self.assertEqual(ml.part1_verdict(P, F, True)["verdict"], "NOT_REPRODUCED")
        self.assertEqual(ml.part1_verdict(F, P, True)["verdict"], "NOT_REPRODUCED")
        self.assertEqual(ml.part1_verdict({"verdict": "INVALID"}, P, True)["verdict"], "NOT_REPRODUCED")
        self.assertEqual(ml.part1_verdict(None, None, True)["verdict"], "INCOMPLETE")

    def test_tokens_and_tiling(self):
        # processing_midashenglm_spatial.py calculate_mel_frames_dasheng: 10 s at 16 kHz -> 50 audio tokens
        self.assertEqual(ml.n_audio_tokens(160000), 50)
        self.assertEqual(ml.n_audio_tokens(480000), 150)
        x = np.arange(12.0).reshape(2, 6)
        y = ml.tile_to_duration(x, 2, 7.0)                          # 14 samples
        self.assertEqual(y.shape, (2, 14))
        np.testing.assert_array_equal(y[:, :6], x)
        np.testing.assert_array_equal(y[:, 6:12], x)
        np.testing.assert_array_equal(ml.tile_to_duration(x, 2, 3.0), x)   # same length: the clip itself
        s = ml.timing_stats([1.0, 2.0, 3.0])
        self.assertEqual((s["n"], s["median_s"], s["min_s"], s["max_s"]), (3, 2.0, 1.0, 3.0))


class Config(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load((EXP / "config.yaml").read_text())
        self.s2 = yaml.safe_load((STEP2 / "config.yaml").read_text())

    def test_shared_sections_equal_step2(self):
        self.assertEqual(self.cfg["rlr"], self.s2["rlr"])
        self.assertEqual(self.cfg["sound"], self.s2["sound"])
        for k, v in self.cfg["direction_check"].items():
            self.assertEqual(v, self.s2["direction_check"][k], k)
        for k in ("rlr_audio_propagation", "rlr_library_sha256", "interiorgs"):
            self.assertEqual(self.cfg["pins"][k], self.s2["pins"][k], k)
        self.assertEqual(self.cfg["step2"]["order_sha256"], self.s2["episodes"]["order_sha256"])
        self.assertEqual(self.cfg["part2"]["listener_height_m"], self.s2["poses"]["listener_height_m_expected"])

    def test_pins_are_full_hashes(self):
        m = self.cfg["pins"]
        self.assertRegex(m["model"]["revision"], r"^[0-9a-f]{40}$")
        self.assertRegex(m["authors_repo"]["commit"], r"^[0-9a-f]{40}$")
        self.assertRegex(m["star_bench"]["revision"], r"^[0-9a-f]{40}$")
        self.assertEqual(len(m["model"]["safetensors_sha256"]), 7)
        for h in list(m["model"]["safetensors_sha256"].values()) + list(m["model"]["code_and_config_sha256"].values()) + [
                m["star_bench"]["meta_sha256"], m["star_bench"]["audio_tarball_sha256"], m["authors_repo"]["demo_manifest_sha256"]]:
            self.assertRegex(h, r"^[0-9a-f]{64}$")

    def test_release_settings_and_proposal_gate(self):
        self.assertEqual(self.cfg["release_settings"]["dtype"], "float32")
        self.assertIn("proposals_confirmed_by_lead", self.cfg)
        self.assertEqual(self.cfg["part2"]["scenes_n"] * self.cfg["part2"]["positions_per_scene"] * 2 * len(self.cfg["part2"]["abs_azimuths_deg"]), 48)
        self.assertEqual(self.cfg["part2"]["clip_duration_s"] * 16000 / 160 // 4 // 5, 50.0 * self.cfg["part2"]["clip_duration_s"] / 10)
        self.assertEqual(ml.pending_values({"a": {"b": "pending", "c": 1}, "d": "x"}), ["a.b"])

    def test_gate_needs_a_real_date(self):
        ok = {"proposals_confirmed_by_lead": "2026-12-01"}
        self.assertEqual(ml.gate_problems(ok), [])
        for bad in (None, "", "   ", "yes", "pending", "2026-13-01", "2026-1-1", 20261201, True):
            self.assertEqual(ml.gate_problems({"proposals_confirmed_by_lead": bad}), ["proposals_confirmed_by_lead"], bad)
        self.assertEqual(ml.gate_problems({}), ["proposals_confirmed_by_lead"])
        self.assertEqual(ml.gate_problems({"proposals_confirmed_by_lead": "2026-12-01", "x": {"y": "pending"}}), ["x.y"])


if __name__ == "__main__":
    unittest.main()
