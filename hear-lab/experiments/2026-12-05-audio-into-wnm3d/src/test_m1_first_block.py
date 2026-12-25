import contextlib
import copy
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import closedloop_decode_check as DC
import m1_first_block as M

RELEASE = {"q01": [0.1, -0.4, -0.5], "q99": [0.9, 0.4, 0.7]}
TRAINED = {"q01": [0.2, -0.2, -0.3], "q99": [0.7, 0.2, 0.3]}


def frames(steps_rad, move=0.2):
    y, out = 0.3, {}
    for k in range(M.BLOCK + 1):
        out[k] = {"frame": k, "eye": [move * k, 0.0, 1.3], "forward": [math.cos(y), math.sin(y), 0.0]}
        y += steps_rad[k] if k < M.BLOCK else 0.0
    return out


def world(turn, n=40, dead=lambda i: i % 2 == 0):
    """turn(condition, i, side) is the trained model's net turn in radians; what is driven is the release's decode of it."""
    ids = [f"{i % 10:04d}_1_{i}" for i in range(n)]
    D = {}
    for c in M.ER.CONDS:
        d = {k: {} for k in ("frames", "q0", "q1", "s0", "render0", "commanded")}
        for i, e in enumerate(ids):
            side = 1 if i // 10 % 2 else -1
            own = np.zeros((M.BLOCK, 3))
            own[:, 2] = turn(c, i, side) / M.BLOCK
            d["frames"][e] = frames(DC.redecode(own, TRAINED, RELEASE)[:, 2])
            tok = "same" if dead(i) else f"{e}{c}"
            d["q0"][e] = {"episode_id": e, "frame_index": 0, "step_idx": 0, "condition": c, "present": M.PRESENT[c], "tokens_sha256": tok,
                          "feats_sha256": f"f{e}{c == 'swapped'}", "window_sha256": e}
            d["q1"][e] = {"frame_index": M.BLOCK}
            d["s0"][e] = {"present": M.PRESENT[c], "sha_received": tok, "feats_sha_received": d["q0"][e]["feats_sha256"]}
            d["render0"][e] = {"lateral_deg": 40.0 * side, "los": i < 4}
            d["commanded"][e] = 1.6
        D[c] = {**d, "outcomes": list(ids), "weights": M.WEIGHTS_SHA256, "served": [["argv", "src", "cfg"]]}
    return ids, D


class TestRecover(unittest.TestCase):
    def test_the_turn_comes_back_as_the_trained_model_meant_it(self):
        own = np.linspace(-0.08, 0.08, M.BLOCK)
        d = np.zeros((M.BLOCK, 3))
        d[:, 2] = own
        driven = DC.redecode(d, TRAINED, RELEASE)[:, 2]
        self.assertGreater(abs(driven - own).max(), 0.01)
        np.testing.assert_allclose(M.recover(M.yaw_steps(frames(driven)), RELEASE, TRAINED), own, atol=1e-12)

    def test_a_turn_across_the_back_is_wrapped(self):
        f = frames([0.0] * M.BLOCK)
        f[1]["forward"], f[2]["forward"] = [math.cos(3.1), math.sin(3.1), 0], [math.cos(-3.1), math.sin(-3.1), 0]
        self.assertAlmostEqual(M.yaw_steps(f)[1], 2 * math.pi - 6.2)


class TestChecks(unittest.TestCase):
    def setUp(self):
        self.ids, self.D = world(lambda c, i, s: 0.2 * s + 0.001)

    def test_a_sound_run_passes(self):
        bad, seen = M.assumptions(self.ids, self.D, RELEASE)
        self.assertEqual(bad, [])
        self.assertEqual((seen["off"]["frames"], seen["off"]["not_turned"]), (320, 0))

    def test_each_break_is_named(self):
        e = self.ids[3]
        cases = {
            "not one outcome": lambda D: D["off"]["outcomes"].append(e),
            "not every id has its rows": lambda D: D["off"]["q1"].pop(e),
            "other weights": lambda D: D["swapped"].update(weights="x"),
            "arguments or code differ": lambda D: D["swapped"].update(served=[["argv", "other", "cfg"]]),
            "not at the start": lambda D: D["swapped"]["q0"][e].update(step_idx=1),
            "present mark": lambda D: D["off"]["s0"][e].update(present=1.0),
            "not received as sent": lambda D: D["intact"]["s0"][e].update(sha_received="x"),
            "second query is not at frame": lambda D: D["off"]["q1"][e].update(frame_index=5),
            "first block is missing": lambda D: D["off"]["frames"][e].pop(0),
            "start pose differs": lambda D: D["off"]["frames"][e][0].update(eye=[9, 9, 1.3]),
            "source angle or line of sight": lambda D: D["off"]["render0"][e].update(lateral_deg=1.0),
            "audio window differs": lambda D: D["off"]["q0"][e].update(window_sha256="x"),
            "length is logged": lambda D: D["off"]["commanded"].pop(e),
            "did not change the features": lambda D: [D["swapped"]["q0"][e].update(feats_sha256=D["intact"]["q0"][e]["feats_sha256"]),
                                                      D["swapped"]["s0"][e].update(feats_sha_received=D["intact"]["q0"][e]["feats_sha256"])],
            "frames without a turn": lambda D: D["off"]["frames"][e][5].update(forward=D["off"]["frames"][e][4]["forward"]),
        }
        for text, breaks in cases.items():
            D = copy.deepcopy(self.D)
            breaks(D)
            bad, _ = M.assumptions(self.ids, D, RELEASE)
            self.assertTrue(any(text in b for b in bad), (text, bad))

    def test_values_piled_up_at_the_edge_stop_the_reading(self):
        edge = DC.decode(np.array([0.0, 0.0, 1.0]), RELEASE)[2]
        self.D["off"]["frames"][self.ids[0]] = frames([edge] * M.BLOCK)
        self.assertTrue(any("lie at the edge" in b for b in M.assumptions(self.ids, self.D, RELEASE)[0]))

    def test_known_answer(self):
        ten = self.ids[:10]
        intact = self.D["intact"]["frames"]
        driven = {e: frames(M.recover(M.yaw_steps(intact[e]), RELEASE, TRAINED)) for e in ten}
        self.assertTrue(M.known_answer(intact, driven, RELEASE, TRAINED)["passes"])
        self.assertFalse(M.known_answer(intact, {e: driven[e] for e in ten[:9]}, RELEASE, TRAINED)["passes"])
        s = M.recover(M.yaw_steps(intact[ten[0]]), RELEASE, TRAINED)
        s[0] += math.radians(0.2)
        self.assertFalse(M.known_answer(intact, {**driven, ten[0]: frames(s)}, RELEASE, TRAINED)["passes"])


class TestRead(unittest.TestCase):
    def test_a_model_that_hears_passes_and_one_that_only_hears_the_dead_windows_says_so(self):
        ids, D = world(lambda c, i, s: 0.2 * s * (-1 if c == "swapped" else 1))
        r = M.read(ids, D, RELEASE, TRAINED)
        self.assertEqual(r["m1"]["intact_minus_swapped"]["mean"], 1.0)
        self.assertTrue(r["sentence"].startswith("passes") and "loud enough" not in r["sentence"])
        self.assertEqual((r["live"]["n"], r["constant"]["n"], r["line_of_sight"]["n"]), (20, 20, 4))
        ids, D = world(lambda c, i, s: 0.2 * (s if i % 2 == 0 and c != "swapped" else 1))
        r = M.read(ids, D, RELEASE, TRAINED)
        self.assertEqual((r["live"]["intact_minus_swapped"]["mean"], r["constant"]["intact_minus_swapped"]["mean"]), (0.0, 0.5))
        self.assertTrue(r["sentence"].startswith("passes") and "loud enough" in r["sentence"])

    def test_possible_stops_are_counted_and_taken_as_not_toward(self):
        ids, D = world(lambda c, i, s: 0.2 * s)
        D["intact"]["commanded"][ids[0]] = 0.7
        own = np.zeros((M.BLOCK, 3))
        own[1:, 2] = 0.03
        own[0, 2] = 0.0005
        D["intact"]["frames"][ids[1]] = frames(DC.redecode(own, TRAINED, RELEASE)[:, 2], move=0.05)
        r = M.read(ids, D, RELEASE, TRAINED)
        self.assertEqual(r["possible_stops"], {"intact": {"all": 2, "eligible": 2}, "swapped": {"all": 0, "eligible": 0}, "off": {"all": 0, "eligible": 0}})
        self.assertEqual(r["m1_possible_stops_not_toward"]["intact"]["toward"], 38)

    def test_every_result_has_one_sentence(self):
        s = lambda m, lo, hi: {"n": 5, "intact_minus_swapped": {"mean": m, "lo": lo, "hi": hi}}
        self.assertIn("(encoder live: 0.200 [0.100, 0.300] of 5; encoder constant: 0.300 [0.200, 0.400] of 5)", M.sentence(s(0.2, 0.1, 0.3), s(0.2, 0.1, 0.3), s(0.3, 0.2, 0.4)))
        live, not_live = s(0.2, 0.1, 0.3), s(-0.2, -0.3, -0.1)
        for a, v, start, has, lacks in (
                (s(0.2, 0.1, 0.3), live, "passes", "", "loud enough"), (s(0.2, 0.1, 0.3), not_live, "passes", "loud enough", "not excluded"),
                (s(0.1, 0.01, 0.2), live, "does not pass: a small", "not excluded", "loud enough"),
                (s(0.05, 0.01, 0.1), not_live, "does not pass: a small", "loud enough", "not excluded"),
                (s(0.16, -0.01, 0.3), live, "does not pass: no sign", "not excluded", "loud enough"),
                (s(0.0, -0.1, 0.1), live, "does not pass: no sign", "", "not excluded"),
                (s(-0.1, -0.2, -0.01), live, "does not pass: at the first turn the model turns away", "", "not excluded")):
            t = M.sentence(a, v, live)
            self.assertTrue(t.startswith(start), t)
            self.assertIn(has, t)
            self.assertNotIn(lacks, t)


class TestMain(unittest.TestCase):
    def test_other_ids_are_refused(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "eval-fs1-r2"
            p.mkdir()
            (p / "ids.txt").write_text("a\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                M.main(["--results", t, "--out", str(Path(t) / "o.json")])

    def test_a_failed_check_writes_no_reading_and_checks_only_shows_none(self):
        ids, D = world(lambda c, i, s: 0.2 * s)
        ten = {e: frames(M.recover(M.yaw_steps(D["intact"]["frames"][e]), RELEASE, TRAINED)) for e in ids[:10]}
        with tempfile.TemporaryDirectory() as t:
            res, out = Path(t), Path(t) / "o.json"
            (res / "eval-fs1-r2").mkdir()
            (res / "eval-fs1-r2" / "ids.txt").write_text("\n".join(ids), encoding="utf-8")
            for k in M.KNOWN:
                p = res / k / "runs" / "T"
                p.mkdir(parents=True)
                (p / "stope_client_frames.jsonl").write_text("".join(json.dumps({**r, "episode_id": e}) + "\n" for e, f in ten.items() for r in f.values()))
            run = lambda *x: M.main(["--results", t, "--out", str(out), *x])
            with mock.patch.object(M, "IDS_SHA256", M.sha256(res / "eval-fs1-r2" / "ids.txt")), \
                    mock.patch.object(M, "stats_of", lambda p: RELEASE if "release" in str(p) else TRAINED), \
                    mock.patch.object(M, "load_run", lambda T: D[T.parts[-3]]), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run("--checks-only"), 0)
                self.assertNotIn("reading", json.loads(out.read_text()))
                self.assertEqual(run(), 0)
                self.assertIn("sentence", json.loads(out.read_text())["reading"])
                D["off"]["weights"] = "x"
                self.assertEqual(run(), 1)
                self.assertTrue(json.loads(out.read_text())["reading"].startswith("nothing is read"))


if __name__ == "__main__":
    unittest.main()
