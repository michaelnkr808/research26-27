"""Tests of train_m0.py on made-up rows (no model, no data). Run from this folder:
/opt/homebrew/bin/python3.11 -m unittest test_train_m0"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import train_m0 as T

BOOT = {"resamples": 2000, "level": 0.95, "seed": 20261207}


def rows_for(samples, conds=("intact", "swapped", "off", "feats_zeroed", "t1_zeroed"), action=None, dyn=None):
    """samples: [(episode, index)]; action(ep, idx, cond) -> loss."""
    out = []
    for ep, idx in samples:
        for c in conds:
            out.append({"episode": ep, "index": idx, "step": idx, "condition": c,
                        "loss": 1.0, "action_loss": action(ep, idx, c) if action else 1.0,
                        "dynamics_loss": dyn(ep, idx, c) if dyn else 0.5})
    return out


SCENES = ["0001_111111", "0002_222222", "0003_333333", "0004_444444", "0005_555555"]
SAMPLES = [(f"{s}_{t}", i) for s in SCENES for t in (10, 20) for i in range(4)]


class TestPairing(unittest.TestCase):
    def test_scene_of(self):
        self.assertEqual(T.scene_of("0863_841785_127"), "0863_841785")
        with self.assertRaises(ValueError):
            T.scene_of("nounderscore")

    def test_refuses_missing_condition(self):
        rows = rows_for(SAMPLES)
        rows = [r for r in rows if not (r["episode"] == SAMPLES[0][0] and r["index"] == 0 and r["condition"] == "off")]
        with self.assertRaises(ValueError):
            T.pair_rows(rows)

    def test_refuses_duplicate(self):
        rows = rows_for(SAMPLES)
        rows.append(dict(rows[0]))
        with self.assertRaises(ValueError):
            T.pair_rows(rows)

    def test_refuses_without_required(self):
        with self.assertRaises(ValueError):
            T.pair_rows(rows_for(SAMPLES, conds=("intact", "off")))

    def test_refuses_nan(self):
        rows = rows_for(SAMPLES)
        rows[3]["action_loss"] = float("nan")
        with self.assertRaises(ValueError):
            T.pair_rows(rows)


class TestBootstrap(unittest.TestCase):
    def test_same_as_stopd_lr_block(self):
        """With 0/1 values the statistic is lr_block's plain accuracy: the same resampling gives the same interval."""
        import stopd_lib
        rng = np.random.default_rng(3)
        n = 60
        scenes = [SCENES[i % 5] for i in range(n)]
        correct = rng.integers(0, 2, n).astype(float)
        true_az = np.full(n, 30.0)
        preds = np.where(correct > 0, 30.0, -30.0)
        ref = stopd_lib.lr_block(true_az, preds[None, :], scenes, 10000, 0.95, 20261207)["plain"]
        got = T.scene_bootstrap(correct, scenes, 10000, 0.95, 20261207)
        self.assertAlmostEqual(got["mean"], ref["mean"], places=12)
        self.assertAlmostEqual(got["lo"], ref["lo"], places=12)
        self.assertAlmostEqual(got["hi"], ref["hi"], places=12)

    def test_deterministic(self):
        d = np.linspace(-1, 1, 40)
        sc = [SCENES[i % 5] for i in range(40)]
        self.assertEqual(T.scene_bootstrap(d, sc, 500, 0.95, 1), T.scene_bootstrap(d, sc, 500, 0.95, 1))


class TestReading(unittest.TestCase):
    def test_null_when_contains_zero_inclusive(self):
        self.assertEqual(T.reading({"lo": -0.1, "hi": 0.2}), T.NULL_TEXT)
        self.assertEqual(T.reading({"lo": 0.0, "hi": 0.2}), T.NULL_TEXT)
        self.assertEqual(T.reading({"lo": -0.2, "hi": 0.0}), T.NULL_TEXT)
        self.assertTrue(T.reading({"lo": -0.3, "hi": -0.1}).startswith("intact below"))
        self.assertTrue(T.reading({"lo": 0.1, "hi": 0.3}).startswith("intact above"))

    def test_clear_effect(self):
        # intact lower than swapped by 0.2 on every sample, off equal to intact: swapped gated "below", off null
        act = lambda e, i, c: {"intact": 1.0, "swapped": 1.2, "off": 1.0}.get(c, 1.05) + 0.01 * i  # noqa: E731
        res = T.analyse(rows_for(SAMPLES, action=act), BOOT)
        sw = res["intact_minus_swapped"]
        self.assertAlmostEqual(sw["action_loss"]["interval"]["mean"], -0.2, places=12)
        self.assertTrue(sw["reading"].startswith("intact below"))
        self.assertTrue(res["closed_loop_asked_for"])
        self.assertEqual(res["intact_minus_off"]["reading"], T.NULL_TEXT)
        self.assertEqual(sw["action_loss"]["per_scene"]["n_scenes_agreeing_in_sign"], 5)
        self.assertEqual(res["n_samples"], 40)
        self.assertEqual(res["n_scenes"], 5)
        self.assertEqual(sorted(res["report_only"]), ["feats_zeroed", "t1_zeroed"])
        self.assertNotIn("reading", res["report_only"]["feats_zeroed"])
        self.assertIn("dynamics_loss", sw)

    def test_null(self):
        # scenes disagree (two scenes intact lower, two higher, one equal; exact binary fractions): null
        shift = {"0001": 0.25, "0002": 0.25, "0003": -0.25, "0004": -0.25, "0005": 0.0}
        act = lambda e, i, c: 1.0 + (shift[e[:4]] if c == "swapped" else 0.0)  # noqa: E731
        res = T.analyse(rows_for(SAMPLES, action=act), BOOT)
        self.assertEqual(res["intact_minus_swapped"]["reading"], T.NULL_TEXT)
        self.assertFalse(res["closed_loop_asked_for"])

    def test_per_scene_and_visibility(self):
        act = lambda e, i, c: 1.0 + (0.3 if c == "swapped" and e.startswith("0001") else 0.0) - (0.1 if c == "swapped" else 0)  # noqa: E731
        vis = {e: e.endswith("_10") for e, _ in SAMPLES}
        res = T.analyse(rows_for(SAMPLES, action=act), BOOT, vis)
        ps = res["intact_minus_swapped"]["action_loss"]["per_scene"]
        self.assertEqual(ps["scenes"]["0001_111111"]["sign"], -1)
        self.assertEqual(ps["scenes"]["0002_222222"]["sign"], 1)
        self.assertEqual(ps["scenes"]["0001_111111"]["n_episodes"], 2)
        self.assertEqual(ps["scenes"]["0001_111111"]["n_samples"], 8)
        bv = res["intact_minus_swapped"]["action_loss"]["by_visibility"]
        self.assertEqual(bv["visible"]["n_samples"], 20)
        self.assertEqual(bv["not_visible"]["n_episodes"], 5)
        with self.assertRaises(ValueError):
            T.analyse(rows_for(SAMPLES, action=act), BOOT, {})

    def test_cli(self):
        act = lambda e, i, c: 1.0 + (0.2 if c == "swapped" else 0.0)  # noqa: E731
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "losses.jsonl"
            p.write_text("".join(json.dumps(r) + "\n" for r in rows_for(SAMPLES, action=act)), encoding="utf-8")
            cfg = Path(__file__).resolve().parent.parent / "config-train.yaml"
            import stopa_common as C
            real = C.load_config

            def lenient(path=None, allow_pending=False):
                return real(path, allow_pending=True)
            C.load_config = lenient     # the committed config still holds the owner's pending values
            try:
                self.assertEqual(T.main(["--losses", str(p), "--config", str(cfg), "--out", str(Path(d) / "m0.json")]), 0)
                with self.assertRaises(SystemExit):     # never overwritten
                    T.main(["--losses", str(p), "--config", str(cfg), "--out", str(Path(d) / "m0.json")])
            finally:
                C.load_config = real
            res = json.loads((Path(d) / "m0.json").read_text(encoding="utf-8"))
            self.assertEqual(res["bootstrap"], {"resamples": 10000, "level": 0.95, "seed": 20261207})
            self.assertTrue(res["intact_minus_swapped"]["reading"].startswith("intact below"))


if __name__ == "__main__":
    unittest.main()
