"""Tests of the training run's pieces in stopa_measure.py and stopa_runtime.py (RUN-train.md): value, steps-for,
poses-check, keys-check, zeroinit-rule, losses --pick even, budget with several steps and --plus-steps, and the periodic
save callback. Made-up inputs only. Run from this folder:
/opt/homebrew/bin/python3.11 -m unittest test_train_run"""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

import stopa_common as C
import stopa_measure as M

CFG = str(C.EXP / "config-train.yaml")


def quiet(fn, *a):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        rc = fn(*a)
    return rc, out.getvalue()


class TestValue(unittest.TestCase):
    def test_config_value_and_format(self):
        cfg = {"a": {"b": 3, "c": [1, "x"], "d": True, "e": None}}
        self.assertEqual(M.config_value(cfg, "a.b"), 3)
        self.assertEqual(M.format_value(M.config_value(cfg, "a.c")), "1,x")
        self.assertEqual(M.format_value(True), "true")
        with self.assertRaises(KeyError):
            M.config_value(cfg, "a")
        with self.assertRaises(KeyError):
            M.config_value(cfg, "a.z")
        with self.assertRaises(ValueError):
            M.format_value(None)

    def test_value_refuses_pending_unless_allowed(self):
        with self.assertRaises(SystemExit):     # the committed config still holds the owner's pending values
            quiet(M.main, ["value", "--config", CFG, "--key", "train.batch"])
        rc, out = quiet(M.main, ["value", "--config", CFG, "--key", "train.batch", "--allow-pending"])
        self.assertEqual((rc, out.strip()), (0, "12"))
        rc, out = quiet(M.main, ["value", "--config", CFG, "--key", "train.max_steps", "--allow-pending"])
        self.assertEqual(out.strip(), "pending")
        rc, out = quiet(M.main, ["value", "--config", CFG, "--key", "m0.conditions", "--allow-pending"])
        self.assertEqual(out.strip(), "intact,swapped,off,feats_zeroed,t1_zeroed")
        rc, out = quiet(M.main, ["value", "--config", CFG, "--key", "train.heldout_ids_file", "--path",
                                 "--allow-pending"])
        self.assertEqual(out.strip(), str(C.EXP / "results/train-split-h10/heldout_ids.txt"))

    def test_config_blocks(self):
        cfg = C.load_config(CFG, allow_pending=True)
        self.assertEqual(cfg["save"], {"every_steps": 160, "keep_last": 2})
        self.assertEqual(cfg["m0"]["bootstrap"], {"resamples": 10000, "seed": 20261207, "level": 0.95})
        self.assertEqual(cfg["m0"]["frames_per_episode"], {"h10": 8, "h20": 4})
        self.assertTrue(all(isinstance(c, str) for c in cfg["m0"]["conditions"]))
        self.assertIn("m0", cfg["schedule"]["budgets_min"])
        # values set before this build are unchanged
        self.assertEqual((cfg["train"]["learning_rate"], cfg["train"]["seed"], cfg["train"]["batch"]), (1e-4, 0, 12))
        self.assertEqual(cfg["machine"]["stop_hours"], 5)


class TestTiming(unittest.TestCase):
    FITS = {"runs": [{"run": "timed", "result": "FITS", "timed_median_s": 22.225},
                     {"run": "fit12", "result": "FITS"}, {"run": "bad", "result": "OOM"}]}

    def test_median_and_steps(self):
        self.assertEqual(M.timed_median(self.FITS, "timed"), 22.225)
        for r in ("fit12", "bad", "none"):
            with self.assertRaises(SystemExit):
                M.timed_median(self.FITS, r)
        self.assertEqual(M.steps_within(30, 22.225), int(1800 // 22.225))
        self.assertEqual(M.steps_within(59.3, 22.225), 160)

    def test_budget_plus_steps(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "fits.json"
            f.write_text(json.dumps(self.FITS))
            real = C.load_config
            C.load_config = lambda path=None, allow_pending=False: real(CFG, allow_pending=True)
            try:
                now = time.time()
                # m0 100 + reserve 30 + 100 steps at 22.225 s (37 min) = 167 min
                rc, _ = quiet(M.main, ["budget", "--step", "m0", "--plus-steps", "100", "--fits", str(f), "--run",
                                       "timed", "--stop-at", str(now + 170 * 60)])
                self.assertEqual(rc, 0)
                rc, _ = quiet(M.main, ["budget", "--step", "m0", "--plus-steps", "100", "--fits", str(f), "--run",
                                       "timed", "--stop-at", str(now + 160 * 60)])
                self.assertEqual(rc, 1)
                rc, _ = quiet(M.main, ["budget", "--step", "m0", "--step", "timed1", "--stop-at", str(now + 149 * 60)])
                self.assertEqual(rc, 1)     # 100 + 20 + 30 = 150
                with self.assertRaises(SystemExit):
                    quiet(M.main, ["budget", "--step", "m0", "--plus-steps", "5", "--stop-at", str(now)])
                f2 = Path(d) / "steps.txt"
                rc, out = quiet(M.main, ["steps-for", "--fits", str(f), "--run", "timed", "--minutes", "30"])
                self.assertEqual(int(out.strip()), 80)
            finally:
                C.load_config = real


class TestEvenPick(unittest.TestCase):
    def test_even_spacing_first_index(self):
        # index i -> episode "a" step i % 20 for even i, "b" step (i // 2) % 5 for odd i
        f = lambda i: ("a", (i // 2) % 20) if i % 2 == 0 else ("b", (i // 2) % 5)  # noqa: E731
        picks, seen = M.pick_even_indices(f, {"a", "b"}, 4, 200)
        self.assertEqual(seen, {"a": 20, "b": 5})
        # a: steps 0..19, positions round(linspace(0, 19, 4)) = 0, 6, 13, 19 -> first index 2 * step
        self.assertEqual(picks["a"], [0, 12, 26, 38])
        # b: steps 0..4, positions 0, 1, 3, 4 -> first index 2 * step + 1
        self.assertEqual(picks["b"], [1, 3, 7, 9])

    def test_refuses_short(self):
        f = lambda i: ("a", i % 3)  # noqa: E731
        with self.assertRaises(RuntimeError):
            M.pick_even_indices(f, {"a"}, 4, 100)
        with self.assertRaises(RuntimeError):
            M.pick_even_indices(f, {"a", "never"}, 2, 100)


def fake_compare(a, b):
    return {"ok": a == b, "key_sets_differ": set(a) != set(b), "fields_differ": [k for k in a if a.get(k) != b.get(k)]}


class TestPosesAndKeys(unittest.TestCase):
    def test_poses_check(self):
        with tempfile.TemporaryDirectory() as d:
            exp, kept = Path(d) / "exp", Path(d) / "kept"
            (exp / "poses").mkdir(parents=True)
            kept.mkdir()
            for x in ("s_1", "s_2"):
                (exp / "poses" / f"{x}.json").write_text(json.dumps({"p": [1, 2], "x": x}))
                (kept / f"{x}.json").write_text(json.dumps({"p": [1, 2], "x": x}))
            self.assertTrue(M.poses_check(["s_1", "s_2"], exp, kept, fake_compare)["passed"])
            (kept / "s_2.json").write_text(json.dumps({"p": [1, 3], "x": "s_2"}))
            r = M.poses_check(["s_1", "s_2"], exp, kept, fake_compare)
            self.assertFalse(r["passed"])
            self.assertEqual(list(r["differ"]), ["s_2"])
            r = M.poses_check(["s_1", "s_3"], exp, kept, fake_compare)
            self.assertEqual((r["missing_exported"], r["missing_kept"], r["passed"]), (["s_3"], ["s_3"], False))
            self.assertFalse(M.poses_check([], exp, kept, fake_compare)["passed"])

    def test_poses_check_cli_uses_stopd_compare(self):
        with tempfile.TemporaryDirectory() as d:
            exp, kept = Path(d) / "exp", Path(d) / "kept"
            (exp / "poses").mkdir(parents=True)
            kept.mkdir()
            (exp / "poses" / "s_1.json").write_text(json.dumps({"pose": [0.5], "render_s": 1.0}))
            (kept / "s_1.json").write_text(json.dumps({"pose": [0.5], "render_s": 9.0}))   # an ignored field
            ids = Path(d) / "ids.txt"
            ids.write_text("s_1\n")
            rc, _ = quiet(M.main, ["poses-check", "--ids", str(ids), "--exported", str(exp), "--kept", str(kept),
                                   "--out", str(Path(d) / "r.json")])
            self.assertEqual(rc, 0)
            (kept / "s_1.json").write_text(json.dumps({"pose": [0.6], "render_s": 9.0}))
            rc, _ = quiet(M.main, ["poses-check", "--ids", str(ids), "--exported", str(exp), "--kept", str(kept),
                                   "--out", str(Path(d) / "r2.json")])
            self.assertEqual(rc, 5)

    def test_keys_check(self):
        with tempfile.TemporaryDirectory() as d:
            meta = Path(d) / "meta"
            meta.mkdir()
            rows = [{"episode_index": i, "scene": "0001_111111", "trajectory": t, "length": 10}
                    for i, t in enumerate((5, 6, 7))]
            (meta / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            ok = M.keys_check(meta, ["0001_111111_5", "0001_111111_6", "0001_111111_7"])
            self.assertTrue(ok["passed"])
            bad = M.keys_check(meta, ["0001_111111_5", "0001_111111_6", "0001_111111_8"])
            self.assertEqual((bad["missing"], bad["extra"], bad["passed"]), (["0001_111111_8"], ["0001_111111_7"], False))


def losses(v=0.0):
    return {k: {"abs_diff": v, "rel_diff": v} for k in M.LOSS_KEYS}


def block(v=0.0):
    return {"action_pred": {"max_abs_diff": v}, "video_pred": {"max_abs_diff": v}}


def good_inputs():
    zi = {"live_audio": True, "live_lora": True, "action_block_error": None,
          "loss_compare": {"compare": {"keys": {"loss": {"max_abs_diff": 1e-4}}}},
          "action_block_compare": {"compare": {"keys": {"action_pred": {"max_abs_diff": 0.02}}}}}
    diag = {"bfloat16": {"audio_only_with_audio": {"losses": losses(), "action_block": block()},
                         "audio_only_no_audio_context": {"losses": losses(), "action_block": block()}}}
    fu = {"c_lora_only_fp32": {"losses": {"loss": {"abs_diff": 0.0, "rel_diff": 0.0},
                                          "action_loss": {"abs_diff": 7.45e-9, "rel_diff": 7.2e-8},
                                          "dynamics_loss": {"abs_diff": 0.0, "rel_diff": 0.0}},
                               "action_block": {"error": "action block not available"}},
          "c_released_fp32_repeat": {"losses": losses()}}
    return zi, diag, fu


class TestZeroinitRule(unittest.TestCase):
    def test_pass(self):
        r = M.zeroinit_amended(*good_inputs(), 1e-6)
        self.assertTrue(r["pass"], r)
        self.assertEqual(r["part3_bf16_whole_change_reported"]["loss_max_abs_diff"], {"loss": 1e-4})

    def test_fp32_tolerance(self):
        self.assertFalse(M.zeroinit_amended(*good_inputs(), 1e-8)["pass"])

    def test_part1_fails(self):
        zi, diag, fu = good_inputs()
        diag["bfloat16"]["audio_only_with_audio"]["losses"]["action_loss"]["abs_diff"] = 1e-7
        self.assertFalse(M.zeroinit_amended(zi, diag, fu, 1e-6)["pass"])
        zi, diag, fu = good_inputs()
        diag["bfloat16"]["audio_only_no_audio_context"]["action_block"] = {"error": "action block not available"}
        self.assertFalse(M.zeroinit_amended(zi, diag, fu, 1e-6)["pass"])
        zi, diag, fu = good_inputs()
        del diag["bfloat16"]["audio_only_with_audio"]
        self.assertFalse(M.zeroinit_amended(zi, diag, fu, 1e-6)["pass"])

    def test_missing_parts_fail(self):
        zi, diag, fu = good_inputs()
        self.assertFalse(M.zeroinit_amended(zi, diag, {"c_error": "boom"}, 1e-6)["pass"])
        self.assertFalse(M.zeroinit_amended(zi, {"bfloat16": {"error": "x"}}, fu, 1e-6)["pass"])
        zi["live_lora"] = False
        self.assertFalse(M.zeroinit_amended(zi, diag, fu, 1e-6)["pass"])

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            for name, obj in zip(("zeroinit.json", "diag.json", "diag_followup.json"), good_inputs()):
                (Path(d) / name).write_text(json.dumps(obj))
            rc, _ = quiet(M.main, ["zeroinit-rule", "--zeroinit-dir", d, "--fp32-rel-tol", "1e-6", "--out",
                                   str(Path(d) / "rule.json")])
            self.assertEqual(rc, 0)
            rc, _ = quiet(M.main, ["zeroinit-rule", "--zeroinit-dir", d, "--fp32-rel-tol", "1e-9", "--out",
                                   str(Path(d) / "rule2.json")])
            self.assertEqual(rc, 2)
            with self.assertRaises(SystemExit):
                quiet(M.main, ["zeroinit-rule", "--zeroinit-dir", d, "--fp32-rel-tol", "pending", "--out",
                               str(Path(d) / "rule3.json")])


class TestOverfitExitAndPick(unittest.TestCase):
    def test_parser(self):
        p = M.build_parser()
        a = p.parse_args(["losses", "--wnm3d-root", "w", "--dry-run-log", "d", "--out", "o", "--pick", "even",
                          "--overfit-outcome", "--overfit-exit"])
        self.assertEqual((a.pick, a.overfit_exit), ("even", True))
        self.assertEqual(p.parse_args(["losses", "--wnm3d-root", "w", "--dry-run-log", "d", "--out", "o"]).pick,
                         "first")
        with self.assertRaises(SystemExit):
            with contextlib.redirect_stderr(io.StringIO()):
                p.parse_args(["losses", "--wnm3d-root", "w", "--dry-run-log", "d", "--out", "o", "--pick", "1"])


class TestSaveCallback(unittest.TestCase):
    def test_periodic_save_and_prune(self):
        import torch
        import stopa_runtime as R
        from types import SimpleNamespace
        model = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.Linear(2, 1))
        model[0].weight.requires_grad_(False)
        model[0].bias.requires_grad_(False)
        with tempfile.TemporaryDirectory() as d:
            cb = R.make_save_callback(model, every=2, keep=2)
            for step in range(1, 8):
                cb.on_step_end(SimpleNamespace(output_dir=d), SimpleNamespace(global_step=step), SimpleNamespace())
            names = sorted(p.name for p in (Path(d) / "stopa_saves").glob("*.safetensors"))
            self.assertEqual(names, ["step-4.safetensors", "step-6.safetensors"])
            from safetensors.torch import load_file
            sd = load_file(str(Path(d) / "stopa_saves" / "step-6.safetensors"))
            self.assertEqual(sorted(sd), ["1.bias", "1.weight"])     # only requires_grad parameters
            self.assertTrue(torch.equal(sd["1.weight"], model[1].weight.detach()))
            recs = [json.loads(l) for l in (Path(d) / "stopa_saves" / "saves.jsonl").read_text().splitlines()]
            self.assertEqual([r["step"] for r in recs], [2, 4, 6])
            self.assertEqual(recs[1]["deleted"], [])
            self.assertEqual(recs[2]["deleted"], ["step-2.safetensors"])
            self.assertFalse(list((Path(d) / "stopa_saves").glob("*.tmp")))
        with self.assertRaises(ValueError):
            R.make_save_callback(model, every=0, keep=2)


if __name__ == "__main__":
    unittest.main()
