"""Tests of the training run's pieces in stopa_measure.py and stopa_runtime.py (RUN-train.md): value (on temporary
configs, every owner value set or every one pending; never the committed file's current values), steps-for, ids-check,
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


def set_config(d, split="h20", **values) -> str:
    """A temporary config-train.yaml with every owner value set (or the ones given; test_train_model's helper puts
    the rest back to pending), so no test depends on what the committed file holds."""
    from test_train_model import pending_train_config
    full = {"split": split, "episodes_file": '"split"', "mode": "as_they_come", "max_steps": 1000, "stop_hours": 12}
    full.update(values)
    return str(pending_train_config(Path(d), **full))


def pending_config(d) -> str:
    from test_train_model import pending_train_config
    return str(pending_train_config(Path(d)))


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
        with tempfile.TemporaryDirectory() as d:
            pend = pending_config(d)            # every owner value back to pending
            with self.assertRaises(SystemExit):
                quiet(M.main, ["value", "--config", pend, "--key", "train.batch"])
            rc, out = quiet(M.main, ["value", "--config", pend, "--key", "train.batch", "--allow-pending"])
            self.assertEqual((rc, out.strip()), (0, "12"))
            for k in ("train.max_steps", "machine.stop_hours", "train.heldout_share", "m0.frames_per_episode"):
                rc, out = quiet(M.main, ["value", "--config", pend, "--key", k, "--allow-pending"])
                self.assertEqual(out.strip(), "pending", k)      # unset or unresolved values read "pending"
            rc, out = quiet(M.main, ["value", "--config", pend, "--key", "train.heldout_ids_file", "--path",
                                     "--allow-pending"])
            self.assertEqual(out.strip(), "pending")
            rc, out = quiet(M.main, ["value", "--config", pend, "--key", "m0.conditions", "--allow-pending"])
            self.assertEqual(out.strip(), "intact,swapped,off,feats_zeroed,t1_zeroed")

    def test_value_on_a_set_config(self):
        with tempfile.TemporaryDirectory() as d:
            for split, fpe, share in (("h10", "8", "0.1"), ("h20", "4", "0.2")):
                cfg = set_config(d, split=split)
                get = lambda *k: quiet(M.main, ["value", "--config", cfg, "--key", *k])[1].strip()  # noqa: E731
                self.assertEqual(get("m0.frames_per_episode"), fpe)
                self.assertEqual(get("train.heldout_share"), share)
                self.assertEqual(get("train.heldout_ids_file", "--path"),
                                 str(C.EXP / f"results/train-split-v2-{split}/heldout_ids.txt"))
                self.assertEqual(get("overfit.episodes_file", "--path"),
                                 str(C.EXP / f"results/train-split-v2-{split}/overfit_ids.txt"))
                self.assertEqual(len(get("overfit.episodes_sha256")), 64)
                self.assertEqual(get("machine.stop_hours"), "12")
                self.assertEqual(get("train.max_steps"), "1000")

    def test_config_blocks(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = C.load_config(set_config(d, split="h10"))
        self.assertEqual(cfg["save"], {"every_steps": 160, "keep_last": 2})
        self.assertEqual(cfg["m0"]["bootstrap"], {"resamples": 10000, "seed": 20261207, "level": 0.95})
        self.assertEqual(cfg["m0"]["frames_per_episode"], 8)
        self.assertEqual(set(cfg["splits"]), {"h10", "h20"})
        self.assertEqual({k: cfg["splits"][k]["m0_frames_per_episode"] for k in cfg["splits"]}, {"h10": 8, "h20": 4})
        self.assertTrue(all(isinstance(c, str) for c in cfg["m0"]["conditions"]))
        self.assertIn("m0", cfg["schedule"]["budgets_min"])
        # values set before this build are unchanged
        self.assertEqual((cfg["train"]["learning_rate"], cfg["train"]["seed"], cfg["train"]["batch"]), (1e-4, 0, 12))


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
            cfg = set_config(d)
            sch = C.load_config(cfg)["schedule"]
            m0, t1, res = sch["budgets_min"]["m0"], sch["budgets_min"]["timed1"], sch["reserve_min"]
            need = m0 + res + 100 * 22.225 / 60          # m0 + reserve + 100 steps at 22.225 s
            now = time.time()
            b = ["budget", "--config", cfg, "--step", "m0"]
            rc, _ = quiet(M.main, b + ["--plus-steps", "100", "--fits", str(f), "--run", "timed",
                                       "--stop-at", str(now + (need + 3) * 60)])
            self.assertEqual(rc, 0)
            rc, _ = quiet(M.main, b + ["--plus-steps", "100", "--fits", str(f), "--run", "timed",
                                       "--stop-at", str(now + (need - 3) * 60)])
            self.assertEqual(rc, 1)
            rc, _ = quiet(M.main, b + ["--step", "timed1", "--stop-at", str(now + (m0 + t1 + res - 1) * 60)])
            self.assertEqual(rc, 1)
            rc, _ = quiet(M.main, b + ["--step", "timed1", "--stop-at", str(now + (m0 + t1 + res + 1) * 60)])
            self.assertEqual(rc, 0)
            with self.assertRaises(SystemExit):
                quiet(M.main, b + ["--plus-steps", "5", "--stop-at", str(now)])
            rc, out = quiet(M.main, ["steps-for", "--fits", str(f), "--run", "timed", "--minutes", "30"])
            self.assertEqual(int(out.strip()), 80)


class TestIdsCheck(unittest.TestCase):
    def test_ids_check(self):
        with tempfile.TemporaryDirectory() as d:
            ids = Path(d) / "ids.txt"
            ids.write_text("a\nb\nc\n")
            sha = C.sha256_file(ids)
            out = Path(d) / "o.json"
            counts = Path(d) / "counts.json"
            for n, avail, rec_sha, want in ((3, 3, sha, 0), (3, 3, None, 0), (4, 3, sha, 8), (3, 4, sha, 8),
                                            (3, 3, "0" * 64, 8)):
                pool = {"available": {"episodes": avail}}
                if rec_sha:
                    pool["available_ids_sha256"] = rec_sha
                counts.write_text(json.dumps({"pool": pool}))
                rc, _ = quiet(M.main, ["ids-check", "--ids", str(ids), "--counts", str(counts), "--n", str(n),
                                       "--out", str(out)])
                self.assertEqual(rc, want, (n, avail, rec_sha))
            ids.write_text("a\na\nc\n")
            counts.write_text(json.dumps({"pool": {"available": {"episodes": 3}}}))
            rc, _ = quiet(M.main, ["ids-check", "--ids", str(ids), "--counts", str(counts), "--n", "3", "--out",
                                   str(out)])
            self.assertEqual(rc, 8)

    def test_committed_inputs_hold_462(self):
        # the committed record behind vars.sh N_IDS (the id list itself is local; checked on the machine)
        counts = json.loads((C.EXP / "results/train-inputs-v2/counts.json").read_text())
        self.assertEqual(counts["pool"]["available"]["episodes"], 462)
        vars_sh = (Path(__file__).parent / "train_blocks/vars.sh").read_text()
        self.assertIn("N_IDS=462 ", vars_sh)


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

    def test_only_the_travel_angle_may_differ_and_only_in_its_last_digits(self):
        import copy
        from stopd_audio import compare_pose_files
        kept = {"n_poses": 2, "frames": [{"gs_eye": [1.0, 2.0], "heading_vs_travel_deg": 5.0}, {"gs_eye": [1.5, 2.0], "heading_vs_travel_deg": None}],
                "heading_gate": {"n_gated": 1, "max_angle_deg": 5.0, "ok": True}}

        def ok(change) -> bool:
            new = copy.deepcopy(kept)
            change(new)
            return compare_pose_files(new, kept)["ok"]
        first, last, gate = (lambda p: p["frames"][0]), (lambda p: p["frames"][1]), (lambda p: p["heading_gate"])
        self.assertTrue(ok(lambda p: None))
        self.assertTrue(ok(lambda p: (first(p).update(heading_vs_travel_deg=5.000001), gate(p).update(max_angle_deg=5.000001))))
        for change in (lambda p: first(p).update(heading_vs_travel_deg=5.0001), lambda p: gate(p).update(max_angle_deg=5.0001),
                       lambda p: first(p).update(heading_vs_travel_deg=None), lambda p: last(p).update(heading_vs_travel_deg=0.0),
                       lambda p: first(p).update(heading_vs_travel_deg=float("nan")), lambda p: last(p).pop("heading_vs_travel_deg"),
                       lambda p: first(p).update(gs_eye=[1.0 + 1e-15, 2.0]), lambda p: gate(p).update(ok=False),
                       lambda p: gate(p).update(n_gated=2), lambda p: p["frames"].pop(), lambda p: p.update(heading_gate=None), lambda p: p.update(heading_gate=[gate(p)]),
                       lambda p: (first(p).update(heading_vs_travel_deg=5.000001), last(p).update(gs_eye=[1.5, 2.0 + 1e-12]))):
            self.assertFalse(ok(change))

    def test_the_report_counts_the_travel_angles(self):
        from stopd_audio import compare_pose_files
        with tempfile.TemporaryDirectory() as d:
            exp, kept = Path(d) / "exp", Path(d) / "kept"
            (exp / "poses").mkdir(parents=True)
            kept.mkdir()
            for x, angle in (("s_1", 5.0), ("s_2", 5.000001)):
                (exp / "poses" / f"{x}.json").write_text(json.dumps({"frames": [{"heading_vs_travel_deg": angle}]}))
                (kept / f"{x}.json").write_text(json.dumps({"frames": [{"heading_vs_travel_deg": 5.0}]}))
            r = M.poses_check(["s_1", "s_2"], exp, kept, compare_pose_files)
            self.assertTrue(r["passed"])
            self.assertEqual(r["travel_angles_within_the_limit"]["frames"]["files"], 1)
            self.assertAlmostEqual(r["travel_angles_within_the_limit"]["frames"]["largest_deg"], 1e-6, places=9)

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
