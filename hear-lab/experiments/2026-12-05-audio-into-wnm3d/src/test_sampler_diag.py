"""Tests of the sampler diagnostic (PLAN amendment 2026-12-23): the three samplers and the check that a run used one
(Arms), the reading rules on made-up blocks (Reader), the measurement's input checks (Measure), the server switch and the
machine scripts (Sheets). Run from this folder: /opt/homebrew/bin/python3.11 -m unittest test_sampler_diag"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import sampler_arms as SA
import sampler_read as R

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
CFG = SA.load(EXP / "config-sampler-diag.yaml")
MASK = [True, True, False, False, True, False, False, True, False, False, True, False, True, False, True, True]
LINE = ("WNM-3D full inference: video=(1, 9) action=(1, 32) steps={0}/{1} model_forwards={2} model_forwards_per_rank={2} "
        "cfg={3} dit_cache={4} time=1.0s\n")


def head(a: dict, **change) -> SimpleNamespace:
    h = dict(num_inference_steps=a["steps"], enable_dit_cache=a["cache"], enable_cfg=a["guidance"],
             cfg_scale=a["guidance_scale"], dit_step_mask=MASK[:a["steps"]], dynamic_cache_schedule=False)
    return SimpleNamespace(**dict(h, **change))


class Arms(unittest.TestCase):
    def test_the_three_samplers(self):
        lines = {n: SA.expected(SA.arm(CFG, n)) for n in CFG["samplers"]}
        self.assertEqual(lines, {"S0": ("4", "4", "4", "off", "off"), "S1": ("8", "16", "8", "off", "on"),
                                 "S2": ("8", "16", "16", "on(scale=5)", "on")})
        self.assertEqual(SA.env(SA.arm(CFG, "S1")), {"NUM_INFERENCE_STEPS": "16", "ENABLE_DIT_CACHE": "true",
                                                     "ENABLE_CFG": "false", "CFG_SCALE": "5.0", "DYNAMIC_CACHE_SCHEDULE": "false"})
        with self.assertRaises(SystemExit):
            SA.arm(CFG, "S3")

    def test_the_head_must_hold_the_sampler(self):
        for n in CFG["samplers"]:
            a = SA.arm(CFG, n)
            self.assertEqual(SA.check_head(head(a), a), a)
            for change in ({"num_inference_steps": 5}, {"enable_cfg": not a["guidance"]}, {"cfg_scale": 3.0},
                           {"dynamic_cache_schedule": True}):
                with self.assertRaises(RuntimeError, msg=str(change)):
                    SA.check_head(head(a, **change), a)

    def test_the_log_must_show_only_the_sampler(self):
        for n in CFG["samplers"]:
            a, text = SA.arm(CFG, n), LINE.format(*SA.expected(SA.arm(CFG, n)))
            self.assertTrue(SA.check_log("x\n" + text * 3, a, 3)["passed"])
            other = LINE.format(*SA.expected(SA.arm(CFG, "S0" if n != "S0" else "S2")))
            for bad, k in ((text * 2 + other, 3), (text * 3, 4), ("", None), (text + SA.ANY + "cut", None)):
                self.assertFalse(SA.check_log(bad, a, k)["passed"])


def rows(n=40, seed=0, wrong=0.0, near=0, swap_shift=0.02, digest="d"):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        ref = np.stack([np.full(8, 0.14), np.zeros(8), np.full(8, 0.12 if i % 2 else -0.12)], 1)
        for c in ("intact", "swapped"):
            act = ref + np.array([0.0, 0.0, wrong + (swap_shift if c == "swapped" else 0.0)]) + 1e-4 * rng.normal(size=ref.shape)
            if c == "intact" and i < near:
                act = act * 0.05
            out.append({"episode": f"{i % 8:04d}_{i % 8}_{i}", "step": i, "index": i, "set": "decision", "condition": c,
                        "actions": act.tolist(), "ref_actions": ref.tolist(), "net_dyaw_rad": float(act[:, 2].sum()),
                        "ref_net_dyaw_rad": float(ref[:, 2].sum()), "input_sha256": f"{digest}{i}"})
    return out


def small(n=40, near_n=2) -> dict:
    c = copy.deepcopy(CFG)
    c["part_a"]["n_samples"] = n
    c["part_a"]["bars"]["near_zero_n"] = near_n
    c["part_a"]["bootstrap"]["resamples"] = 300
    return c


def put(root: Path, name: str, rs: list, cfg: dict, line_of: str = None, summary: dict = None) -> None:
    a = SA.arm(cfg, name)
    (root / name).mkdir(parents=True)
    (root / name / "actions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs), encoding="utf-8")
    (root / name / "actions_summary.json").write_text(json.dumps({"sampler": summary or a}), encoding="utf-8")
    (root / f"{name}.log").write_text(LINE.format(*SA.expected(SA.arm(cfg, line_of or name))) * len(rs), encoding="utf-8")


def steps_of(rs: list) -> list:
    return [{"episode": r["episode"], "step": r["step"], "set": "decision", "azimuth_deg": 40.0 if r["index"] % 2 else -40.0,
             "net_yaw_block1_deg": 50.0 if r["index"] % 2 else -50.0} for r in rs if r["condition"] == "intact"]


class Reader(unittest.TestCase):
    def read(self, s0=None, s1=None, s2=None, saved=None, skip=(), **kw):
        cfg, saved = small(), saved or rows()
        root = Path(tempfile.mkdtemp())
        for n, rs in (("S0", s0), ("S1", s1), ("S2", s2)):
            if n not in skip:
                put(root, n, rs or rows(seed=1), cfg, **kw.get(n, {}))
        ref = {(r["episode"], r["step"], r["condition"]): r for r in saved}
        return R.part_a(cfg, root, ref, steps_of(saved))

    def test_every_row_of_the_outcome_table(self):
        bad = rows(seed=1, wrong=0.1)
        for s1, s2, want in ((None, None, "S2"), (bad, None, "S2"), (None, bad, "S1"), (bad, bad, "S0")):
            rep = self.read(s1=s1, s2=s2)
            self.assertTrue(rep["S0"]["reproduced"], rep["S0"])
            self.assertEqual((rep["sampler"], rep["reads"]), (want, R.READS[want]))
            self.assertEqual((rep["S1"]["breaks"], rep["S2"]["breaks"]), (s1 is not None, s2 is not None))
        self.assertIn("intact_against_swapped_not_used_for_the_choice", rep["S2"])

    def test_near_zero_chunks_alone_break_an_arm(self):
        rep = self.read(s2=rows(seed=1, near=2))["S2"]
        self.assertTrue(rep["breaks_by_near_zero"] and rep["breaks"])
        self.assertFalse(self.read(s2=rows(seed=1, near=1))["S2"]["breaks_by_near_zero"])

    def test_a_better_or_barely_worse_arm_does_not_break(self):
        worse = rows(seed=1, wrong=0.1)
        a0 = [r for r in worse if r["condition"] == "intact"]
        same = [r for r in rows(seed=1) if r["condition"] == "intact"]
        self.assertFalse(R.breaks(same, a0, small())["breaks_by_error"])
        near = [r for r in rows(seed=1, wrong=0.004) if r["condition"] == "intact"]
        got = R.breaks(near, same, small())
        self.assertGreater(got["error_minus_s0"]["lo"], 0)
        self.assertLess(got["error_minus_s0"]["mean"], small()["part_a"]["bars"]["error_above_a0_min"])
        self.assertFalse(got["breaks"])

    def test_a_missed_reproduction_reads_nothing_else(self):
        moved = rows()
        moved[0] = dict(moved[0], index=999)
        teacher = rows()
        teacher[0] = dict(teacher[0], ref_actions=(np.array(teacher[0]["ref_actions"]) + 0.1).tolist())
        for kw in (dict(s0=rows(seed=1, wrong=0.03)), dict(s0=moved), dict(s0=teacher), dict(skip=("S0",)),
                   dict(S0=dict(line_of="S2")), dict(S0=dict(summary={"name": "S0"}))):
            rep = self.read(**kw)
            self.assertFalse(rep["S0"]["reproduced"])
            self.assertTrue(rep["S0"]["reasons"])
            self.assertNotIn("S1", rep)
            self.assertNotIn("S2", rep)
            self.assertEqual((rep["sampler"], rep["reads"]), (None, "part A is not readable"))

    def test_the_exchanged_samples_count_in_the_reproduction(self):
        zero = [dict(r, actions=np.zeros((8, 3)).tolist()) if r["condition"] == "swapped" else r for r in rows(seed=1)]
        rep = self.read(s0=zero)["S0"]
        self.assertFalse(rep["reproduced"])
        self.assertLess(rep["difference_from_saved_mean_by_condition"]["intact"], 0.014)

    def test_a_prediction_that_is_not_a_number_is_never_read(self):
        for value in (float("nan"), float("inf")):
            for cond in ("intact", "swapped"):
                bad = rows(seed=1)
                r = next(r for r in bad if r["condition"] == cond)
                r["actions"][3][1] = value
                rep = self.read(s0=bad)
                self.assertFalse(rep["S0"]["reproduced"])
                self.assertIn("1 of S0's 80 predictions are not finite", rep["S0"]["reasons"][0])
                self.assertEqual((rep["sampler"], rep["reads"]), (None, "part A is not readable"))
                rep = self.read(s2=bad)
                self.assertFalse(rep["S2"]["read"])
                self.assertIsNone(rep["sampler"])
                rep = self.read(s1=bad)
                self.assertFalse(rep["S1"]["read"])
                self.assertEqual(rep["sampler"], "S2")

    def test_a_cut_short_or_skipped_s0_is_not_readable(self):
        self.assertIn("missing or incomplete", self.read(s0=rows(seed=1)[:-3])["S0"]["reasons"][0])
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "S0_SKIPPED").touch()
            rep = R.part_a(small(), Path(d) / "actions", {}, [])
            self.assertIn("skipped", rep["S0"]["reasons"][0])
            self.assertEqual(rep["reads"], "part A is not readable")

    def test_an_arm_with_another_sampler_or_input_is_not_read(self):
        for kw in (dict(S2=dict(line_of="S1")), dict(s2=rows(seed=1, digest="other")), dict(skip=("S2",)),
                   dict(s2=rows(seed=1)[:-1])):
            rep = self.read(**kw)
            self.assertFalse(rep["S2"]["read"])
            self.assertNotIn("breaks", rep["S2"])
            self.assertIsNone(rep["sampler"])
        rep = self.read(s2=rows(seed=1, wrong=0.1), skip=("S1",))
        self.assertEqual((rep["sampler"], rep["reads"]), (None, "S2 breaks and S1 was not read"))
        rep = self.read(skip=("S1",))
        self.assertEqual(rep["sampler"], "S2")

    def test_the_committed_bars_are_the_amendments(self):
        text = (EXP / "PLAN.md").read_text(encoding="utf-8") if (EXP / "PLAN.md").exists() else ""
        b = CFG["part_a"]["bars"]
        self.assertEqual(b, {"reproduce_prediction_max": 0.014, "reproduce_error_max": 0.012, "error_above_a0_min": 0.025,
                             "near_zero_m": 0.15, "near_zero_n": 28})
        self.assertEqual(CFG["part_a"]["n_samples"], 544)
        for phrase in ("at most 0.014", "within 0.012", "at least 0.025", "at least 28 of 544", "under 0.15 m"):
            self.assertIn(phrase, text)


class Measure(unittest.TestCase):
    def test_a_named_sampler_sets_the_limits_before_anything_is_computed(self):
        from unittest import mock
        import stopa_measure as M
        a = SimpleNamespace(data_root=None, sampler="S1", sampler_config="c", index_mode="listed")
        with mock.patch.object(M, "Harness", return_value=SimpleNamespace(torch="torch")), mock.patch.object(SA, "load"), \
                mock.patch.object(SA, "arm"), mock.patch.object(SA, "env", return_value={}), \
                mock.patch.object(M, "server_compile_limits", side_effect=KeyError("called")) as f:
            with self.assertRaisesRegex(KeyError, "called"):
                M.cmd_actions(a)
        f.assert_called_once_with("torch")

    def test_the_servers_compile_limits(self):
        import types
        from unittest import mock
        import stopa_measure as M
        conf = types.SimpleNamespace(recompile_limit=8, cache_size_limit=8)
        torch = types.SimpleNamespace(_dynamo=types.SimpleNamespace(config=conf))

        def common(value):
            return types.SimpleNamespace(configure_torch_dynamo=lambda: conf.__dict__.update(recompile_limit=value, cache_size_limit=value))
        for value, ok in ((800, True), (8, False)):
            mods = {"scripts": types.ModuleType("scripts"), "scripts.inference": types.ModuleType("scripts.inference"),
                    "scripts.inference.wnm_3d_common": common(value)}
            with mock.patch.dict(sys.modules, mods):
                if ok:
                    self.assertEqual(M.server_compile_limits(torch), {"recompile_limit": 800, "cache_size_limit": 800})
                else:
                    with self.assertRaises(RuntimeError):
                        M.server_compile_limits(torch)

    def test_digest(self):
        import stopa_measure as M
        b = {"x": np.arange(4.0), "text": ["Go to the sound."], "o": object()}
        self.assertEqual(M.batch_digest(b), M.batch_digest(dict(b, o=object(), x=np.arange(4.0))))
        for k, v in (("x", np.arange(4.0) + 1e-9), ("x", np.arange(4.0).reshape(2, 2)), ("text", ["Go."])):
            self.assertNotEqual(M.batch_digest(b), M.batch_digest(dict(b, **{k: v})))

    def test_reference_rows(self):
        import stopa_measure as M
        with tempfile.TemporaryDirectory() as d:
            p, rs = Path(d) / "actions.jsonl", rows(4)
            p.write_text("".join(json.dumps(r) + "\n" for r in rs), encoding="utf-8")
            wanted = [(r["episode"], r["step"]) for r in rs if r["condition"] == "intact"]
            idx = {k: n for n, k in enumerate(wanted)}
            got = M.read_reference(p, "decision", wanted, idx, ["intact", "swapped"])
            self.assertEqual(len(got), 8)
            with self.assertRaises(SystemExit):
                M.read_reference(p, "decision", wanted, {k: n + 1 for k, n in idx.items()}, ["intact"])
            with self.assertRaises(SystemExit):
                M.read_reference(p, "decision", wanted, idx, ["intact", "off"])
            r = rs[0]
            M.check_against_reference(r, np.array(r["ref_actions"]), r["input_sha256"])
            M.check_against_reference({k: v for k, v in r.items() if k != "input_sha256"}, np.array(r["ref_actions"]), "any")
            for ref, dig in ((np.array(r["ref_actions"]) + 1e-3, r["input_sha256"]), (np.array(r["ref_actions"]), "other")):
                with self.assertRaises(SystemExit):
                    M.check_against_reference(r, ref, dig)
            self.assertIsNone(M.reference_rng_states(p, 4))
            np.save(Path(d) / M.RNG_FILE, np.zeros((4, 3), dtype=np.uint8))
            self.assertEqual(M.reference_rng_states(p, 4).shape, (4, 3))
            with self.assertRaises(SystemExit):
                M.reference_rng_states(p, 5)


@unittest.skipUnless((EXP.parent / "2026-11-21-rung1-wnm3d-baseline/config.yaml").exists(), "needs Step 1's folder")
class Server(unittest.TestCase):
    BASE = EXP.parent / "2026-11-21-rung1-wnm3d-baseline/config.yaml"

    def emit(self, config, what):
        build = self.BASE.parent / "src/build_commands.py"
        r = subprocess.run([R.sys.executable, str(build), "--config", str(config), "--emit", what], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout.split("\0")

    def test_only_the_sampler_changes(self):
        import yaml
        base = yaml.safe_load(self.BASE.read_text(encoding="utf-8"))
        want = {"S0": {"num_inference_steps", "enable_dit_cache", "enable_cfg"}, "S1": {"enable_cfg"}, "S2": set()}
        for n in CFG["samplers"]:
            with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
                out = Path(d) / "c.yaml"
                self.assertEqual(SA.main(["step1-config", "--config", str(EXP / "config-sampler-diag.yaml"), "--arm", n,
                                          "--base", str(self.BASE), "--out", str(out)]), 0)
                got = yaml.safe_load(out.read_text(encoding="utf-8"))
                self.assertEqual({k for k in got["server"] if got["server"][k] != base["server"][k]}, want[n])
                self.assertEqual({k: v for k, v in got.items() if k != "server"}, {k: v for k, v in base.items() if k != "server"})
                a, b = self.emit(out, "server"), self.emit(self.BASE, "server")
                self.assertEqual(a == b, n == "S2")
                self.assertEqual("--disable-cfg" in a, n != "S2")
                self.assertEqual("--disable-dit-cache" in a, n == "S0")
                self.assertEqual(a[a.index("--num-inference-steps") + 1], str(CFG["samplers"][n]["steps"]))
                self.assertEqual(self.emit(out, "client-banner") if n == "S2" else None, self.emit(self.BASE, "client-banner") if n == "S2" else None)

    def test_the_launcher_refuses_a_half_given_or_unknown_sampler(self):
        with tempfile.TemporaryDirectory() as d:
            ids = Path(d) / "ids.txt"
            ids.write_text("a\n", encoding="utf-8")
            base = ["bash", "stope_run.sh", "--run-root", d, "--ids", str(ids), "--repo-commit", "c", "--config",
                    str(EXP / "config-eval-fs1.yaml")]
            aud = ["--scenes-root", "S", "--rlr-root", "R", "--hrtf", "H", "--sound", "W", "--e1-model-dir", "M", "--gain-file", "G"]
            sc = ["--sampler-config", str(EXP / "config-sampler-diag.yaml")]
            for extra, text in ((["--variant", "T", *aud, "--sampler", "S1"], "go together"), (["--variant", "T", *aud, *sc], "go together"),
                                (["--variant", "Z0", *aud, *sc, "--sampler", "S1"], "--sampler is for T"),
                                (["--variant", "T", *aud, *sc, "--sampler", "S9"], "must be S0, S1 or S2")):
                r = subprocess.run(base + extra, cwd=HERE, capture_output=True, text=True)
                self.assertEqual(r.returncode, 1)
                self.assertIn(text, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
