from __future__ import annotations

import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import stopa_measure as SM
import targeted_read as T

TGB = HERE / "targeted_blocks"
TRB = HERE / "train_blocks"
EXP = HERE.parent
BOOT = {"resamples": 2000, "level": 0.95, "seed": 20261207}
CONDS = ("intact", "swapped", "off", "feats_zeroed", "t1_zeroed")


def scenes_of(n_scenes: int, per: int) -> list:
    return [(f"{1000 + s:04d}_84{s:04d}", f"{1000 + s:04d}_84{s:04d}_{j}") for s in range(n_scenes) for j in range(per)]


def make_rows(diffs, set_name: str, n_scenes: int, start_index: int = 0, base: float = 0.01) -> tuple:
    eps = scenes_of(n_scenes, len(diffs) // n_scenes)
    rows, steps = [], []
    for k, (d, (sc, ep)) in enumerate(zip(diffs, eps)):
        i = start_index + k
        for c in CONDS:
            v = base + d if c == "intact" else base
            rows.append({"episode": ep, "index": i, "step": k, "set": set_name, "condition": c,
                         "loss": v, "action_loss": v, "dynamics_loss": base})
        steps.append({"episode": ep, "scene": sc, "step": k, "set": set_name, "azimuth_deg": 60.0 if k % 2 else -60.0,
                      "net_yaw_block1_deg": 20.0 if k % 2 else -20.0})
    return rows, steps


def both(dec_diffs, ctl_diffs, n_dec=9, n_ctl=3):
    r1, s1 = make_rows(dec_diffs, "decision", n_dec)
    r2, s2 = make_rows(ctl_diffs, "control", n_ctl, start_index=10000, base=0.02)
    s2 = [dict(s, episode=s["episode"] + "0") for s in s2]
    r2 = [dict(r, episode=r["episode"] + "0") for r in r2]
    return r1 + r2, s1 + s2


class TestRead(unittest.TestCase):
    def test_step_of_every_branch(self):
        ci = lambda lo, hi: {"lo": lo, "hi": hi, "mean": (lo + hi) / 2}
        self.assertEqual(T.step_of(ci(-1, 1), None, {}), 1)
        self.assertEqual(T.step_of(ci(0, 1), None, {}), 1)
        self.assertEqual(T.step_of(ci(-1, 0), None, {}), 1)
        self.assertEqual(T.step_of(ci(0.1, 1), None, {}), 2)
        self.assertEqual(T.step_of(ci(-2, -1), ci(-1, 0.5), {"a": -1.0}), 3)
        self.assertEqual(T.step_of(ci(-2, -1), ci(-1, 0.0), {"a": -1.0}), 3)
        self.assertEqual(T.step_of(ci(-2, -1), None, {"a": -1.0}), 3)
        self.assertEqual(T.step_of(ci(-2, -1), ci(-2, -0.5), {"a": -1.0, "b": 0.0}), 4)
        self.assertEqual(T.step_of(ci(-2, -1), ci(-2, -0.5), {"a": -1.0, "b": None}), 4)
        self.assertEqual(T.step_of(ci(-2, -1), ci(-2, -0.5), {"a": -1.0, "b": -0.1}), 5)
        self.assertEqual(set(T.LABELS), {1, 2, 3, 4, 5})

    def test_end_to_end_no_effect(self):
        rng = np.random.default_rng(0)
        d = list(rng.normal(0, 1e-3, 36))
        rows, steps = both(d, [0.0] * 6)
        res = T.analyse(rows, steps, BOOT)
        self.assertEqual(res["decision"]["intact_minus_swapped"]["step"], 1)
        self.assertEqual(res["decision"]["intact_minus_swapped"]["reading"], T.LABELS[1])

    def test_end_to_end_raises(self):
        rows, steps = both([0.002 + 1e-4 * k for k in range(36)], [0.0] * 6)
        self.assertEqual(T.analyse(rows, steps, BOOT)["decision"]["intact_minus_swapped"]["step"], 2)

    def test_end_to_end_one_sample(self):
        d = [0.001] * 8 + [-1.0]
        rows, steps = both(d, [0.0] * 6, n_dec=1)
        r = T.analyse(rows, steps, BOOT)["decision"]["intact_minus_swapped"]
        self.assertEqual(r["step"], 3)
        self.assertEqual(r["one_sample"]["diff"], -1.0)
        self.assertGreaterEqual(r["one_sample"]["interval_without"]["hi"], 0.0)
        self.assertAlmostEqual(r["largest_sample_share_of_sum"], -1.0 / (0.008 - 1.0))

    def test_end_to_end_uses_direction(self):
        d = [-0.002 - 1e-4 * (k % 5) for k in range(36)]
        rows, steps = both(d, [0.001, -0.001] * 3)
        res = T.analyse(rows, steps, BOOT)
        r = res["decision"]["intact_minus_swapped"]
        self.assertEqual(r["step"], 5)
        self.assertEqual(r["reading"], T.LABELS[5])
        self.assertEqual(r["n_scenes_below_0"], 9)
        self.assertEqual(r["share_negative"], 1.0)
        self.assertTrue(all(v < 0 for v in r["leave_one_scene_out_means"].values()))
        self.assertEqual(res["control"]["intact_minus_swapped"]["step"], 1)
        for c in ("off", "feats_zeroed", "t1_zeroed"):
            self.assertIn(f"intact_minus_{c}", res["decision"]["beside"])
        self.assertIsNotNone(res["decision"]["dynamics_intact_minus_swapped"])

    def test_influential_and_loso(self):
        self.assertEqual(T.influential([0.1, -3.0, -1.0], -1.3), 1)
        self.assertEqual(T.influential([0.1, 3.0, -1.0], 0.7), 1)
        self.assertEqual(T.influential([2.0, -3.0, 1.0], 0.0), 1)
        lo = T.loso_means(np.array([1.0, 2.0, 4.0]), ["a", "a", "b"])
        self.assertEqual(lo, {"a": 4.0, "b": 1.5})
        self.assertEqual(T.loso_means(np.array([1.0]), ["a"]), {"a": None})

    def test_interval_matches_train_m0(self):
        import train_m0 as M
        d = np.array([-1.0, 0.5, 0.25, -0.75])
        sc = ["a", "a", "b", "c"]
        self.assertEqual(T.interval(d, sc, BOOT), M.scene_bootstrap(d, sc, 2000, 0.95, 20261207))
        self.assertIsNone(T.interval([], [], BOOT))

    def test_refusals(self):
        rows, steps = both([0.0] * 9, [0.0] * 3)
        with self.assertRaises(ValueError):
            T.analyse(rows, steps[:-1], BOOT)
        bad = [dict(r) for r in rows]
        bad[0]["set"] = "control"
        with self.assertRaises(ValueError):
            T.analyse(bad, steps, BOOT)
        with self.assertRaises(ValueError):
            T.analyse([r for r in rows if r["set"] == "decision"], [s for s in steps if s["set"] == "decision"], BOOT)
        with self.assertRaises(ValueError):
            T.analyse([r for r in rows if not (r["index"] == 0 and r["condition"] == "off")], steps, BOOT)

    def test_the_two_gated_conditions_alone_are_read_only_when_named(self):
        rows, steps = both([-0.002 - 1e-4 * (k % 5) for k in range(36)], [0.001, -0.001] * 3)
        two = [r for r in rows if r["condition"] in ("intact", "swapped")]
        with self.assertRaises(ValueError):
            T.analyse(two, steps, BOOT)
        got, full = T.analyse(two, steps, BOOT, required=("intact", "swapped")), T.analyse(rows, steps, BOOT)
        for s in ("decision", "control"):
            self.assertEqual(got[s]["intact_minus_swapped"], full[s]["intact_minus_swapped"])
            self.assertEqual(got[s]["beside"], {})
        with self.assertRaises(ValueError):
            T.analyse([r for r in two if r["condition"] == "intact"], steps, BOOT, required=("intact", "swapped"))

    def alone(self, scenes, steps_each=4, diff=-0.002, other=()):
        """The gate's shape: one set, two conditions, no control."""
        rows, steps = [], []
        for s in range(scenes):
            for k in range(steps_each):
                ep, i = f"{s:04d}_840001_9{s:05d}", len(steps)
                steps.append({"episode": ep, "step": k, "set": "development"})
                for c in ("intact", "swapped", *other):
                    v = 0.01 + (diff - 1e-5 * (i % 5) if c == "intact" else 0.0)
                    rows.append({"episode": ep, "index": i, "step": k, "set": "development", "condition": c, "loss": v, "action_loss": v, "dynamics_loss": 1.0})
        return rows, steps

    def gate(self, rows, steps):
        """Through main and the committed config, as the machine calls it."""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for name, rr in (("l.jsonl", rows), ("s.jsonl", steps)):
                (d / name).write_text("".join(json.dumps(r) + "\n" for r in rr))
            with contextlib.redirect_stdout(io.StringIO()) as out:
                T.main(["--losses", str(d / "l.jsonl"), "--steps", str(d / "s.jsonl"), "--config", str(EXP / "config-side-gate.yaml"), "--out", str(d / "r.json"),
                        "--summary", str(d / "s.json")])
            self.assertNotIn("_84", (d / "s.json").read_text())
            return json.loads((d / "r.json").read_text()), out.getvalue()

    def test_the_gate_reads_one_set_without_a_control(self):
        r, out = self.gate(*self.alone(60))
        p = r["development"]["intact_minus_swapped"]
        self.assertEqual((p["step"], r["control_set"], r["development"]["beside"]), (5, None, {}))
        plan = re.sub(r"\s+", " ", (EXP / "PLAN.md").read_text(encoding="utf-8"))
        self.assertIn(p["reading"], plan)
        self.assertIn("development rooms that neither our run", out)
        self.assertNotIn("control:", out)
        self.assertNotIn("control set", r["rule"] + out)

    def test_only_reading_5_has_another_sentence(self):
        for d, step in ((0.0, 1), (0.002, 2)):
            rows, steps = self.alone(60, diff=d)
            if step == 1:
                for r in rows:
                    r["action_loss"] = 0.01 + (0.001 * (-1) ** int(r["episode"][:4]) if r["condition"] == "intact" else 0.0)
            p = self.gate(rows, steps)[0]["development"]["intact_minus_swapped"]
            self.assertEqual((p["step"], p["reading"]), (step, T.LABELS[step]))

    def test_below_205_steps_or_55_scenes_nothing_is_read(self):
        for scenes, each in ((54, 4), (60, 3)):
            r, out = self.gate(*self.alone(scenes, each))
            self.assertEqual(r["unreadable"], f"unreadable: {scenes * each} steps in {scenes} scenes, at least 205 in 55 are needed")
            self.assertNotIn("development", r)
            self.assertIn("unreadable", out)
        rows, steps = self.alone(55)
        self.assertNotIn("unreadable", self.gate(rows, steps)[0])

    def test_a_second_set_is_refused_where_no_control_is_configured(self):
        rows, steps = self.alone(60)
        for r in [r for r in rows if r["index"] == 0] + steps[:1]:
            r["set"] = "control"
        with self.assertRaises(ValueError):
            self.gate(rows, steps)

    def test_m0_beside(self):
        m0 = []
        for i, (ep, st, d) in enumerate([("0001_840001_1", 3, -0.5), ("0001_840001_2", 4, 0.25), ("0002_840002_1", 7, 0.0)]):
            for c in CONDS:
                v = 1.0 + d if c == "intact" else 1.0
                m0.append({"episode": ep, "index": 100 + i, "step": st, "condition": c, "loss": v, "action_loss": v,
                           "dynamics_loss": 1.0})
        beside = [{"episode": "0001_840001_1", "step": 3, "set": "decision"},
                  {"episode": "0001_840001_2", "step": 4, "set": "decision"},
                  {"episode": "0002_840002_1", "step": 7, "set": "control"}]
        out = T.m0_beside(m0, beside)
        self.assertEqual(out["decision"]["n_samples"], 2)
        self.assertAlmostEqual(out["decision"]["mean"], -0.125)
        self.assertEqual(out["decision"]["share_negative"], 0.5)
        self.assertEqual(out["control"]["mean"], 0.0)
        with self.assertRaises(ValueError):
            T.m0_beside(m0, beside + [{"episode": "0003_840003_1", "step": 1, "set": "control"}])

    def actions(self, steps, ref_sign=1.0, toward=(1.0, 0.5)):
        rows = []
        dec = [s for s in steps if s["set"] == "decision"]
        for n, s in enumerate(dec):
            side = 1.0 if s["azimuth_deg"] > 0 else -1.0
            ref = ref_sign * (0.3 if s["net_yaw_block1_deg"] > 0 else -0.3)
            for c, share in zip(("intact", "swapped"), toward):
                go = side if (n % 100) < share * 100 else -side
                rows.append({"episode": s["episode"], "step": s["step"], "index": n, "set": "decision", "condition": c,
                             "net_dyaw_rad": 0.2 * go, "ref_net_dyaw_rad": ref})
        return rows

    def test_secondary_readable(self):
        rows, steps = both([0.0] * 36, [0.0] * 6)
        acts = self.actions(steps, toward=(1.0, 0.0))
        res = T.analyse(rows, steps, BOOT, action_rows=acts, sign_check={"min_abs_yaw_deg": 5.0, "min_agreement": 0.95})
        sec = res["secondary"]
        self.assertTrue(sec["sign_check"]["readable"])
        self.assertEqual(sec["sign_check"]["n_eligible"], 36)
        self.assertEqual(sec["share_toward_source_intact"]["mean"], 1.0)
        self.assertEqual(sec["share_toward_source_exchanged"]["mean"], 0.0)
        self.assertEqual(sec["paired_difference_intact_minus_exchanged"]["mean"], 1.0)

    def test_secondary_not_readable(self):
        rows, steps = both([0.0] * 36, [0.0] * 6)
        acts = self.actions(steps, ref_sign=-1.0)
        sec = T.analyse(rows, steps, BOOT, action_rows=acts, sign_check={"min_abs_yaw_deg": 5.0, "min_agreement": 0.95})["secondary"]
        self.assertFalse(sec["sign_check"]["readable"])
        self.assertEqual(sec["sign_check"]["share"], 0.0)
        self.assertEqual(sec["reading"], T.NOT_READABLE)
        self.assertNotIn("share_toward_source_intact", sec)

    def test_secondary_sign_check_threshold_and_small_turns(self):
        steps = [{"episode": f"0001_840001_{k}", "step": k, "set": "decision", "azimuth_deg": 50.0,
                  "net_yaw_block1_deg": (2.0 if k < 10 else 30.0)} for k in range(30)]
        acts = []
        for k, s in enumerate(steps):
            ref = -0.1 if k < 10 else (0.1 if k != 29 else -0.1)
            for c in ("intact", "swapped"):
                acts.append({"episode": s["episode"], "step": k, "index": k, "set": "decision", "condition": c,
                             "net_dyaw_rad": 0.1, "ref_net_dyaw_rad": ref})
        sec = T.read_secondary(acts, steps, BOOT, 5.0, 0.95)
        self.assertEqual(sec["sign_check"]["n_eligible"], 20)
        self.assertEqual(sec["sign_check"]["n_agree"], 19)
        self.assertTrue(sec["sign_check"]["readable"])
        self.assertFalse(T.read_secondary(acts, steps, BOOT, 5.0, 0.96)["sign_check"]["readable"])
        bad = [dict(a) for a in acts]
        bad[1]["ref_net_dyaw_rad"] = 9.0
        with self.assertRaises(ValueError):
            T.read_secondary(bad, steps, BOOT, 5.0, 0.95)

    def test_strip_ids_and_lines(self):
        rows, steps = both([-0.002] * 36, [0.0] * 6)
        res = T.analyse(rows, steps, BOOT)
        s = T.strip_ids(res)
        text = json.dumps(s)
        self.assertNotIn("_84", text)
        self.assertIsInstance(s["decision"]["intact_minus_swapped"]["per_scene_mean"], list)
        self.assertNotIn("sample", s["decision"]["intact_minus_swapped"]["one_sample"])
        out = T.lines(res)
        self.assertTrue(any(T.LABELS[5] in l for l in out))
        self.assertTrue(any(l.startswith("[targeted] control:") for l in out))

    def test_main_writes_and_refuses_overwrite(self):
        rows, steps = both([-0.002] * 36, [0.0] * 6)
        cfg = (EXP / "config-targeted.yaml").read_text()
        cfg = re.sub(r"(?m)^(  secondary: ).*$", lambda m: m.group(1) + "false", cfg, count=1)
        cfg = re.sub(r"(?m)^(  stop_hours: ).*$", lambda m: m.group(1) + "6", cfg, count=1)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "c.yaml").write_text(cfg)
            for name, rr in (("l.jsonl", rows), ("s.jsonl", steps)):
                (d / name).write_text("".join(json.dumps(r) + "\n" for r in rr))
            argv = ["--losses", str(d / "l.jsonl"), "--steps", str(d / "s.jsonl"), "--config", str(d / "c.yaml"),
                    "--out", str(d / "read.json"), "--summary", str(d / "summary.json")]
            self.assertEqual(T.main(argv), 0)
            r = json.loads((d / "read.json").read_text())
            self.assertEqual(r["bootstrap"], {"resamples": 10000, "level": 0.95, "seed": 20261207})
            self.assertEqual(r["decision"]["intact_minus_swapped"]["step"], 5)
            self.assertNotIn("_84", (d / "summary.json").read_text())
            with self.assertRaises(SystemExit):
                T.main(argv)


class TestMeasureHelpers(unittest.TestCase):
    def test_read_steps_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s.jsonl"
            p.write_text('{"episode": "a_1", "step": 3, "set": "decision", "los": false}\n{"episode": "a_1", "step": 4, "set": "control"}\n')
            self.assertEqual(SM.read_steps_file(p), [{"episode": "a_1", "step": 3, "set": "decision"},
                                                     {"episode": "a_1", "step": 4, "set": "control"}])
            p.write_text('{"episode": "a_1", "step": 3, "set": "decision"}\n{"episode": "a_1", "step": 3, "set": "control"}\n')
            with self.assertRaises(ValueError):
                SM.read_steps_file(p)
            p.write_text('{"episode": "a_1", "step": 3}\n')
            with self.assertRaises(ValueError):
                SM.read_steps_file(p)
            p.write_text("")
            with self.assertRaises(ValueError):
                SM.read_steps_file(p)

    def test_listed_indices_first_index_and_refusal(self):
        table = [("a", 0), ("a", 1), ("b", 0), ("a", 1), ("b", 2)]
        f = lambda i: table[i]
        self.assertEqual(SM.listed_indices(f, len(table), [("a", 1), ("b", 2)]), {("a", 1): 1, ("b", 2): 4})
        with self.assertRaises(RuntimeError) as e:
            SM.listed_indices(f, len(table), [("a", 1), ("c", 0)])
        self.assertIn("1 listed steps", str(e.exception))
        with self.assertRaises(RuntimeError):
            SM.listed_indices(f, 3, [("b", 2)])

    def test_decode_nav_delta_inverts_the_encode_formula(self):
        norm = {"channel_order": ["dx_m", "dy_m", "dyaw_rad"], "normalization_mode": "q99",
                "q01": [-0.4, -0.6, -0.9], "q99": [0.6, 0.6, 0.8], "nav_action_scale": 4.0}
        delta = np.array([[0.1, -0.05, 0.12], [-0.02, 0.03, -0.2]])
        q01, q99 = np.array(norm["q01"]), np.array(norm["q99"])
        enc = 2 * ((delta * 4.0) - q01) / (q99 - q01) - 1
        pad = np.concatenate([enc, np.zeros((2, 29))], axis=1)
        np.testing.assert_allclose(SM.decode_nav_delta(pad, norm), delta, atol=1e-12)
        with self.assertRaises(ValueError):
            SM.decode_nav_delta(pad, dict(norm, channel_order=["dyaw_rad", "dx_m", "dy_m"]))
        with self.assertRaises(ValueError):
            SM.decode_nav_delta(pad, dict(norm, normalization_mode="mean_std"))

    def test_parser_new_arguments(self):
        p = SM.build_parser()
        base = ["--wnm3d-root", "w", "--dry-run-log", "d", "--out", "o"]
        a = p.parse_args(["losses", *base, "--pick", "listed", "--steps-file", "s", "--index-mode", "eval",
                          "--listed-transforms", "eval", "--metadata", "m"])
        self.assertEqual((a.pick, a.steps_file, a.index_mode, a.listed_transforms, a.metadata), ("listed", "s", "eval", "eval", "m"))
        a = p.parse_args(["losses", *base])
        self.assertEqual((a.pick, a.index_mode, a.listed_transforms, a.metadata), ("first", "eval", None, None))
        a = p.parse_args(["actions", *base, "--weights", "x", "--steps-file", "s", "--action-normalization", "n"])
        self.assertEqual((a.set, a.conditions), ("decision", "intact,swapped"))
        a = p.parse_args(["preflight", "--data-root", "r", "--ids-file", "h"])
        self.assertEqual(a.ids_file, "h")


def dry_cfg(root: Path, secondary: str = "true", hours: str = "6") -> Path:
    p = root / "config-targeted-set.yaml"
    text = (EXP / "config-targeted.yaml").read_text()
    text = re.sub(r"(?m)^(  secondary: ).*$", lambda m: m.group(1) + secondary, text, count=1)
    text = re.sub(r"(?m)^(  stop_hours: ).*$", lambda m: m.group(1) + hours, text, count=1)
    p.write_text(text, encoding="utf-8")
    return p


def dry_walk(root: Path, cfg, start=None) -> tuple:
    tr = root / "tr"
    tr.mkdir(parents=True, exist_ok=True)
    (tr / "dry_environ").write_bytes(b"CONTAINER_ID=123\0CONTAINER_API_KEY=not-a-key\0")
    (tr / "dry_hft").write_text("not-a-token")
    (tr / "UPLOAD_DONE").write_text("")
    (tr / "WEIGHTS_DONE").write_text("")
    env = dict(os.environ, TRAIN_DRY="1", TRAIN_DRY_ROOT=str(root), TRAIN_DRY_PY=sys.executable)
    env.pop("TRAIN_DRY_CFG", None)
    if cfg is not None:
        env["TARGETED_DRY_CFG"] = str(cfg)
    run = lambda args: subprocess.run(["bash"] + [str(x) for x in args], env=env, stdin=subprocess.DEVNULL,
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
    t = run([TRB / "timer.sh", "dry-run", int(time.time()), "6", 2700])
    m = run([TGB / "main.sh"] + ([start] if start else []))
    lines = [l.split("\t") for l in (tr / "dry.log").read_text().splitlines() if l.startswith("DRY\t")]
    return t.returncode, m.returncode, tr / "out" / "dry-run", t.stdout.decode() + m.stdout.decode(), lines


class TestBlocks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.t_rc, cls.m_rc, cls.out, cls.text, cls.lines = dry_walk(root, dry_cfg(root))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_bash_n(self):
        files = sorted(TGB.glob("*.sh"))
        self.assertEqual([f.name for f in files], ["actions.sh", "data.sh", "finish.sh", "losses.sh", "main.sh",
                                                   "setup_check.sh", "vars.sh"])
        for f in files:
            r = subprocess.run(["bash", "-n", str(f)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            self.assertEqual(r.returncode, 0, f"{f.name}: {r.stdout.decode()}")

    def test_no_comments_in_blocks(self):
        for f in sorted(TGB.glob("*.sh")):
            for n, l in enumerate(f.read_text().splitlines(), 1):
                if n == 1 and l.startswith("#!"):
                    continue
                self.assertFalse(l.lstrip().startswith("#"), f"{f.name}:{n}")

    def test_walk_markers(self):
        self.assertEqual((self.t_rc, self.m_rc), (0, 0), self.text[-3000:])
        for m in ("SETUP_ENVS_DONE", "SETUP_DONE", "DATA_DONE", "LOSSES_DONE", "ACTIONS_DONE", "WORK_DONE"):
            self.assertTrue((self.out / m).exists(), m)
        self.assertEqual(sorted(p.name for p in self.out.glob("*_FAILED")), [])
        self.assertFalse((self.out / "ACTIONS_SKIPPED").exists())

    def test_step_order(self):
        steps = (self.out / "steps.log").read_text()
        order = ["timer 2a", "timer 2b", "main block setup", "setup 4a environments done", "main block setup_check",
                 "setup_check 4b on record", "setup_check 4c", "setup_check 4d", "main block data", "data 5 the held-out ids",
                 "data 5a", "data 5b", "data 5c", "data 5d", "main block losses", "losses 6a", "losses 6 guard",
                 "losses 6b", "losses 6c", "losses 6d reading. RULE", "main block actions", "actions 7 secondary (PLAN",
                 "actions 7 reading. RULE", "main block finish", "work done", "main chain done"]
        pos = [steps.find(s) for s in order]
        self.assertNotIn(-1, pos, [s for s, p in zip(order, pos) if p < 0])
        self.assertEqual(pos, sorted(pos))
        self.assertIn("b23448e15552e964334f03d85d8c7e2c8fa1c763db346413d48af9be98308c70 (85 ids)", steps)
        self.assertIn("258d25fe87a21101289e8b05c321e96ab7faefbd4f01747ba01436fbffcf6c04", steps)

    def test_command_lines(self):
        flat = [" ".join(f[3:]) for f in self.lines]

        def first(pat):
            for i, l in enumerate(flat):
                if pat in l:
                    return i
            self.fail(f"not logged: {pat}")
        seq = ["vastcli/bin/vastai show instance", "export_poses.py", "poses-check", "convert_interiorgs_to_lerobot.py",
               "keys-check", "preflight", "budget --config", "DRY_RUN=true", "stopa_measure.py losses",
               "targeted_read.py", "stopa_measure.py actions", "--actions", "make_manifest.py " + str(self.out)]
        idx = [first(s) for s in seq]
        self.assertEqual(idx, sorted(idx), list(zip(seq, idx)))
        held = "results/train-split-v2-h20/heldout_ids.txt"
        self.assertIn(f"--order", flat[first("export_poses.py")])
        self.assertIn(held, flat[first("export_poses.py")])
        self.assertIn("--n 85 ", flat[first("export_poses.py")] + " ")
        self.assertIn("--ids-file", flat[first("preflight")])
        lo = flat[first("stopa_measure.py losses")]
        for s in ("--pick listed", "--steps-file", "targeted-sets-v1/steps.jsonl", "--index-mode eval",
                  "--listed-transforms train", "experiment_cfg/metadata.json",
                  "--conditions intact,swapped,off,feats_zeroed,t1_zeroed", "runs/train/model.safetensors",
                  "--config " + str(EXP / "config-train.yaml")):
            self.assertIn(s, lo)
        ac = flat[first("stopa_measure.py actions")]
        for s in ("--set decision", "--conditions intact,swapped", "action_normalization.json"):
            self.assertIn(s, ac)

    def test_every_python_line_parses(self):
        from test_train_blocks import parse_with_real_parser
        checked, skipped = set(), set()
        for f in self.lines:
            cmd, args, cwd = f[3], f[4:], Path(f[2])
            if cmd not in ("python", "python3") or not args:
                continue
            if args[:2] == ["-m", "unittest"]:
                for mod in args[2:]:
                    self.assertTrue((HERE / (mod.split(".")[0] + ".py")).exists(), mod)
                continue
            if args[0] in ("-m", "-c"):
                continue
            script = Path(args[0]) if Path(args[0]).is_absolute() else cwd / args[0]
            if script.name == "convert_interiorgs_to_lerobot.py":
                skipped.add(script.name)
                continue
            self.assertTrue(script.exists(), script)
            parse_with_real_parser(script, args[1:])
            checked.add(script.name)
        self.assertEqual(checked, {"stopa_measure.py", "targeted_read.py", "export_poses.py", "make_manifest.py"})
        self.assertEqual(skipped, {"convert_interiorgs_to_lerobot.py"})


class TestRefusalsAndSwitch(unittest.TestCase):
    def test_pending_config_refuses_until_set(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            t_rc, m_rc, out, text, _ = dry_walk(root, dry_cfg(root, secondary="pending", hours="pending"))
            self.assertEqual(m_rc, 1)
            self.assertTrue((out / "SETUP_FAILED").exists())
            self.assertFalse((out / "SETUP_DONE").exists())
            self.assertFalse((out / "LOSSES_DONE").exists())

    def test_secondary_off_skips_the_actions(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            t_rc, m_rc, out, text, lines = dry_walk(root, dry_cfg(root, secondary="false"))
            self.assertEqual((t_rc, m_rc), (0, 0), text[-2000:])
            self.assertTrue((out / "ACTIONS_DONE").exists())
            self.assertIn("secondary not included", (out / "steps.log").read_text())
            self.assertFalse(any("stopa_measure.py actions" in " ".join(l) for l in lines))

    def test_start_block_and_failed_marker(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            t_rc, m_rc, out, text, _ = dry_walk(root, dry_cfg(root), start="nosuch")
            self.assertEqual(m_rc, 2)
            self.assertIn("unknown start block", text)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            t_rc, m_rc, out, text, _ = dry_walk(root, dry_cfg(root), start="losses")
            self.assertEqual(m_rc, 0, text[-2000:])
            steps = (out / "steps.log").read_text()
            self.assertNotIn("main block data", steps)
            self.assertIn("main block losses", steps)


if __name__ == "__main__":
    unittest.main()
