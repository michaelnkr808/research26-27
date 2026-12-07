"""Tests of the training run's block scripts (src/train_blocks, RUN-train.md): every file passes bash -n; the whole
sequence walks on the Mac in dry mode (TRAIN_DRY=1: every external command logged, not run) on a temporary config with
every owner value set, with its markers and steps in order; every python command line the blocks log parses with the
called script's real argparse; refusals (a pending zero-init tolerance, a pending or past stop); a block's silent
death; the start-block argument and the 429 recovery; the GPU check and the end step on made-up inputs. No test reads
the committed config's pending values. Run from this folder:
/opt/homebrew/bin/python3.11 -m unittest test_train_blocks"""
from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TB = HERE / "train_blocks"
BLOCKS = sorted(TB.glob("*.sh"))
# the release's converter is not on the Mac: its line is checked by route A check 2's run (its log), not here
NOT_ON_MAC = {"convert_interiorgs_to_lerobot.py"}
MARKERS = ["ENV_WNM_DONE", "ENV_GN0_DONE", "DL_WNM_DONE", "DL_GN0_DONE", "SETUP_ENVS_DONE", "SETUP_DONE", "DATA_DONE", "RECHECK_ZEROINIT_PASSED", "RECHECK_FIT_PASSED", "RECHECK_TIMED_DONE",
           "RECHECK_OVERFIT_PASSED", "RECHECK_DONE", "TRAIN_DONE", "M0_DONE", "WORK_DONE"]


def full_config(root: Path, split: str = "h20") -> Path:
    """A temporary config-train.yaml with every owner value set (test_train_model's helper: split, overfit "split", a
    sampling mode, max_steps, stop_hours), as section 0 leaves it before a run."""
    from test_train_model import train_config_text
    p = Path(root) / "config-train-set.yaml"
    p.write_text(train_config_text(split=split, episodes_file='"split"', mode="as_they_come", max_steps=1000,
                                   stop_hours=12), encoding="utf-8")
    return p


def dry_env(root: Path, cfg: Path, **extra) -> dict:
    env = dict(os.environ, TRAIN_DRY="1", TRAIN_DRY_ROOT=str(root), TRAIN_DRY_PY=sys.executable, TRAIN_DRY_CFG=str(cfg))
    env.update(extra)
    return env


def run(args, env) -> subprocess.CompletedProcess:
    return subprocess.run(["bash"] + [str(a) for a in args], env=env, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)


def prepare(root: Path, split: str = "h20", hours: str = "12", **extra) -> tuple:
    """The scratch tree and timer.sh (dry); returns (timer result, env, output dir)."""
    tr = root / "tr"
    tr.mkdir(parents=True)
    (tr / "dry_environ").write_bytes(b"CONTAINER_ID=123\0CONTAINER_API_KEY=not-a-key\0")
    (tr / "dry_hft").write_text("not-a-token")
    (tr / "UPLOAD_DONE").write_text("")
    env = dry_env(root, full_config(root, split), **extra)
    t = run([TB / "timer.sh", "dry-run", int(time.time()), hours, 2700], env)
    return t, env, tr / "out" / "dry-run"


def walk(root: Path, split: str = "h20", **extra) -> tuple:
    """timer.sh then main.sh in dry mode under root; returns (timer exit, main exit, output dir, text)."""
    t, env, out = prepare(root, split, **extra)
    m = run([TB / "main.sh"], env)
    return t.returncode, m.returncode, out, t.stdout.decode() + m.stdout.decode()


def dry_lines(root: Path) -> list:
    return [l.split("\t") for l in (root / "tr" / "dry.log").read_text().splitlines() if l.startswith("DRY\t")]


class _Parsed(Exception):
    pass


def parse_with_real_parser(script: Path, argv: list):
    """Parses argv with script's own argparse: stopa_measure.build_parser(), else main(argv) stopped right after its
    parse_args (no work done)."""
    sys.path.insert(0, str(script.parent))
    try:
        mod = importlib.import_module(script.stem)
        if hasattr(mod, "build_parser"):
            with contextlib.redirect_stderr(io.StringIO()) as err:
                try:
                    return mod.build_parser().parse_args(argv)
                except SystemExit:
                    raise AssertionError(f"{script.name} {argv}: {err.getvalue()}")
        orig = argparse.ArgumentParser.parse_args

        def stop_after(self, args=None, namespace=None):
            ns = orig(self, args, namespace)
            raise _Parsed(ns)
        argparse.ArgumentParser.parse_args = stop_after
        try:
            with contextlib.redirect_stderr(io.StringIO()) as err:
                mod.main(argv)
        except _Parsed as p:
            return p.args[0]
        except SystemExit:
            raise AssertionError(f"{script.name} {argv}: {err.getvalue()}")
        finally:
            argparse.ArgumentParser.parse_args = orig
        raise AssertionError(f"{script.name}: main returned without parsing")
    finally:
        sys.path.remove(str(script.parent))


class TestBlocks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.t_rc, cls.m_rc, cls.out, cls.text = walk(cls.root)
        cls.lines = dry_lines(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_bash_n(self):
        self.assertGreaterEqual(len(BLOCKS), 15)
        for f in BLOCKS:
            r = subprocess.run(["bash", "-n", str(f)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            self.assertEqual(r.returncode, 0, f"{f.name}: {r.stdout.decode()}")

    def test_walk_markers(self):
        self.assertEqual((self.t_rc, self.m_rc), (0, 0), self.text[-3000:])
        for m in MARKERS:
            self.assertTrue((self.out / m).exists(), m)
        self.assertEqual(sorted(p.name for p in self.out.glob("*_FAILED")), [])
        self.assertFalse((self.root / "tr" / "dry_hft").exists(), "setup drops the token")

    def test_step_order(self):
        steps = (self.out / "steps.log").read_text()
        order = ["timer 2a", "timer 2b", "main block setup", "env_wnm 4a", "dl_wnm 4b", "dl_gn0 4f",
                 "setup 4a environments done", "main block setup_check", "setup_check 4b the resolved split: train.split h20",
                 "setup_check 4c", "setup_check 4d", "setup_check setup done", "main block data", "data 5 the id count",
                 "data 5a", "data 5b", "data 5c", "data 5d", "data data done",
                 "main block recheck", "recheck 6a", "recheck 6b", "6b zero-init PASSED", "recheck 6c", "6c fit PASSED",
                 "recheck 6d", "recheck 6e", "6e overfit PASSED", "re-checks done", "main block train",
                 "train 7 guard", "train 7 training", "training done", "main block m0", "m0 8 M0:", "m0 8 M0 read-out",
                 "M0 done", "main block finish", "work done", "main chain done"]
        pos = [steps.find(s) for s in order]
        self.assertNotIn(-1, pos, [s for s, p in zip(order, pos) if p < 0])
        self.assertEqual(pos, sorted(pos))
        # env_wnm and env_gn0 run side by side (their order varies): both after "main block setup", before "setup 4c"
        self.assertLess(steps.find("main block setup"), steps.find("env_gn0 4e"))
        self.assertLess(steps.find("env_wnm env_wnm done"), steps.find("setup 4a environments done"))
        self.assertLess(steps.find("env_gn0 env_gn0 done"), steps.find("setup 4a environments done"))
        # the resolved split's hashes are on record before any data step (config "splits", h20)
        self.assertIn("8566951b8d836af1675213a664747d49bbc9c0f2f87709903855871e3cc21581", steps)
        self.assertIn("7a8a2d34d6eeeb5a93cde1484dc0a88508d8d28a68cc2f5264b4941b8685c4b7", steps)
        self.assertIn("f97eee69b0acf8b4607dbbf1c1bc41caddfdb23558998504e6f07673864cb46b", steps)
        self.assertIn("M0 frames per id 4", steps)
        self.assertIn("timer 2 hard stop: created", steps)

    def test_command_order(self):
        flat = [" ".join(f[3:]) for f in self.lines]

        def first(pat):
            for i, l in enumerate(flat):
                if pat in l:
                    return i
            self.fail(f"not logged: {pat}")
        seq = ["vastcli/bin/vastai show instance", "nohup bash", "ids-check", "export_poses.py", "poses-check",
               "convert_interiorgs_to_lerobot.py", "keys-check", "preflight", "DRY_RUN=true", "stopa_measure.py zeroinit",
               "stopa_diag.py", "stopa_diag_followup.py", "zeroinit-rule", "OUTPUT_DIR=" + str(self.out / "runs/fit12"),
               "OUTPUT_DIR=" + str(self.out / "runs/timed"), "steps-for", "OUTPUT_DIR=" + str(self.out / "runs/overfit"),
               "--overfit-exit", "budget", "OUTPUT_DIR=" + str(self.out / "runs/train"), "--weights", "train_m0.py",
               "make_manifest.py " + str(self.out)]
        idx = [first(s) for s in seq]
        self.assertEqual(idx, sorted(idx), list(zip(seq, idx)))
        train = flat[first("OUTPUT_DIR=" + str(self.out / "runs/train"))]
        self.assertIn("STOPA_SAVE_EVERY=160", train)
        self.assertIn("STOPA_SAVE_KEEP=2", train)
        self.assertIn("PER_DEVICE_BS=12", train)
        self.assertIn("MAX_STEPS=1000", train)
        overfit = flat[first("OUTPUT_DIR=" + str(self.out / "runs/overfit"))]
        self.assertIn("train-split-v2-h20/overfit_ids.txt", overfit)
        self.assertIn("--n 462 ", flat[first("export_poses.py")] + " ")
        self.assertIn("--fp32-rel-tol 1e-6", flat[first("zeroinit-rule")])
        m0 = flat[first("--weights")]
        for s in ("--pick even", "--conditions intact,swapped,off,feats_zeroed,t1_zeroed",
                  "train-split-v2-h20/heldout_ids.txt", "--per-episode 4", "--max-scan 200000"):
            self.assertIn(s, m0)
        # nothing in the walk talks to a paid service or the network for real: those commands are only logged
        self.assertTrue(any(f[3] == "hf" for f in self.lines))

    def test_every_python_line_parses(self):
        checked, skipped = set(), set()
        for f in self.lines:
            cmd, args, cwd = f[3], f[4:], Path(f[2])
            if cmd not in ("python", "python3") or not args or args[0] in ("-m", "-c"):
                if cmd in ("python", "python3") and args[:2] == ["-m", "unittest"]:
                    for mod in args[2:]:
                        self.assertTrue((HERE / f"{mod}.py").exists(), mod)
                continue
            script = Path(args[0]) if Path(args[0]).is_absolute() else cwd / args[0]
            if script.name in NOT_ON_MAC:
                skipped.add(script.name)
                continue
            self.assertTrue(script.exists(), script)
            parse_with_real_parser(script, args[1:])
            checked.add(script.name)
        self.assertEqual(checked, {"stopa_measure.py", "stopa_diag.py", "stopa_diag_followup.py", "train_m0.py",
                                   "export_poses.py", "make_manifest.py"})
        self.assertEqual(skipped, NOT_ON_MAC)


class TestRefusals(unittest.TestCase):
    def test_pending_zero_init_tolerance_stops_the_rechecks(self):
        with tempfile.TemporaryDirectory() as d:
            t_rc, m_rc, out, text = walk(Path(d), TRAIN_DRY_ZI_TOL="pending")
            self.assertEqual(t_rc, 0)
            self.assertEqual(m_rc, 1)
            self.assertTrue((out / "RECHECK_FAILED").exists())
            self.assertFalse((out / "TRAIN_DONE").exists())
            self.assertIn("ZI_FP32_REL_TOL is pending: refused", (out / "steps.log").read_text())
            # the trap wrote the manifest call before the marker
            self.assertTrue(any(l[1] == "recheck" and "make_manifest.py" in " ".join(l) for l in dry_lines(Path(d))))

    def test_vars_hold_planning_tolerance(self):
        self.assertIn("ZI_FP32_REL_TOL=1e-6 ", (TB / "vars.sh").read_text())

    def test_timer_refuses_a_pending_or_past_stop(self):
        for hours in ("pending", "", "0", "-1", "x"):
            with tempfile.TemporaryDirectory() as d:
                t, env, out = prepare(Path(d), hours=hours)
                self.assertNotEqual(t.returncode, 0, hours)
                self.assertIn("REFUSED", t.stdout.decode())
                self.assertFalse((Path(d) / "tr" / "stop_at").exists(), "no stop written, nothing armed")
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "tr").mkdir()
            env = dry_env(root, full_config(root))
            t = run([TB / "timer.sh", "dry-run", int(time.time()) - 20 * 3600, "12", 2700], env)
            self.assertEqual(t.returncode, 2)
            self.assertIn("already passed", t.stdout.decode())
        with tempfile.TemporaryDirectory() as d:
            t, env, out = prepare(Path(d), hours="2.5")
            self.assertEqual(t.returncode, 0, t.stdout.decode())
            stop = int((Path(d) / "tr" / "stop_at").read_text())
            self.assertAlmostEqual(stop - time.time(), 2.5 * 3600, delta=120)

    def test_silent_death_writes_run_failed(self):
        with tempfile.TemporaryDirectory() as d:
            t_rc, m_rc, out, text = walk(Path(d), TRAIN_DRY_DIE="data")
            self.assertEqual((t_rc, m_rc), (0, 1))
            self.assertTrue((out / "RUN_FAILED").exists())
            self.assertFalse((out / "DATA_DONE").exists())
            self.assertRegex((out / "steps.log").read_text(), r"block data exited \d+ without a marker: RUN_FAILED written")
            # the death skipped the block's own trap (no manifest call from data)
            self.assertFalse(any(l[1] == "data" and "make_manifest.py" in " ".join(l) for l in dry_lines(Path(d))))

    def test_start_block_and_429_recovery(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            t, env, out = prepare(root)
            self.assertEqual(t.returncode, 0)
            r = run([TB / "main.sh", "nosuch"], env)
            self.assertEqual(r.returncode, 2)
            self.assertIn("unknown start block", r.stdout.decode())
            # the recovery after a 429: token uploaded again, the download scripts rerun, the chain from setup_check
            (out / "SETUP_FAILED").write_text("")
            r = run([TB / "main.sh", "setup_check"], env)
            self.assertEqual(r.returncode, 2, "refused while a *_FAILED marker exists")
            (out / "SETUP_FAILED").unlink()
            (root / "tr" / "dry_hft").write_text("not-a-token")
            for s, mk in (("dl_wnm.sh", "DL_WNM_DONE"), ("dl_gn0.sh", "DL_GN0_DONE")):
                self.assertEqual(run([TB / s], env).returncode, 0, s)
                self.assertTrue((out / mk).exists(), mk)
            r = run([TB / "main.sh", "setup_check"], env)
            self.assertEqual(r.returncode, 0, r.stdout.decode()[-2000:])
            steps = (out / "steps.log").read_text()
            self.assertNotIn("main block setup\n", steps.replace("main block setup_check", ""))
            for m in ("SETUP_DONE", "DATA_DONE", "RECHECK_DONE", "TRAIN_DONE", "M0_DONE", "WORK_DONE"):
                self.assertTrue((out / m).exists(), m)
            self.assertFalse((root / "tr" / "dry_hft").exists(), "setup_check drops the token")
            dl = [l for l in dry_lines(root) if l[1] in ("dl_wnm", "dl_gn0") and l[3] == "hf"]
            self.assertTrue(dl)
        with tempfile.TemporaryDirectory() as d:
            t, env, out = prepare(Path(d))
            r = run([TB / "main.sh", "train"], env)
            self.assertEqual(r.returncode, 0)
            steps = (out / "steps.log").read_text()
            self.assertNotIn("main block data", steps)
            self.assertIn("main block train", steps)
            self.assertLess(steps.find("main block m0"), steps.find("main block finish"))

    def test_gpu_check(self):
        with tempfile.TemporaryDirectory() as d:
            csv = Path(d) / "smi.csv"
            head = "timestamp, utilization.gpu [%], memory.used [MiB], memory.total [MiB], power.draw [W]\n"
            busy = "".join(f"2026/12/07 00:00:{i:02d}.000, {u} %, 60000 MiB, 81920 MiB, 300.00 W\n"
                           for i, u in enumerate([100, 98, 0, 100] * 15))
            csv.write_text(head + busy)
            r = subprocess.run(["bash", str(TB / "gpu_check.sh"), str(csv), "50"], stdout=subprocess.PIPE)
            self.assertEqual(r.returncode, 0, r.stdout)
            self.assertIn("PASS", r.stdout.decode())
            csv.write_text(head + "".join(f"t, {u} %, 1 MiB, 2 MiB, 3 W\n" for u in [0, 5, 100] * 20))
            r = subprocess.run(["bash", str(TB / "gpu_check.sh"), str(csv), "50"], stdout=subprocess.PIPE)
            self.assertEqual(r.returncode, 1)
            csv.write_text(head)
            r = subprocess.run(["bash", str(TB / "gpu_check.sh"), str(csv), "50"], stdout=subprocess.PIPE)
            self.assertEqual(r.returncode, 1, "no rows is not a pass")

    def test_endstep_stops_at_the_stop_time(self):
        with tempfile.TemporaryDirectory() as d:
            tr = Path(d)
            (tr / "out" / "r").mkdir(parents=True)
            (tr / "run_name").write_text("r\n")
            (tr / "container_id").write_text("123\n")
            r = subprocess.run(["bash", str(TB / "endstep.sh"), str(tr), str(int(time.time()) - 1), "2700"],
                               env=dict(os.environ, TRAIN_DRY="1"), stdout=subprocess.PIPE, timeout=60)
            text = r.stdout.decode()
            self.assertIn("stopping (stop_time)", text)
            self.assertIn("DRY vastai stop instance 123", text)
            self.assertIn("stop call accepted", text)


if __name__ == "__main__":
    unittest.main()
