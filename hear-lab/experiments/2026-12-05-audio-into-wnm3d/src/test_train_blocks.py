"""Tests of the training run's block scripts (src/train_blocks, RUN-train.md): every file passes bash -n; the whole
sequence walks on the Mac in dry mode (TRAIN_DRY=1: every external command logged, not run) with its markers and
steps in order; every python command line the blocks log parses with the called script's real argparse; the pending
zero-init tolerance is refused; the GPU check and the end step on made-up inputs. Run from this folder:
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
MARKERS = ["SETUP_DONE", "DATA_DONE", "RECHECK_ZEROINIT_PASSED", "RECHECK_FIT_PASSED", "RECHECK_TIMED_DONE",
           "RECHECK_OVERFIT_PASSED", "RECHECK_DONE", "TRAIN_DONE", "M0_DONE", "WORK_DONE"]


def walk(root: Path, zi_tol: str | None = "1e-6") -> tuple:
    """timer.sh then main.sh in dry mode under root; returns (timer exit, main exit, output dir)."""
    tr = root / "tr"
    tr.mkdir(parents=True)
    (tr / "dry_environ").write_bytes(b"CONTAINER_ID=123\0CONTAINER_API_KEY=not-a-key\0")
    (tr / "dry_hft").write_text("not-a-token")
    (tr / "UPLOAD_DONE").write_text("")
    env = dict(os.environ, TRAIN_DRY="1", TRAIN_DRY_ROOT=str(root), TRAIN_DRY_PY=sys.executable,
               TRAIN_DRY_PENDING="train.heldout_share=0.10")
    if zi_tol is not None:
        env["TRAIN_DRY_ZI_TOL"] = zi_tol
    kw = dict(env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
    t = subprocess.run(["bash", str(TB / "timer.sh"), "dry-run", "4102444800", "2700"], **kw)
    m = subprocess.run(["bash", str(TB / "main.sh")], **kw)
    return t.returncode, m.returncode, tr / "out" / "dry-run", t.stdout.decode() + m.stdout.decode()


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
        order = ["timer 2a", "timer 2b", "main block setup", "env_wnm 4a", "setup 4c", "setup 4d",
                 "setup setup done", "main block data", "data 5a", "data 5b", "data 5c", "data 5d", "data data done",
                 "main block recheck", "recheck 6a", "recheck 6b", "6b zero-init PASSED", "recheck 6c", "6c fit PASSED",
                 "recheck 6d", "recheck 6e", "6e overfit PASSED", "re-checks done", "main block train",
                 "train 7 guard", "train 7 training", "training done", "main block m0", "m0 8 M0:", "m0 8 M0 read-out",
                 "M0 done", "main block finish", "work done", "main chain done"]
        pos = [steps.find(s) for s in order]
        self.assertNotIn(-1, pos, [s for s, p in zip(order, pos) if p < 0])
        self.assertEqual(pos, sorted(pos))
        # env_wnm and env_gn0 run side by side (their order varies): both after "main block setup", before "setup 4c"
        self.assertLess(steps.find("main block setup"), steps.find("env_gn0 4e"))
        self.assertLess(steps.find("env_wnm env_wnm done"), steps.find("setup 4c"))
        self.assertLess(steps.find("env_gn0 env_gn0 done"), steps.find("setup 4c"))

    def test_command_order(self):
        flat = [" ".join(f[3:]) for f in self.lines]

        def first(pat):
            for i, l in enumerate(flat):
                if pat in l:
                    return i
            self.fail(f"not logged: {pat}")
        seq = ["vastcli/bin/vastai show instance", "nohup bash", "export_poses.py", "poses-check",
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
        m0 = flat[first("--weights")]
        for s in ("--pick even", "--conditions intact,swapped,off,feats_zeroed,t1_zeroed", "heldout_ids.txt",
                  "--per-episode 8", "--max-scan 200000"):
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
            t_rc, m_rc, out, text = walk(Path(d), zi_tol=None)
            self.assertEqual(t_rc, 0)
            self.assertEqual(m_rc, 1)
            self.assertTrue((out / "RECHECK_FAILED").exists())
            self.assertFalse((out / "TRAIN_DONE").exists())
            self.assertIn("ZI_FP32_REL_TOL is still pending", (out / "steps.log").read_text())
            # the trap wrote the manifest call before the marker
            self.assertTrue(any(l[1] == "recheck" and "make_manifest.py" in " ".join(l) for l in dry_lines(Path(d))))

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
