"""Tests of the driving test's machine chain (side_loop_machine.py, side_loop_blocks, loop_blocks). Every way the chain can go is
side_loop_machine_dryrun.py, which needs the local results. Run from this folder:
/opt/homebrew/bin/python3.11 -m unittest test_side_loop_machine"""
from __future__ import annotations

import contextlib
import io
import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

import closedloop_plumbing as P
import side_loop_machine as M
import stopa_common as C

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
CONFIG = EXP / "config-eval-side.yaml"
WEIGHTS = "344c389b956ed66efb4a7373f63705c40e1f50d0926d0bffd0fc2915bf8258b8"


class Config(unittest.TestCase):
    def test_it_names_the_trained_weights_of_the_record(self):
        c = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        tw = c["server"]["trained_weights"]
        record = EXP / tw["record"]["file"]
        self.assertEqual((tw["sha256"], C.sha256_file(record)), (WEIGHTS, tw["record"]["sha256"]))
        files = json.loads(record.read_text(encoding="utf-8"))
        self.assertEqual(files["files_sha256"], {"weights": WEIGHTS, **{k: tw[k]["sha256"] for k in ("metadata", "conf", "model_config")}})
        self.assertEqual(C.sha256_file(EXP / c["server"]["stopa_config"]), c["server"]["stopa_config_sha256"])
        q = files["action_statistics"]["action"]
        self.assertEqual([round(57.29577951308232 * abs(q[k][2]) / 4 + P.TURN_OVER_DEG, 2) for k in ("q99", "q01")], [13.40, 13.27])

    def test_the_size_is_the_plans(self):
        e = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["episodes"]
        self.assertEqual((e["n"], e["recheck_n"], e["candidates_first_n"], e["inaudible_max"]), (262, 10, 262, 10))


class Lists(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)
        starts = self.d / "starts"
        starts.mkdir()
        (starts / "ids.txt").write_text("a_1_1\nb_1_1\nc_1_1\n", encoding="utf-8")
        for f in ("starts.jsonl", "counts.json", "inputs.json", "telephone.wav", *(f"poses/poses/{i}_1_1.json" for i in "abc"), *(f"scenes/{i}_1/labels.json" for i in "abc")):
            (starts / f).parent.mkdir(parents=True, exist_ok=True)
            (starts / f).write_text(f, encoding="utf-8")
        (self.d / "ten.txt").write_text("x_1_1\ny_1_1\nz_1_1\n", encoding="utf-8")
        run = self.d / "run"
        run.mkdir()
        q = {"q99": [0.6, 0.6, 0.8], "q01": [-0.6, -0.6, -0.4]}
        (run / "metadata").write_text(json.dumps({"interiorgs": {"statistics": {"action": {"nav_delta": q}}}}), encoding="utf-8")
        (run / "conf").write_text("train_dataset: {dataset_kwargs: {nav_action_scale: 4.0}}\n", encoding="utf-8")
        (run / "model_config").write_text("{}", encoding="utf-8")
        (run / "weights").write_text("w", encoding="utf-8")
        sha = {k: C.sha256_file(run / k) for k in ("weights", "metadata", "conf", "model_config")}
        (run / "record").write_text(json.dumps({"files_sha256": sha}), encoding="utf-8")
        entry = lambda k: {"file": str(run / k), "sha256": C.sha256_file(run / k)}   # noqa: E731
        (self.d / "stats.json").write_text("{}", encoding="utf-8")
        (self.d / "train.yaml").write_text(yaml.safe_dump({"plan_confirmed": "2026-12-26", "audio": {"features": {"standardize": {
            "stats_file": str(self.d / "stats.json"), "stats_sha256": C.sha256_file(self.d / "stats.json")}}}}), encoding="utf-8")
        self.cfg = {"plan_confirmed": "2026-12-29", "rental": {"run_name": "r"}, "episodes": {"n": 3, "recheck_n": 2, "inaudible_max": 1, "candidates_sha256": C.sha256_file(starts / "ids.txt")},
                    "server": {"stopa_config": str(self.d / "train.yaml"), "trained_weights": {**entry("weights"), **{k: entry(k) for k in ("metadata", "conf", "model_config", "record")}}}}
        self.save()

    def save(self):
        (self.d / "c.yaml").write_text(yaml.safe_dump(self.cfg), encoding="utf-8")

    def call(self, *argv):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            M.main([str(x) for x in argv])
        return out.getvalue().strip()

    def pack(self, ten="ten.txt"):
        says = self.call("pack", "--config", self.d / "c.yaml", "--starts", self.d / "starts", "--plumbing-ids", self.d / ten, "--out", self.d / "in")
        self.cfg["episodes"]["folder_manifest_sha256"] = C.sha256_file(self.d / "in/manifest.sha256")
        self.save()
        return says

    def driven(self, ids):
        s = self.d / "driven"
        s.mkdir(exist_ok=True)
        for f in M.DRIVEN:
            (s / f).write_text(f, encoding="utf-8")
        (s / "ids.txt").write_text("".join(f"{i}\n" for i in ids), encoding="utf-8")
        (s / "frozen.json").unlink(missing_ok=True)
        return self.call("freeze", "--config", self.d / "c.yaml", "--inputs", self.d / "in", "--starts", s)

    def inputs(self, run="r"):
        return self.call("inputs", "--config", self.d / "c.yaml", "--inputs", self.d / "in", "--run-name", run, "--out", self.d / "o.json")

    def refused(self, says, f=None, **k):
        with self.assertRaisesRegex(SystemExit, says):
            (f or self.inputs)(**k)

    def test_packed_and_accepted(self):
        self.assertEqual(self.pack(), "3 starts and 2 ids of the plumbing check in 5 rooms")
        self.assertEqual((self.d / "in/available_ids.txt").read_text(encoding="utf-8").split(), ["a_1_1", "b_1_1", "c_1_1", "x_1_1", "y_1_1"])
        r = subprocess.run("grep '  available_ids.txt$' manifest.sha256 | shasum -a 256 -c -", shell=True, cwd=self.d / "in", capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("trained turn limits 11.46 degrees left, 5.73 right", self.inputs())
        self.refused("never overwritten", self.pack)

    def test_the_folder_is_checked_before_the_weights_are_there(self):
        self.pack()
        (self.d / "run/weights").unlink()
        lists = lambda: self.call("lists", "--config", self.d / "c.yaml", "--inputs", self.d / "in", "--run-name", "r")
        self.assertEqual(lists(), "lists ok: 3 starts, 2 ids of the plumbing check")
        p = self.d / "in/poses/poses/a_1_1.json"
        p.write_text("other", encoding="utf-8")
        self.refused("poses/poses/a_1_1.json", lists)
        m = self.d / "in/manifest.sha256"
        m.write_text("".join(x + "\n" for x in m.read_text(encoding="utf-8").splitlines() if "poses" not in x), encoding="utf-8")
        self.refused("not the packed one", lists)

    def test_half_a_folder_is_not_packed(self):
        (self.d / "starts/poses/poses/b_1_1.json").unlink()
        self.refused("not a whole folder", self.pack)

    def test_the_audible_starts_are_frozen(self):
        self.pack()
        self.assertIn("3 of 3 drawn starts are audible", self.driven(["a_1_1", "b_1_1", "c_1_1"]))
        self.assertIn("2 of 3 drawn starts are audible", self.driven(["a_1_1", "c_1_1"]))
        frozen = lambda: self.call("frozen", "--starts", self.d / "driven")
        self.assertIn("the starts are the frozen ones", frozen())
        self.refused("frozen already", lambda: self.call("freeze", "--config", self.d / "c.yaml", "--inputs", self.d / "in", "--starts", self.d / "driven"))
        (self.d / "driven/starts.jsonl").write_text("x", encoding="utf-8")
        self.refused("starts.jsonl", frozen)
        for ids in (["c_1_1", "a_1_1"], ["a_1_1", "x_1_1"], []):
            self.refused("not drawn ones in the drawn order", lambda ids=ids: self.driven(ids))
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as end:
            self.driven(["b_1_1"])
        self.assertEqual(end.exception.code, M.TOO_MANY)

    def test_a_start_cannot_be_a_plumbing_id(self):
        (self.d / "ten.txt").write_text("a_1_1\ny_1_1\n", encoding="utf-8")
        self.refused("1 of them starts", self.pack)

    def test_what_is_not_on_record_is_refused(self):
        self.pack()
        self.refused("this machine runs other", run="other")
        for name, says in (("weights", "not the trained ones"), ("metadata", "sha256"), ("record", "sha256")):
            p = self.d / "run" / name
            kept = p.read_bytes()
            p.write_bytes(kept + b" ")
            self.refused(says)
            p.unlink()
            self.refused("REFUSED")
            p.write_bytes(kept)
        (self.d / "stats.json").write_text("[]", encoding="utf-8")
        self.refused("statistics")
        (self.d / "stats.json").write_text("{}", encoding="utf-8")
        self.assertIn("inputs ok", self.inputs())
        (self.d / "in/starts.jsonl").write_text("x", encoding="utf-8")
        self.refused("starts.jsonl")

    def test_other_weights_are_refused_even_if_the_config_names_them(self):
        self.pack()
        w = self.d / "run/weights"
        w.write_text("other", encoding="utf-8")
        self.cfg["server"]["trained_weights"]["sha256"] = C.sha256_file(w)
        self.save()
        self.refused("not the files of the training run on record")
        del self.cfg["server"]["trained_weights"]["record"]
        self.save()
        self.refused("names no record")

    def test_a_pending_value_is_refused(self):
        self.pack()
        self.cfg["rental"]["machine"] = "pending"
        self.save()
        self.refused("still pending")


RECHECK = r"""set -eEuo pipefail
trap 'echo TRAPPED' ERR
source "$1/loop_blocks/recheck.sh"
mkdir -p "$2"
drive() { echo "PASS $2"; [ "$2" != "${DIES:-}" ]; }
read_it() { if grep -q "PASS R2" "$OUT" 2>/dev/null; then echo "$AFTER"; else echo "$FIRST"; fi; }
OUT="$2/out"
recheck_pass drive read_it "$2" c 10 commit audio | tee "$OUT"
recheck_pass drive read_it "$2" c 10 commit audio > /dev/null
echo "SAYS<$RECHECK_SAYS>"
"""


class Shared(unittest.TestCase):
    def recheck(self, first, after="", dies=""):
        with tempfile.TemporaryDirectory() as t:
            r = subprocess.run(["bash", "-c", RECHECK, "_", str(HERE), t], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin:/opt/homebrew/bin", "FIRST": first, "AFTER": after, "DIES": dies})
        return r.returncode, r.stdout

    def test_the_recheck_reads_the_last_report(self):
        good = "[Z0] finished 10 of 10; queries 46, audio problems 0"
        rc, out = self.recheck(good + "\n[proposed rule] pass: x")
        self.assertEqual((rc, out.splitlines()[-1]), (0, "SAYS<>"))
        self.assertNotIn("PASS R2", out)
        rc, out = self.recheck(good.replace("problems 0", "problems 1") + "\n[proposed rule] pass: x")
        self.assertIn("SAYS<Z0's plumbing", out)
        rc, out = self.recheck(good + "\n[proposed rule] R2 needed: x", good + "\n[proposed rule] void: x")
        self.assertIn("PASS R2", out)
        self.assertIn("SAYS<[proposed rule] void: x>", out)

    def test_a_pass_that_dies_ends_the_recheck(self):
        rc, out = self.recheck("x", dies="Z0")
        self.assertNotEqual(rc, 0)
        self.assertIn("TRAPPED", out)
        self.assertNotIn("SAYS", out)

    def test_the_scripts_parse_and_hold_no_comments(self):
        for f in [*(HERE / "loop_blocks").glob("*.sh"), HERE / "train_blocks/pending.sh", HERE / "train_blocks/markers.sh", *(p for p in (HERE / "side_loop_blocks").glob("*.sh") if p.name != "passes.sh")]:
            r = subprocess.run(["bash", "-n", str(f)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                self.assertFalse(line.lstrip().startswith("#") and not (n == 1 and line.startswith("#!")), f"{f.name}:{n}")

    def test_every_budget_the_blocks_name_is_in_the_config(self):
        text = (HERE / "side_loop_blocks/drive.sh").read_text(encoding="utf-8")
        self.assertEqual(set(re.findall(r"--step (\w+)", text)), set(yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["schedule"]["budgets_min"]))

    def test_the_wait_ends_at_any_marker_once_the_lock_is_gone(self):
        with tempfile.TemporaryDirectory() as t:
            tr, o = Path(t), Path(t) / "out/r"
            o.mkdir(parents=True)
            (tr / "run_name").write_text("r\n", encoding="utf-8")
            (o / "steps.log").write_text("the last line\n", encoding="utf-8")
            wait = lambda limit: subprocess.run(["bash", str(HERE / "train_blocks/wait_end.sh"), str(tr), str(limit)], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "WAIT_POLL_S": "0.1"})
            r = wait(1)
            self.assertEqual(r.returncode, 3, r.stderr)
            self.assertIn("marker: none, lock: gone): the last line", r.stdout)
            for m in ("WORK_DONE", "RUN_FAILED", "SETUP_FAILED", "RECHECK_FAILED"):
                (o / m).touch()
                (tr / "chain.lock").mkdir()
                r = wait(1)
                self.assertEqual((r.returncode, f"marker: {m}, lock: there" in r.stdout), (3, True), r.stdout)
                (tr / "chain.lock").rmdir()
                r = wait(1)
                self.assertEqual((r.returncode, r.stdout.split()[0]), (0, m))
                (o / m).unlink()

    def test_the_sound_comes_before_any_model(self):
        text = (HERE / "side_loop_blocks/main.sh").read_text(encoding="utf-8")
        blocks = re.search(r'BLOCKS="([^"]+)"', text).group(1).split()
        self.assertLess(blocks.index("starts"), blocks.index("recheck"))

    def test_the_plumbing_pass_decides_by_rules_1_to_3(self):
        self.assertIn("--early-reported", (HERE / "side_loop_blocks/plumbing.sh").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
