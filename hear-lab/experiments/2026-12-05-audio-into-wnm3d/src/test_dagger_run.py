"""Tests of the DAgger run's checks (dagger_machine.py), its configs and its blocks (dagger_blocks). The walk through every way the
run can go is dagger_dryrun.py, which needs the local results. Run from this folder:
/opt/homebrew/bin/python3.11 -m unittest test_dagger_run"""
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

import dagger_machine as M
import stopa_common as C

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
BLOCKS = HERE / "dagger_blocks"


class Tmp(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)

    def call(self, *argv):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            M.main([str(x) for x in argv])
        return out.getvalue().strip()

    def refused(self, *argv):
        with self.assertRaises(SystemExit) as cm:
            self.call(*argv)
        self.assertIn("REFUSED", str(cm.exception.code))
        return str(cm.exception.code)


class Configs(Tmp):
    def config(self, **edits):
        c = yaml.safe_load((EXP / "config-train-dagger.yaml").read_text(encoding="utf-8"))
        c["machine"]["stop_hours"] = 39
        c["train"].update(edits)
        p = self.d / "config-train-dagger.yaml"
        p.write_text(yaml.safe_dump(c), encoding="utf-8")
        return p

    def inputs(self, config, rooms=EXP / "config-dagger-rooms.yaml"):
        return ("inputs", "--config", config, "--base", EXP / "config-train-fs1.yaml", "--rooms", rooms, "--eval-config", EXP / "config-eval-fs1.yaml",
                "--checks", EXP / "config-dagger-checks.yaml", "--out", self.d / "o.json")

    def test_a_changed_setting_is_refused(self):
        self.assertIn("train.learning_rate", self.refused(*self.inputs(self.config(learning_rate=1.0))))
        r = yaml.safe_load((EXP / "config-dagger-rooms.yaml").read_text(encoding="utf-8"))
        r["server"]["trained_weights"]["sha256"] = "0" * 64
        (self.d / "r.yaml").write_text(yaml.safe_dump(r), encoding="utf-8")
        self.assertIn("server.trained_weights.sha256", self.refused(*self.inputs(self.config(), self.d / "r.yaml")))

    def test_a1s_bar_from_the_saved_pass(self):
        checks = C.load_config(EXP / "config-dagger-checks.yaml")
        before = M.DR.saved_before(checks)
        self.assertEqual((before["premature"], before["own_stops_more_than_3_m_from_the_goal"], M.DR.most_allowed(checks, before)), (13, 19, 6))
        first, saved = (json.loads((EXP / "results/train-dagger" / f).read_text(encoding="utf-8")) for f in ("a0.json", "a0_saved.json"))
        saved.pop("own_stops_more_than_3_m_from_the_goal")
        self.assertEqual(first, saved)

    def test_the_committed_differences_are_the_allowed_ones(self):
        got = M.changed(M.load(EXP / "config-train-dagger.yaml"), M.load(EXP / "config-train-fs1.yaml"))
        self.assertEqual({k for k in got if not k.startswith("windows")}, {"run_name", "machine.stop_hours"})
        got = M.changed(M.load(EXP / "config-dagger-rooms.yaml"), M.load(EXP / "config-eval-fs1.yaml"))
        self.assertTrue(got and all(k.startswith(M.ROOMS_ALLOWED) for k in got), got)
        e = M.load(EXP / "config-dagger-rooms.yaml")["episodes"]
        self.assertEqual((e["n"], e["recheck_n"], e["candidates_first_n"]), (377, 30, 377))

    def test_the_stop_time_is_the_owners(self):
        text = (EXP / "config-train-dagger.yaml").read_text(encoding="utf-8")
        self.assertEqual(C.load_config(EXP / "config-train-dagger.yaml")["machine"]["stop_hours"], 39)
        self.assertEqual(text.count("  stop_hours: 39\n"), 1)
        (self.d / "pending.yaml").write_text(text.replace("  stop_hours: 39\n", "  stop_hours: pending\n"), encoding="utf-8")
        with self.assertRaises(SystemExit):
            C.load_config(self.d / "pending.yaml")

    def test_a1s_config_differs_in_the_weights_alone(self):
        for f in ("model.safetensors", "config.json", "experiment_cfg/metadata.json", "experiment_cfg/conf.yaml"):
            (self.d / "run" / f).parent.mkdir(parents=True, exist_ok=True)
            (self.d / "run" / f).write_text(f, encoding="utf-8")
        base, out = self.d / "base.yaml", self.d / "a1.yaml"
        base.write_bytes((EXP / "config-dagger-rooms.yaml").read_bytes())
        self.call("a1-config", "--base", base, "--run", self.d / "run", "--out", out)
        self.assertTrue(all(k.startswith("server.trained_weights.") for k in M.changed(M.load(out), M.load(base))))
        w = M.load(out)["server"]["trained_weights"]
        for v, f in ((w, "model.safetensors"), (w["metadata"], "experiment_cfg/metadata.json"), (w["conf"], "experiment_cfg/conf.yaml"), (w["model_config"], "config.json")):
            self.assertEqual((v["file"], v["sha256"]), (str((self.d / "run" / f).resolve()), C.sha256_file(self.d / "run" / f)))
        self.refused("a1-config", "--base", out, "--run", self.d / "run", "--out", self.d / "a2.yaml")
        (self.d / "sub").mkdir()
        self.refused("a1-config", "--base", base, "--run", self.d / "run", "--out", self.d / "sub/a1.yaml")


class Trained(Tmp):
    def trained(self, kept="false", windows=2000, share=None, stats="same", conf=None):
        for d in ("run", "fs1"):
            (self.d / d / "experiment_cfg").mkdir(parents=True, exist_ok=True)
            (self.d / d / "action_normalization.json").write_text("same", encoding="utf-8")
            (self.d / d / "experiment_cfg/metadata.json").write_text('{"a": 1}', encoding="utf-8")
        (self.d / "run/action_normalization.json").write_text(stats, encoding="utf-8")
        (self.d / "run/experiment_cfg/conf.yaml").write_text(conf or f"a: [{{dataloader_persistent_workers: {kept}}}]", encoding="utf-8")
        (self.d / "run/model.safetensors").write_text("w", encoding="utf-8")
        C.write_json(self.d / "run/stopa_sampling.json", [{}, {"base_starts": 13168, "windows": windows, "windows_share_of_draws": share or 2000 / 15168}])
        C.write_json(self.d / "c.json", {"windows": 2000})
        c = (EXP / "config-train-dagger.yaml").read_text(encoding="utf-8")
        (self.d / "c.yaml").write_text(c, encoding="utf-8")
        return ("trained", "--run", self.d / "run", "--collection", self.d / "c.json", "--config", self.d / "c.yaml", "--fs1", self.d / "fs1",
                "--sha-out", self.d / "sha", "--out", self.d / "t.json")

    def test_the_draw_the_passes_and_the_statistics(self):
        self.assertIn("2000 windows beside 13168 starts", self.call(*self.trained()))
        self.assertEqual((self.d / "sha").read_text().strip(), C.sha256_file(self.d / "run/model.safetensors"))
        for k, says in ((dict(kept="true"), "second pass"), (dict(conf="a: 1"), "second pass"), (dict(windows=1999), "draw"), (dict(share=0.5), "draw"),
                        (dict(stats="other"), "statistics")):
            self.assertIn(says, self.refused(*self.trained(**k)))


class Reports(Tmp):
    def test_every_route_must_build(self):
        (self.d / "ids").write_text("a_1\nb_1\n", encoding="utf-8")
        rows = [{"episode_id": e, "ok": True, "error": None} for e in ("a_1", "b_1")]
        C.write_json(self.d / "j", rows)
        self.assertIn("2 routes", self.call("scenes", "--checked", self.d / "j", "--ids", self.d / "ids"))
        for bad in (rows[:1], [rows[0], dict(rows[1], ok=False, error="ear clipping failed")]):
            C.write_json(self.d / "j", bad)
            self.refused("scenes", "--checked", self.d / "j", "--ids", self.d / "ids")

    def test_what_the_readings_allow(self):
        for name, f in M.READINGS.items():
            C.write_json(self.d / f, {"result": f"{name.upper()} PASS"})
        self.assertIn("may be asked for", self.call("outcome", "--out-dir", self.d))
        C.write_json(self.d / "b.json", {"result": "B MISS: x"})
        self.assertIn("OUTCOME: A closed-loop run may be asked for.", self.call("outcome", "--out-dir", self.d))
        for f in ("collection.json", "gate.json", "a1.json"):
            kept = (self.d / f).read_text()
            C.write_json(self.d / f, {"result": "X MISS: y"})
            self.assertIn("No closed-loop run", self.call("outcome", "--out-dir", self.d))
            (self.d / f).unlink()
            self.assertIn("No closed-loop run", self.call("outcome", "--out-dir", self.d))
            (self.d / f).write_text(kept)
        (self.d / "ENDED").write_text("TIME: x")
        self.assertIn("No closed-loop run", self.call("outcome", "--out-dir", self.d))

    def test_an_upstream_file_off_its_pin(self):
        (self.d / "w").mkdir()
        (self.d / "w/a.py").write_text("x", encoding="utf-8")
        for sha, ok in ((C.sha256_file(self.d / "w/a.py"), True), ("0" * 64, False)):
            (self.d / "c.yaml").write_text(yaml.safe_dump({"upstream": {"files_sha256": {"WNM-3D/a.py": sha}}}), encoding="utf-8")
            args = ("upstream", "--config", self.d / "c.yaml", "--wnm-root", self.d / "w", "--gn0-root", self.d)
            self.assertIn("at their pins: 1", self.call(*args)) if ok else self.refused(*args)


class Blocks(unittest.TestCase):
    def test_the_scripts_parse_and_hold_no_comments(self):
        for f in sorted(BLOCKS.glob("*.sh")):
            r = subprocess.run(["bash", "-n", str(f)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                self.assertFalse(line.lstrip().startswith("#") and not (n == 1 and line.startswith("#!")), f"{f.name}:{n}")

    def test_every_budget_the_guards_name_is_in_the_config(self):
        text = "".join((BLOCKS / f).read_text(encoding="utf-8") for f in ("guard.sh", "openloop.sh"))
        budgets = C.load_config(EXP / "config-dagger-checks.yaml")["schedule"]["budgets_min"]
        self.assertEqual(set(re.findall(r"--step (\w+)", text)), set(budgets))
        cap = yaml.safe_load((EXP / "config-train-dagger.yaml").read_text(encoding="utf-8"))["windows"]["cap_min"]
        self.assertGreater(budgets["collection"], cap)

    def test_only_the_training_reads_the_windows(self):
        having = [f.name for f in BLOCKS.glob("*.sh") if "export STOPA_WINDOWS_DIR=" in f.read_text(encoding="utf-8")]
        self.assertEqual(having, ["train.sh"])
        self.assertIn("unset STOPA_WINDOWS_DIR DATALOADER_PERSISTENT_WORKERS", (BLOCKS / "main.sh").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
