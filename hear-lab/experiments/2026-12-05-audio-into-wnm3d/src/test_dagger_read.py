"""Tests of the readers of PLAN amendment 2026-12-24 item 6 (dagger_read.py) and of the plumbing gate's fourth rule: the bars at
their edges, and that nothing incomplete is read. Run from this folder: /opt/homebrew/bin/python3.11 -m unittest test_dagger_read"""
from __future__ import annotations

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

import closedloop_plumbing as P
import dagger_read as D
import stopa_common as C

EXP = Path(__file__).resolve().parent.parent
CONFIG = EXP / "config-dagger-checks.yaml"
OLD, NEW = "61378d677b2721abe67b9141a31cad33e9f43169f8776882cf2006d7405119da", "b" * 64
EARLY = dict(stop="chunk_low_translation", path_length=2.0, distance_to_goal=6.0, success=0.0, oracle_success=0.0)
GOOD = dict(stop="action_near_zero", path_length=9.0, distance_to_goal=1.0, success=1.0, oracle_success=1.0)
HARNESS = dict(GOOD, stop="distance_to_goal_unchanged")
LATE = dict(EARLY, path_length=5.0)
FAR = dict(EARLY, stop="distance_to_goal_unchanged")
GO, STAND = [[0.14, 0.0, 0.0]] * 8, [[0.0, 0.0, 0.0]] * 8


def jsonl(p: Path, rows) -> Path:
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return p


class Base(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)
        self.cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        self.ids = [f"{i:04d}_1_1" for i in range(30)]
        (self.d / "ids.txt").write_text("\n".join(self.ids) + "\n")
        self.cfg["rooms"]["ids_sha256"] = C.sha256_file(self.d / "ids.txt")
        route = {"path_raster_world_x": [0.0, 10.0], "path_raster_world_y": [0.0, 0.0]}
        p = mock.patch.object(D.TT, "gn_matrix_rows", lambda _: {e: route for e in self.ids})
        p.start()
        self.addCleanup(p.stop)

    def call(self, cmd, **args):
        (self.d / "c.yaml").write_text(yaml.safe_dump(self.cfg))
        out, buf = self.d / f"{cmd}.json", io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = D.main([cmd, "--config", str(self.d / "c.yaml"), "--out", str(out), *[x for k, v in args.items() for x in (f"--{k}", str(v))]])
        last = buf.getvalue().splitlines()[-1]
        rep = json.loads(out.read_text())
        self.assertEqual(last, rep["result"])
        self.assertNotIn("_1_1", buf.getvalue() + out.read_text())
        self.assertEqual(rc, D.EXIT[last.split(":")[0].split()[1]])
        return last

    def run_folder(self, kinds, sha=OLD, name="run", condition="intact", asked=30, step=0.14, turn=0.0, framed=30, jumps=0, frames=3):
        d = self.d / name
        d.mkdir(exist_ok=True)
        eps = [k for k, n in kinds for _ in range(n)]
        jsonl(d / "rung1_episodes.jsonl", [dict(k, id=e) for e, k in zip(self.ids, eps)])
        jsonl(d / "stope_client_frames.jsonl", [{"episode_id": e, "frame": k, "eye": [step * k + 0.7 * (i < jumps and k == frames - 1), 0.0, 1.3], "forward": [math.cos(k * math.radians(turn)), math.sin(k * math.radians(turn)), 0.0]}
                                                for i, e in enumerate(self.ids[:framed]) for k in range(frames)])
        jsonl(d / "stope_client_queries.jsonl", [{"episode_id": e, "condition": condition} for e in self.ids[:asked]])
        (d / "stope_server_install.json").write_text(json.dumps({"install": {"trained_weights": {"sha256": sha}}}))
        return d

    def rooms(self, cmd, kinds, sha=OLD, folder=None, **more):
        return self.call(cmd, run=self.run_folder(kinds, sha, **(folder or {})), ids=self.d / "ids.txt", gn=self.d / "x.parquet", **more)


class Rooms(Base):
    def test_premature_needs_all_three(self):
        self.assertTrue(D.premature("chunk_low_translation", 4.9, 10, 3.1))
        for x in (("distance_to_goal_unchanged", 4.9, 10, 3.1), ("chunk_low_translation", 5.0, 10, 3.1), ("action_near_zero", 4.9, 10, 3.0)):
            self.assertFalse(D.premature(*x))

    def test_a0_bar(self):
        self.assertEqual(self.rooms("a0", [(EARLY, 15), (LATE, 15)]), "A0 PASS")
        self.assertIn("A0 MISS: the problem does not show in these rooms", self.rooms("a0", [(EARLY, 14), (FAR, 16)]))

    def after(self, kinds, before=20, sha=NEW, weights=NEW, measured=OLD, changed="", **k):
        p, c = self.d / "a0r.json", self.cfg["rooms"]
        p.write_text(json.dumps({"premature": before, "weights_sha256": measured, "ids_sha256": c["ids_sha256"], "own_stops_more_than_3_m_from_the_goal": 19}))
        c.update(before_file=str(p), before_sha256=C.sha256_file(p))
        p.write_text(p.read_text() + changed)
        return self.rooms("a1", kinds, sha, weights=weights, **k)

    def test_a1_bars(self):
        fixed, stops = D.SAYS["A1"], D.SAYS["A1_STOPS"]
        self.assertEqual(self.after([(EARLY, 9), (GOOD, 6), (LATE, 15)]), "A1 PASS")
        self.assertEqual(self.after([(EARLY, 7), (GOOD, 3), (HARNESS, 3), (LATE, 17)], before=15), "A1 PASS")
        for kinds, before, says, quiet in (([(EARLY, 10), (GOOD, 20)], 30, fixed, stops), ([(EARLY, 8), (GOOD, 22)], 15, fixed, stops), ([(EARLY, 7), (GOOD, 23)], 13, fixed, stops),
                                           ([(EARLY, 5), (GOOD, 5), (LATE, 20)], 20, stops, fixed),
                                           ([(GOOD, 9), (HARNESS, 10), (LATE, 11)], 20, stops, fixed)):
            r = self.after(kinds, before)
            self.assertTrue(r.startswith("A1 MISS"), r)
            self.assertIn(says, r)
            self.assertNotIn(quiet, r)
        self.assertEqual(self.after([(EARLY, 6), (GOOD, 24)], before=13), "A1 PASS")
        rep = json.loads((self.d / "a1.json").read_text())
        self.assertEqual((rep["premature_allowed"], rep["says"]), (6, "own stops more than 3 m from the goal: 6 of 30, 19 before"))
        both = self.after([(EARLY, 30)])
        self.assertTrue(fixed in both and stops in both)

    def test_nothing_incomplete_or_mixed_up_is_read(self):
        good = [(EARLY, 5), (GOOD, 25)]
        self.assertEqual(self.after(good), "A1 PASS")
        for r in (self.after(good, sha=OLD), self.after(good, sha="c" * 64), self.after(good, sha=OLD, weights=OLD), self.after(good, weights=""),
                  self.after(good, folder=dict(condition="off")), self.after(good, folder=dict(asked=29)), self.rooms("a0", [(EARLY, 30)], folder=dict(condition="swapped")),
                  self.after(good, changed=" "), self.after(good, measured=NEW), self.after([(EARLY, 5), (GOOD, 24)]),
                  self.after([(EARLY, 29), (dict(EARLY, distance_to_goal=float("nan")), 1)]), self.rooms("a0", [(EARLY, 30)], NEW)):
            self.assertIn(" BROKEN: ", r)
        (self.d / "ids.txt").write_text("\n".join(self.ids[::-1]) + "\n")
        self.assertIn(" BROKEN: ", self.rooms("a0", [(EARLY, 30)]))


    def test_a_pass_decoded_with_other_statistics_is_broken(self):
        kinds = [(EARLY, 30)]
        for f in (dict(step=0.249), dict(turn=13.2), dict(turn=-13.9), dict(step=0.0)):
            self.assertEqual(self.rooms("a0", kinds, folder=f), "A0 PASS")
        for f in (dict(step=0.251), dict(turn=13.3), dict(turn=-14.0)):
            self.assertIn("A0 BROKEN: more than 1% of the steps are beyond", self.rooms("a0", kinds, folder=f))
        self.assertIn("A1 BROKEN: more than 1% of the steps are beyond", self.after([(EARLY, 5), (GOOD, 25)], folder=dict(step=0.35)))
        for f in (dict(framed=29), dict(step=float("nan")), dict(framed=0), dict(frames=1)):
            self.assertIn("A0 BROKEN", self.rooms("a0", kinds, folder=f))

    def test_a_few_odd_jumps_are_reported_and_do_not_break_the_pass(self):
        for jumps, says in ((3, "A0 PASS"), (4, "A0 BROKEN")):
            self.assertIn(says, self.rooms("a0", [(EARLY, 30)], folder=dict(jumps=jumps, frames=11)))
            if jumps == 3:
                rep = json.loads((self.d / "a0.json").read_text())
                self.assertEqual((rep["executed_steps"], rep["steps_beyond_a_limit"], rep["episodes_with_a_step_beyond"]), (300, 3, 3))
                self.assertEqual([x["step_m"] for x in rep["sizes_beyond"]], [0.84] * 3)
                self.assertAlmostEqual(rep["largest_step_m"], 0.84)


class Drive(Base):
    def drive(self, steps, teacher=(), log=True):
        d = self.d / "T"
        d.mkdir(exist_ok=True)
        x = [0.0]
        for s in steps:
            x.append(x[-1] + s)
        jsonl(d / "stope_client_frames.jsonl", [{"episode_id": "0001_1_1", "frame": k, "eye": [v, 0.0, 1.3], "forward": [1.0, 0.0, 0.0]} for k, v in enumerate(x)])
        (d / D.TEACHER_STEPS).unlink(missing_ok=True)
        if log:
            jsonl(d / D.TEACHER_STEPS, [{"episode_id": "0001_1_1", "frame": k} for k in teacher])
        return self.call("drive", run=d)

    def test_the_bar_counts_the_models_own_steps(self):
        self.assertEqual(self.drive([0.14] * 99 + [0.3]), "DRIVE PASS")
        self.assertIn("DRIVE BROKEN: 2 of the 100 steps the model drove are above 0.25 m", self.drive([0.14] * 98 + [0.3] * 2))
        self.assertEqual(self.drive([0.14] * 98 + [0.3] * 2, teacher=[98, 99]), "DRIVE PASS")
        self.assertIn("2 of the 50 steps", self.drive([0.14] * 98 + [0.3] * 2, teacher=range(50)))

    def test_nothing_to_read_is_broken(self):
        for k in (dict(steps=[]), dict(steps=[0.14] * 9, teacher=range(9)), dict(steps=[0.14] * 9, log=False), dict(steps=[0.14, float("nan")])):
            self.assertIn("DRIVE BROKEN", self.drive(**k))


class Gate(Base):
    def read(self, step=5, ps="decision", measured=NEW, steps=None, weights=NEW, losses="x"):
        jsonl(self.d / "losses.jsonl", ["x"])
        sha = C.sha256_file(self.d / "losses.jsonl")
        (self.d / "losses_summary.json").write_text(json.dumps({"weights": {"sha256": measured}}))
        r = {"step": step, "reading": "words", "interval": {"mean": -0.1}}
        (self.d / "t.json").write_text(json.dumps({"primary_set": ps, ps: {"intact_minus_swapped": r, "n_samples": 5, "n_scenes": 4},
                                                   "inputs": {"losses_sha256": sha if losses == "x" else losses, "steps_sha256": steps or self.cfg["gate"]["steps_sha256"]}}))
        return self.call("gate", targeted=self.d / "t.json", losses=self.d, weights=weights)

    def test_a_reading_of_other_weights_losses_or_samples_is_broken(self):
        self.assertEqual(self.read(), "GATE PASS")
        for k in (dict(measured=OLD), dict(measured=OLD, weights=OLD), dict(losses="0" * 64), dict(steps="0" * 64)):
            self.assertIn("GATE BROKEN", self.read(**k))

    def test_only_reading_5_passes(self):
        for step in range(1, 6):
            for ps, ok in (("decision", True), ("control", False)):
                got = self.read(step, ps)
                self.assertTrue(got.startswith(("GATE PASS" if step == 5 else "GATE MISS: " + D.SAYS["GATE"]) if ok else "GATE BROKEN"), got)
        self.assertEqual(self.call("gate", targeted=self.d / "none.json", losses=self.d, weights=NEW), "GATE BROKEN: FileNotFoundError")


class OpenLoop(Base):
    def folder(self, name, stops, way, sampler="S2", digest="d", drop=0, sha=NEW, short=None):
        d = self.d / name
        d.mkdir(exist_ok=True)
        rows = [{"episode": f"{i:04d}_1_1", "step": 0, "condition": "intact", "input_sha256": digest,
                 "actions": STAND if i < stops or 170 <= i < 170 + way else GO} for i in range(510)]
        if short is not None:
            rows[0]["actions"] = short
        jsonl(d / "actions.jsonl", rows[drop:])
        (d / "actions_summary.json").write_text(json.dumps({"sampler": {"name": sampler}, "weights": {"sha256": sha}}))
        return d

    def read(self, before=(150, 8), after=(133, 17), sha0=OLD, **k):
        starts = jsonl(self.d / "s.jsonl", [{"episode": f"{i:04d}_1_1", "step": 0, "set": "stop_check", "kind": D.KINDS[i >= 170]} for i in range(510)])
        self.cfg["open_loop"]["starts_sha256"] = C.sha256_file(starts)
        return self.call("b", before=self.folder("b0", *before, sha=sha0), after=self.folder("b1", *after, **k), starts=starts, weights=NEW)

    def test_bars_and_refusals(self):
        self.assertEqual(self.read(), "B PASS")
        self.assertIn("18 of 340 starts on the way", self.read(after=(133, 18)))
        self.assertIn("fell by 10.6 points", self.read(after=(132, 0)))
        for k in (dict(sampler="S1"), dict(digest="e"), dict(drop=1), dict(sha=OLD), dict(sha0=NEW), dict(sha0=NEW, sha=OLD), dict(short=[]), dict(short=GO[:7])):
            self.assertIn("B BROKEN", self.read(**k))

    def test_a_block_that_ends_the_episode(self):
        self.assertFalse(D.ends_episode(GO))
        self.assertTrue(D.ends_episode([[0.018, 0.0, 0.1]] * 8))
        self.assertTrue(D.ends_episode(GO[:7] + [[0.0005, 0.0005, 0.001]]))
        self.assertFalse(D.ends_episode(GO[:7] + [[0.0, 0.0, 0.01]]))


class RuleFour(Base):
    def gate(self, kinds, n=10, first_three=True, routes=True):
        ids = self.ids[:n]
        (self.d / "i.txt").write_text("\n".join(ids))
        d = self.run_folder(kinds)
        buf, out = io.StringIO(), self.d / "p.json"
        with mock.patch.object(P, "read", lambda *a: {"passed": first_three, "reasons": [] if first_three else ["rule 2"]}), contextlib.redirect_stdout(buf):
            rc = P.main(["--config", str(CONFIG), "--run", str(d), "--ids", str(self.d / "i.txt"), "--out", str(out)] + (["--routes", "x"] if routes else []))
        return rc, buf.getvalue().splitlines()[-1], json.loads(out.read_text())["rule_4"]

    def test_the_fourth_rule(self):
        self.assertEqual(self.gate([(EARLY, 3), (GOOD, 7)])[:2], (0, "PLUMBING PASS"))
        self.assertEqual(self.gate([(EARLY, 4), (GOOD, 6)])[:2], (7, "EARLY STOP: the early stop is back in the development rooms"))
        self.assertEqual(self.gate([(EARLY, 4), (GOOD, 6)], first_three=False)[:2], (5, "PLUMBING FAIL: rule 2"))
        self.assertEqual(self.gate([(EARLY, 10)], routes=False), (0, "PLUMBING PASS", "not asked for"))
        for rc, line, _ in (self.gate([(GOOD, 9)], n=9), self.gate([(GOOD, 9)])):
            self.assertEqual(rc, 5)
            self.assertIn("PLUMBING FAIL: rule 4", line)


class Plan(unittest.TestCase):
    def test_the_configs_bars_are_the_plans(self):
        c = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        r, o = c["rooms"], c["open_loop"]
        self.assertEqual((r["episodes"], r["premature_before_min"], r["premature_after_max"], r["premature_after_max_share_of_before"],
                          r["came_near_min"], r["own_success_min_share"], c["gate"]["reading"]), (30, 15, 9, 0.5, 6, 0.5, 5))
        self.assertEqual((o["teacher_stops"], o["on_the_way"], o["on_the_way_ends_max"], o["teacher_stops_share_drop_max"], o["sampler"]), (170, 340, 17, 0.10, "S2"))
        self.assertEqual((P.EARLY_MAX, P.EARLY_OF), (3, 10))
        served = yaml.safe_load((EXP / "config-eval-fs1.yaml").read_text(encoding="utf-8"))["server"]["trained_weights"]
        self.assertEqual(r["weights_before_sha256"], served["sha256"])
        steps = yaml.safe_load((EXP / "config-targeted.yaml").read_text(encoding="utf-8"))["targeted"]["steps_sha256"]
        self.assertEqual(c["gate"]["steps_sha256"], steps)


if __name__ == "__main__":
    unittest.main()
