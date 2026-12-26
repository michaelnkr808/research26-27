"""Tests of the capped loop from our own starts (walk_cap.py, side_loop.py, side_loop_blocks/passes.sh). The whole chain on real starts is
side_loop_dryrun.py. Run from this folder: /opt/homebrew/bin/python3.11 -m unittest test_side_loop"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

import yaml

import side_loop as SL
import walk_cap as W

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
CONDITIONS = ("intact", "swapped", "off")


def start(name, side=1, part="beside", azimuth=60, kind="development"):
    return {"episode_id": name, "set": kind, "scene": name.rsplit("_", 1)[0], "part": part, "side": side, "azimuth": side * azimuth,
            "eye": [0.0, 0.0, 1.3], "forward": [1.0, 0.0, 0.0]}


def places(turn_deg, metres, step=0.125):
    a = math.radians(turn_deg)
    return [([k * step * math.cos(a), k * step * math.sin(a), 1.3], [math.cos(a), math.sin(a), 0.0] if k else [1.0, 0.0, 0.0]) for k in range(int(round(metres / step)) + 1)]


def files(folder: Path, condition: str, walks: dict, seed=1140, mesh="repair", side=1, sound="w"):
    """One pass's logs: walks is {episode: (turn in degrees, metres, how it ended)}."""
    d = folder / "runs" / "T"
    d.mkdir(parents=True)
    out = {k: [] for k in ("rung1_episodes", "stope_client_frames", "stope_render_frames", "stope_client_queries", "stope_server_queries")}
    for e, (turn, metres, stop) in walks.items():
        f = places(turn, metres)
        for k, (eye, ahead) in enumerate(f):
            out["stope_client_frames"].append({"episode_id": e, "frame": k, "eye": eye, "forward": ahead})
            out["stope_render_frames"].append({"episode_id": e, "frame": k, "lateral_deg": 60.0 * side, "true_side": side, **({"mesh_rule": mesh} if k == 0 else {})})
        for q in range(8 if stop == W.QUERIED else math.ceil((len(f) - 1) / 8) or 1):
            key = f"{e}/{q}"
            out["stope_client_queries"].append({"episode_id": e, "query_index": q, "frame_index": min(8 * q, len(f) - 1), "window_sha256": f"{sound}{e}", "tokens_sha256": key, "feats_sha256": key,
                                                "frame_is_step": True, "frames_match": True, "condition": condition})
            out["stope_server_queries"].append({"session_id": e, "query_index": q, "frame_index": min(8 * q, len(f) - 1), "sha_sent": key, "sha_received": key, "feats_sha_sent": key,
                                                "feats_sha_received": key, "consumed": True, "noise_seed": seed})
        if stop:
            out["rung1_episodes"].append({"id": e, "stop": stop})
    for k, rows in out.items():
        (d / f"{k}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


class Tmp(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)

    def call(self, *argv):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            rc = SL.main([str(x) for x in argv])
        return rc, out.getvalue()


# ----------------------------------------------------------------------------- the cap
class Cap(unittest.TestCase):
    def world(self, step_m=0.15, actions=8):
        session = types.SimpleNamespace(frame=-1, eye=None)

        def add_frame(agent, sim):
            session.frame, session.eye = session.frame + 1, list(agent.place)
        session.add_frame = add_frame
        cap = W.Cap(session)

        class RemoteNavAgent:
            def __init__(self):
                self.place, self.query_count, self.pending_actions, self.episode_stop_reason = [0.0, 0.0, 1.3], 0, [], None

            def act(self, observations, info):
                if not self.pending_actions:
                    self.query_count += 1
                    self.pending_actions = [step_m] * actions
                return {"go": self.pending_actions.pop(0)}
        with contextlib.redirect_stderr(io.StringIO()):
            W.wrap_agent(types.SimpleNamespace(RemoteNavAgent=RemoteNavAgent), cap)
        return session, cap, RemoteNavAgent()

    def drive(self, session, agent, steps=200):
        for k in range(steps):
            session.add_frame(agent, None)
            a = agent.act({}, {})
            if "go" not in a:
                self.assertEqual(a, {"action": 0})
                return k
            agent.place[0] += a["go"]
        self.fail("no end")

    def test_the_walk_ends_at_the_frame_that_reaches_two_metres(self):
        s, _, a = self.world()
        self.assertEqual(self.drive(s, a), 14)
        self.assertEqual((a.episode_stop_reason, a.query_count, s.frame), (W.WALKED, 2, 14))

    def test_the_eighth_querys_actions_are_carried_out(self):
        s, _, a = self.world(step_m=0.02)
        self.assertEqual(self.drive(s, a), 64)
        self.assertEqual((a.episode_stop_reason, a.query_count), (W.QUERIED, 8))

    def test_a_new_episode_starts_from_zero(self):
        s, c, a = self.world()
        self.drive(s, a)
        s.frame, b = -1, type(a)()
        self.assertEqual(self.drive(s, b), 14)
        self.assertEqual(len(c.eyes), 15)

    def test_a_ninth_query_or_a_lost_frame_stops_the_client(self):
        s, _, a = self.world()
        s.add_frame(a, None)
        a.query_count = 9
        with self.assertRaises(RuntimeError):
            a.act({}, {})
        s.frame += 1
        with self.assertRaises(RuntimeError):
            a.act({}, {})

    def test_the_hook_arms_the_cap_before_the_clients_own(self):
        text = (HERE / "stope_client_hook" / "sitecustomize.py").read_text(encoding="utf-8")
        self.assertLess(text.index("walk_cap.install(session)"), text.index("stope_client.install(session)"))


# ----------------------------------------------------------------------------- the starts
class Starts(Tmp):
    ROW = {"scene": "s_1", "trajectory_id": 7, "label_ins_id": "44", "start_world_x": 0.0, "start_world_y": 0.0, "start_facing_unit_dx": 1.0, "start_facing_unit_dy": 0.0,
           "start_facing_heading_degrees": 0.0, "path_raster_world_x": [0.0, 1.0], "path_raster_pixel_x": [3, 4]}

    def inputs(self, levels):
        import pyarrow as pa
        import pyarrow.parquet as pq
        i = self.d / "in"
        (i / "poses/poses").mkdir(parents=True)
        (i / "inputs.json").write_text(json.dumps({"gain_db": -13.4}), encoding="utf-8")
        rows, windows = [], []
        for k, level in enumerate(levels):
            e = f"s_1_{900001 + k}"
            rows.append({**start(e), "donor": "s_1_7", "target": "44", "distance_m": 3.0, "start_yaw_world_deg": 90.0})
            (i / "poses/poses" / f"{e}.json").write_text(json.dumps({"world_xy": [[1.5, -2.5]], "frames": [{"gs_eye": [0.0, 0.0, 1.3], "gs_forward": [1.0, 0.0, 0.0]}]}), encoding="utf-8")
            windows += [{"episode_id": e, "k": 0, "level_dbfs": level, "newest_dbfs": level}, {"episode_id": e, "k": 1, "level_dbfs": -200.0, "newest_dbfs": -200.0}]
        (i / "starts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows + [{**start("t_1_1", kind="train")}]), encoding="utf-8")
        (self.d / "w.jsonl").write_text("".join(json.dumps(r) + "\n" for r in windows), encoding="utf-8")
        pq.write_table(pa.Table.from_pylist([self.ROW, {**self.ROW, "trajectory_id": 8}]), self.d / "gn.parquet")
        return ("starts", "--inputs", i, "--windows", self.d / "w.jsonl", "--gn-matrix", self.d / "gn.parquet", "--set", "development", "--out-dir", self.d / "out")

    def test_inaudible_starts_are_left_out_and_the_rest_become_rows(self):
        import pyarrow.parquet as pq
        argv = self.inputs([-30.0, -90.0, -30.0])
        self.assertEqual(self.call(*argv)[0], 0)
        c = json.loads((self.d / "out/counts.json").read_text(encoding="utf-8"))
        self.assertEqual((c["starts"], c["not_audible"], c["driven"]), (3, 1, 2))
        rows = pq.read_table(self.d / "out/starts.parquet").to_pylist()
        self.assertEqual([f"{r['scene']}_{r['trajectory_id']}" for r in rows], (self.d / "out/ids.txt").read_text(encoding="utf-8").split())
        self.assertEqual({r["trajectory_id"] for r in rows}, {900001, 900003})
        self.assertEqual((rows[0]["start_world_x"], rows[0]["start_world_y"], rows[0]["start_facing_heading_degrees"]), (1.5, -2.5, 90.0))
        self.assertAlmostEqual(rows[0]["start_facing_unit_dy"], 1.0)
        self.assertEqual((rows[0]["path_raster_world_x"], rows[0]["path_raster_pixel_x"], rows[0]["label_ins_id"]), ([0.0, 1.0], [3, 4], "44"))
        with self.assertRaises(SystemExit):
            self.call(*argv)

    def test_a_start_without_a_render_or_with_another_object_is_refused(self):
        argv = self.inputs([-30.0])
        (self.d / "w.jsonl").write_text("", encoding="utf-8")
        with self.assertRaises(SystemExit):
            self.call(*argv)
        with self.assertRaises(SystemExit):
            SL.bench_row(self.ROW, {"target": "45", "start_yaw_world_deg": 0.0, "episode_id": "s_1_9"}, {"world_xy": [[0, 0]]})

    def test_only_the_file_and_the_order_change_in_gn_benchs_settings(self):
        base = {"EVAL": {"STALL_PATIENCE": 16}, "TASK_CONFIG": {"DATASET": {"DATA_PATH": "a", "TYPE": "GN_Matrix"}, "ENVIRONMENT": {"ITERATOR_OPTIONS": {"SHUFFLE": True}}}}
        got = SL.exp_config(copy.deepcopy(base), Path("/x/starts.parquet"))
        base["TASK_CONFIG"]["DATASET"]["DATA_PATH"], base["TASK_CONFIG"]["ENVIRONMENT"]["ITERATOR_OPTIONS"]["SHUFFLE"] = "/x/starts.parquet", False
        self.assertEqual(got, base)


# ----------------------------------------------------------------------------- the check and the reading
class Reading(Tmp):
    def starts(self, n=40, parts=SL.PARTS):
        s = [start(f"s_{k}_{k}", part=parts[k % len(parts)], azimuth=(60, 135)[k % 2]) for k in range(n)]
        (self.d / "starts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in s), encoding="utf-8")
        return [r["episode_id"] for r in s]

    def read(self):
        rc, out = self.call("read", "--root", self.d, "--starts", self.d / "starts.jsonl", "--out", self.d / "r.json")
        return rc, out, json.loads((self.d / "r.json").read_text(encoding="utf-8"))

    def whole(self, intact, swapped, off, **k):
        ids = self.starts(**k)
        for c, w in zip(CONDITIONS, (intact, swapped, off)):
            files(self.d / c, c, {e: w(i) for i, e in enumerate(ids)})
        return self.read()

    LEFT, RIGHT = (30, 2.125, W.WALKED), (-30, 2.125, W.WALKED)

    def test_a_follower_passes_and_may_claim(self):
        rc, _, r = self.whole(lambda i: self.LEFT, lambda i: self.RIGHT, lambda i: (self.LEFT, self.RIGHT)[i // 2 % 2])
        self.assertEqual(rc, 0)
        self.assertEqual(r["claim"], "two-ear sound makes the robot head toward the source (beside or behind to one side)")
        self.assertEqual((r["primary"]["intact_minus_exchanged"]["mean"], r["against_off"]["intact_minus_off"]["mean"]), (1.0, 0.5))
        self.assertIn("off", r["against_off"]["reached"])
        self.assertEqual(r["secondary_side_after_the_first_block"]["exchanged"]["toward"], 0)
        self.assertEqual(r["reading"], "the development reading")

    def test_without_a_gain_over_silence_only_the_side_is_claimed(self):
        r = self.whole(lambda i: self.LEFT, lambda i: self.RIGHT, lambda i: self.LEFT)[2]
        self.assertIn("no gain over silence is shown", r["claim"])

    def test_a_gain_over_silence_alone_claims_nothing_about_the_ears(self):
        r = self.whole(lambda i: self.LEFT, lambda i: self.LEFT, lambda i: self.RIGHT)[2]
        self.assertEqual(r["claim"], "no claim about the ears")

    def test_one_part_alone_is_named(self):
        r = self.whole(lambda i: self.LEFT, lambda i: (self.RIGHT, self.LEFT)[i % 2], lambda i: self.RIGHT)[2]
        self.assertIn("(beside)", r["claim"])
        r = SL.where({p: {"starts": 5, "intact_minus_exchanged": {"lo": 0.0}} for p in SL.PARTS})
        self.assertIn("in no part alone", r)

    def test_stops_do_not_pass_as_a_heading(self):
        r = self.whole(lambda i: (self.LEFT, self.RIGHT)[i // 2 % 2], lambda i: (30, 1.0, "chunk_low_translation") if i % 5 else (self.LEFT, self.RIGHT)[i // 2 % 2],
                       lambda i: self.RIGHT)[2]
        self.assertIn("heading not shown", r["primary"]["sentence"])
        self.assertFalse(r["claim"].startswith("two-ear") or r["claim"].startswith("the side"))

    def test_why_a_walk_did_not_reach_two_metres(self):
        ends = [(30, 1.0, "chunk_low_translation"), (-30, 1.0, "distance_to_goal_unchanged"), (30, 0.25, "action_near_zero"), (30, 1.5, W.QUERIED)]
        r = self.whole(lambda i: self.LEFT, lambda i: ends[i % 4], lambda i: self.LEFT)[2]
        self.assertEqual(r["ends"]["exchanged"], {"reached_2_m": 0, "not_reached": {"predicted stop": 20, "blocked path": 10, "query cap": 10},
                                                  "reached_by_the_side_walked": {"toward the source": [0, 20], "away from it": [0, 10]}, "ended_before_0.5_m": 10})
        self.assertEqual(r["side_at_the_end_of_walks_that_ended_early"]["exchanged"]["toward"], 20)

    def test_a_start_that_failed_once_is_left_out_of_all_three(self):
        ids = self.starts()
        for c in CONDITIONS:
            files(self.d / c, c, {e: self.LEFT if not (c == "off" and i == 3) else (30, 1.0, None) for i, e in enumerate(ids)})
        rc, _, r = self.read()
        self.assertEqual((rc, r["read"], r["left_out_because_a_condition_did_not_run"]), (0, 39, 1))
        files(self.d / "off-resume1", "off", {ids[3]: self.LEFT})
        self.assertEqual(self.read()[2]["read"], 40)

    def refused(self, why, **k):
        ids = self.starts(4)
        for c in CONDITIONS:
            files(self.d / c, c, {e: self.LEFT for e in ids}, **(k if c == "off" else {}))
        rc, out, r = self.read()
        self.assertEqual(rc, 6)
        self.assertIn(why, out)
        self.assertNotIn("primary", r)

    def test_another_noise_is_not_read(self):
        self.refused("noise seed", seed=7)

    def test_a_seed_that_was_not_logged_is_not_read(self):
        self.refused("noise seed", seed=None)

    def test_the_old_mesh_is_not_read(self):
        self.refused("repaired mesh", mesh="old")

    def test_another_sound_at_the_start_is_not_read(self):
        self.refused("another sound", sound="x")

    def test_a_source_on_the_other_side_is_not_read(self):
        self.refused("not on the start's side", side=-1)

    def test_what_makes_a_walk_unreadable(self):
        ids = self.starts(1)
        s = start(ids[0])

        def why(walk, change=lambda ep: None, at=s):
            with tempfile.TemporaryDirectory() as t:
                files(Path(t) / "intact", "intact", {ids[0]: walk})
                ep = SL.load(Path(t), "intact")["episodes"][ids[0]]
            change(ep)
            return SL.episode_problems(ep, at)
        self.assertEqual(why(self.LEFT), [])
        self.assertEqual(why((30, 1.0, W.QUERIED)), [])
        self.assertIn("another place", why(self.LEFT, at={**s, "eye": [0.06, 0.0, 1.3]})[0])
        self.assertIn("another place", why(self.LEFT, at={**s, "forward": [1.0, 0.002, 0.0]})[0])
        self.assertIn("the end is not the cap's", why((30, 3.0, "chunk_low_translation")))
        self.assertIn("the end is not the cap's", why((30, 1.0, W.WALKED)))
        self.assertIn("ended by evaluation_step_limit", why((30, 1.0, "evaluation_step_limit")))
        self.assertEqual(why(self.LEFT, lambda ep: ep["frames"].pop(3)), ["frames missing"])
        self.assertEqual(why(self.LEFT, lambda ep: ep["queries"].pop(0)), ["queries missing"])
        self.assertIn("the query cap before the last query", why((30, 1.0, W.QUERIED), lambda ep: ep["queries"].pop()))

    def test_the_server_logs_the_noise_seed(self):
        import stope_server as SV
        scfg = yaml.safe_load((EXP / "config-train-fs1.yaml").read_text(encoding="utf-8"))
        rt = SV.Runtime(scfg, "T", self.d / "s")
        import numpy as np
        import stope_lib as L
        rt.on_request({"endpoint": "infer", "session_id": "e", **L.wire_payload(np.zeros((10, 768), np.float32), 1.0, 0, 0, feats=np.zeros((10, 192), np.float32))})
        counts = {"forwards_with_audio": 0}
        rt.forward(types.SimpleNamespace(seed=1140, stopa_audio=types.SimpleNamespace(counts=counts)), lambda *a, **k: counts.update(forwards_with_audio=1), None, {})
        rt.close()
        self.assertEqual(json.loads((self.d / "s/stope_server_queries.jsonl").read_text(encoding="utf-8"))["noise_seed"], 1140)


# ----------------------------------------------------------------------------- the passes and the launcher
class Passes(Tmp):
    def run_it(self, change=None, twice=False):
        """passes.sh with a stand-in that copies prepared logs in stope_run.sh's place."""
        ids = [start(f"s_{k}_{k}")["episode_id"] for k in range(6)]
        D, ready = self.d / "D", self.d / "ready"
        D.mkdir()
        (D / "starts.jsonl").write_text("".join(json.dumps(start(e)) + "\n" for e in ids), encoding="utf-8")
        (D / "ids.txt").write_text("".join(e + "\n" for e in ids), encoding="utf-8")
        for f in ("starts.parquet", "exp-config.yaml"):
            (D / f).write_text("x", encoding="utf-8")
        w = Reading.LEFT
        files(ready / "first" / "intact", "intact", {e: w for e in ids[:4]})
        for c in CONDITIONS:
            files(ready / c, c, {e: w for e in (ids[:5] if twice and c == "off" else ids)})
        if twice:
            files(ready / "off-resume1", "off", {ids[5]: w})
        if change:
            change(ready)
        (self.d / "pass.sh").write_text('while [ $# -gt 0 ]; do [ "$1" != --run-root ] || R=$2; shift; done\ncp -R "$READY${R#$ROOT}/runs" "$R/runs"\n', encoding="utf-8")
        cfg = yaml.safe_load((EXP / "config-eval-fs1.yaml").read_text(encoding="utf-8"))
        cfg["rental"] = {}
        (self.d / "c.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        root = self.d / "R"
        r = subprocess.run(["bash", str(HERE / "side_loop_blocks/passes.sh"), str(root), str(D), str(self.d / "c.yaml"), "x", "--"], capture_output=True, text=True,
                           env={**os.environ, "SIDE_PY": sys.executable, "SIDE_PASS": str(self.d / "pass.sh"), "READY": str(ready), "ROOT": str(root)})
        return r.returncode, r.stdout + r.stderr, root

    def test_three_clean_passes_are_read(self):
        rc, out, root = self.run_it()
        self.assertEqual(rc, 0, out)
        self.assertTrue((root / "read.json").exists())
        self.assertNotIn("once more", out)

    def test_a_cut_pass_is_driven_once_more(self):
        rc, out, root = self.run_it(twice=True)
        self.assertEqual(rc, 0, out)
        self.assertIn("off: 1 starts without an outcome, once more", out)
        self.assertEqual(json.loads((root / "read.json").read_text(encoding="utf-8"))["read"], 6)

    def test_a_pass_that_is_not_clean_ends_the_run(self):
        def old_mesh(ready):
            p = ready / "intact/runs/T/stope_render_frames.jsonl"
            p.write_text(p.read_text(encoding="utf-8").replace('"repair"', '"old"'), encoding="utf-8")
        rc, out, root = self.run_it(old_mesh)
        self.assertEqual(rc, 6, out)
        self.assertIn("nothing is read", out)
        self.assertFalse((root / "swapped").exists() or (root / "read.json").exists())

    def test_first_starts_that_do_not_run_end_it_before_the_long_passes(self):
        def lost(ready):
            p = ready / "first/intact/runs/T/rung1_episodes.jsonl"
            p.write_text("".join(p.read_text(encoding="utf-8").splitlines(True)[:3]), encoding="utf-8")
        rc, out, root = self.run_it(lost)
        self.assertEqual(rc, 5, out)
        self.assertFalse((root / "intact").exists())

    def test_the_launcher_takes_the_cap_only_where_it_belongs(self):
        (self.d / "ids").write_text("a_1_1\n", encoding="utf-8")
        (self.d / "exp.yaml").write_text("x: 1\n", encoding="utf-8")
        base = ["bash", str(HERE / "stope_run.sh"), "--run-root", str(self.d / "r"), "--ids", str(self.d / "ids"), "--repo-commit", "c", "--config", str(EXP / "config-eval-side.yaml")]
        audio = [x for k in ("scenes-root", "rlr-root", "hrtf", "sound", "e1-model-dir", "gain-file") for x in (f"--{k}", "x")]
        run = lambda *a: subprocess.run(base + list(a), capture_output=True, text=True).stderr   # noqa: E731
        exp = ["--exp-config", str(self.d / "exp.yaml")]
        self.assertIn("--walk-cap is for T", run("--variant", "R", "--walk-cap"))
        self.assertIn("--walk-cap is for T", run("--variant", "T", *audio, "--walk-cap"))
        self.assertIn("--walk-cap is for T", run("--variant", "T", *audio, *exp, "--walk-cap", "--dagger-root", str(self.d / "dg"), "--cap-min", "5"))
        self.assertNotIn("--walk-cap", run("--variant", "T", *audio, *exp, "--walk-cap"))

    def test_the_config_differs_from_eval_fs1_where_it_should(self):
        a, b = (yaml.safe_load((EXP / f).read_text(encoding="utf-8")) for f in ("config-eval-fs1.yaml", "config-eval-side.yaml"))
        self.assertEqual(b["audio"].pop("mesh_rule"), "repair")
        self.assertEqual({k for k in a if a[k] != b[k]}, {"plan_confirmed", "episodes", "server", "rental"})
        self.assertEqual(b["server"]["trained_weights"]["accepted_paths"], a["server"]["trained_weights"]["accepted_paths"])
        import stopa_common as C
        self.assertIn("server.trained_weights.sha256", C.pending_values(b))


if __name__ == "__main__":
    unittest.main()
