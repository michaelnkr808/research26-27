#!/usr/bin/env python3
"""The capped loop from our own starts, end to end on the Mac, without a simulator, an encoder or a model.

  side_loop_dryrun.py run  --results <results> --check3 <check3_full> --inputs <side-probe-inputs> --n 24 --work <new folder> --out <transcript.txt>
  side_loop_dryrun.py pass ...                 (called by side_loop_blocks/passes.sh in place of stope_run.sh)

Real: side_loop.py, side_loop_blocks/passes.sh, the client's hooks (stope_client.py, walk_cap.py, armed as sitecustomize.py arms them), the render
service's EpisodeAudio, the encoder service with its level-and-phase features, the server's Runtime with the wire keys and its log, the scenes' boxes,
the starts, and the simulator's map as side_starts.py rebuilds it. Made up: the room's response (the ear on the source's side is louder and earlier;
about -20 dBFS at 3 m before the gain, quieter than the real sound in sight, -14, and well above the hiss),
MiDasheng (its tokens hold the two ears' levels), GN0's agent and episode loop (restated from c927781 in a few lines), and the model, which is one of:
  follower  turns toward the louder ear, a coin where it hears nothing
  deaf      a coin from the start's name, the same in every condition
  halting   as deaf, but with exchanged ears it stops before 2 m in every second start
  slow      as deaf, but in steps of 0.03 m, so that every walk ends at the 8th query
The simulator's map is rebuilt from the donor's route, but its corner is fitted to the places the check then compares, so that check cannot fail here;
and nothing blocks the robot, so no stall recovery happens. So the numbers it prints are the made-up model's and say nothing about ours.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import types
import zlib
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path[:0] = [str(HERE), str(EXP.parent / "2026-12-03-encoder-check" / "src")]

import side_starts as S  # noqa: E402
import stopa_common as CM  # noqa: E402
import stope_audio_service as AS  # noqa: E402
import stope_client as SC  # noqa: E402
import stope_lib as L  # noqa: E402
import stope_server as SV  # noqa: E402
import walk_cap as W  # noqa: E402

SR, LOUD = 44100, 2.0
CONFIG = EXP / "config-eval-side.yaml"
MODULES = {
    "GN_Bench/__init__.py": "from side_loop_dryrun import Env\n",
    "GN_Bench/sims/__init__.py": "",
    "GN_Bench/sims/GN_Bench_simulator/__init__.py": "",
    "GN_Bench/sims/GN_Bench_simulator/GN_Bench_simulator.py": "from side_loop_dryrun import render_camera_gsplat, transform_from_world_to_GS\n",
    "gn0/__init__.py": "", "gn0/agents/__init__.py": "", "gn0/remote/__init__.py": "",
    "gn0/remote/client.py": "from side_loop_dryrun import RemoteNavClient\n",
    "gn0/agents/remote.py": "from side_loop_dryrun import RemoteNavAgent\n",
}


# ----------------------------------------------------------------------------- made up: the room, the encoder and the model
class Room:
    """The render service's backend: the source is the target box's centre; the nearer ear is louder and earlier."""

    def __init__(self, scenes: Path):
        self.scenes = scenes

    def open(self, scene, target_ins_id, eye, forward):
        import c3lib
        import geometry
        _, labels = geometry.load_scene_files(self.scenes / scene)
        self.src = c3lib.box_corners(next(x for x in labels if str(x.get("ins_id")) == str(target_ins_id))).mean(axis=0)
        return {"source_gs": self.src.tolist(), "mesh_rule": "repair", "boxes_left_out": 0}

    def ir(self, eye, forward):
        d = AS.s2.source_direction(np.asarray(eye), np.asarray(forward), self.src)
        side = math.sin(math.radians(d["lateral_deg"]))
        out = np.zeros((2, 80))
        for ear, sign in ((0, 1), (1, -1)):
            out[ear, int(round(30 - 15 * sign * side))] = (1 + 0.6 * sign * side) / max(d["distance_m"], 1.0)
        return out, 0.0

    def los(self, eye):
        return True

    def close(self):
        pass


class Levels:
    """In MiDasheng's place: 252 frames of 768 numbers, the first two the ears' levels over the newest second."""

    def run(self, xs, sr):
        t = np.zeros((252, 768), np.float32)
        t[:, :2] = np.sqrt(np.mean(np.asarray(xs[0], dtype=np.float64)[:, -sr:] ** 2, axis=1)) * 1000
        return [{"t1": t}]


class Mind:
    def __init__(self, kind: str, condition: str):
        self.kind, self.condition = kind, condition

    def __call__(self, name: str, query: int, item: dict) -> np.ndarray:
        coin = 1 if zlib.crc32(f"{name}/coin".encode()) % 2 else -1
        left, right = item["tokens"][-1, :2]
        turn = 0.0
        if self.kind == "follower" and item["present"]:
            turn = 0.0 if abs(left - right) < 0.1 * (left + right) else math.copysign(11.0, left - right)
        elif query < 2:
            turn = 11.0 * coin
        if self.kind == "halting" and self.condition == "swapped" and query == 1 and zlib.crc32(f"{name}/halt".encode()) % 2:
            return np.zeros((8, 3))
        a = np.cumsum(np.full(8, math.radians(turn)))
        size = 0.03 if self.kind == "slow" else 0.15
        return np.c_[np.cumsum(size * np.cos(a)), np.cumsum(size * np.sin(a)), a]


# ----------------------------------------------------------------------------- restated: GN-Bench and GN0, as far as the hooks touch them
HERE_NOW = {}


def render_camera_gsplat(gaussians, gs_pos, gs_target):
    return None


def transform_from_world_to_GS(p, affine, meta):
    a = affine
    return np.array([-(a[0] * p[0] + a[1]) + meta[0], -(a[2] * p[1] + a[3]) + meta[1], p[2]], dtype=np.float32)


class Sim:
    def __init__(self, row: dict, meta: tuple):
        self.affine, self.meta = S.simulator_map(row, -5.0, 5.0), meta
        self.place = np.array([row["start_world_x"], row["start_world_y"], 1.3], dtype=np.float32)
        self.yaw = math.radians(row["start_facing_heading_degrees"])

    def get_agent_state(self):
        return types.SimpleNamespace(position=self.place, rotation=[0.0, 0.0, math.sin(self.yaw / 2), math.cos(self.yaw / 2)])

    def render(self):
        import GN_Bench.sims.GN_Bench_simulator.GN_Bench_simulator as G
        ahead = self.place + np.array([math.cos(self.yaw), math.sin(self.yaw), 0.0])
        G.render_camera_gsplat(None, transform_from_world_to_GS(self.place, self.affine, self.meta), transform_from_world_to_GS(ahead.astype(np.float32), self.affine, self.meta))
        return {"rgb": np.zeros((2, 2, 3), np.uint8), "sim": self}


class Env:
    def __init__(self, rows: list, metas: dict):
        self.rows, self.metas, self.k = rows, metas, -1

    def reset(self):
        self.k += 1
        row = self.rows[self.k]
        self.current_episode = types.SimpleNamespace(ref_json=f"{row['scene']}/{row['trajectory_id']}.json", label_info={"ins_id": row["label_ins_id"]})
        self.sim, self.over = Sim(row, self.metas[row["trajectory_id"]]), False
        return self.sim.render()

    def step(self, action: dict):
        if "position" in action:
            self.sim.place, self.sim.yaw = np.array(action["position"], dtype=np.float32), action["yaw"]
        self.over = action.get("action") == 0
        return self.sim.render()


class RemoteNavClient:
    def request(self, payload):
        return HERE_NOW["server"](payload)


class RemoteNavAgent:
    def __init__(self):
        from gn0.remote.client import RemoteNavClient as C
        self.client, self.episode_id = C(), None

    def reset(self, episode_ref, sim=None):
        ref = Path(episode_ref)
        self.episode_id, self.pending_actions, self.pending_action_metadata = f"{ref.parent.name}_{ref.stem}", [], []
        self.query_count, self.step_idx, self.episode_stop_reason, self.frames_since_query = 0, 0, None, []

    def act(self, observations, info):
        self.frames_since_query.append(0)
        sim = observations["sim"]
        if not self.pending_actions:
            got = np.asarray(self.client.request({"endpoint": "infer", "session_id": self.episode_id})["actions"])
            self.query_count, self.frames_since_query = self.query_count + 1, []
            self.base = (sim.place.copy(), sim.yaw)
            if np.hypot(*np.diff(np.r_[np.zeros((1, 3)), got], axis=0)[:, :2].T).sum() < 0.15:
                self.episode_stop_reason = "chunk_low_translation"
                return {"action": 0}
            self.pending_actions = list(got)
        x, y, a = self.pending_actions.pop(0)
        self.step_idx += 1
        (p, yaw), z = self.base, 1.3
        return {"position": [p[0] + math.cos(yaw) * x - math.sin(yaw) * y, p[1] + math.sin(yaw) * x + math.cos(yaw) * y, z], "yaw": yaw + a}

    def make_stall_recovery_action(self, observations, sim, distance):
        raise RuntimeError("the made-up world has no obstacles")


def run_episode(env, agent) -> str:
    obs = env.reset()
    agent.reset(Path(env.current_episode.ref_json), sim=env.sim)
    for _ in range(501):
        if env.over:
            return agent.episode_stop_reason
        obs = env.step(agent.act(obs, {}))
    return "evaluation_step_limit"


# ----------------------------------------------------------------------------- a pass, in stope_run.sh's place
class Direct:
    def __init__(self, handler):
        self.call = lambda op, **args: handler(op, args)


def cmd_pass(a) -> int:
    import pyarrow.parquet as pq
    import scipy.io.wavfile
    inputs, cfg = Path(os.environ["SIDE_DRY_INPUTS"]), yaml.safe_load(a.config.read_text(encoding="utf-8"))
    s2cfg = yaml.safe_load((EXP / cfg["audio"]["step2_config"]).read_text(encoding="utf-8"))
    xcfg = yaml.safe_load((EXP / cfg["audio"]["encoder_check_config"]).read_text(encoding="utf-8"))
    scfg = yaml.safe_load((EXP / "config-train-fs1.yaml").read_text(encoding="utf-8"))
    scfg["audio"]["ear_noise_dbfs"] = cfg["audio"]["ear_noise_dbfs"]
    ids = a.ids.read_text(encoding="utf-8").split()
    bench = yaml.safe_load(a.exp_config.read_text(encoding="utf-8"))["TASK_CONFIG"]
    if bench["ENVIRONMENT"]["ITERATOR_OPTIONS"]["SHUFFLE"] or not a.walk_cap:
        raise SystemExit("not the capped loop's settings")
    rows = {f"{r['scene']}_{r['trajectory_id']}": r for r in pq.read_table(bench["DATASET"]["DATA_PATH"]).to_pylist()}
    asked = {e: json.loads((inputs / "poses/poses" / f"{e}.json").read_text(encoding="utf-8")) for e in ids}
    metas = {}
    for e in ids:
        m, first = S.simulator_map(rows[e], -5.0, 5.0), asked[e]
        w, g = np.array(first["world_xy"]), np.array([f["gs_eye"][:2] for f in first["frames"]])
        metas[rows[e]["trajectory_id"]] = tuple(np.median(g + w * [m[0], m[2]] + [m[1], m[3]], axis=0))
    d = a.run_root / "runs" / "T"
    d.mkdir(parents=True)
    sr, source = scipy.io.wavfile.read(inputs / "telephone.wav")
    source = np.asarray(source, dtype=np.float64)
    source = source / np.abs(source).max() * LOUD
    log = open(d / "stope_render_frames.jsonl", "a", encoding="utf-8", buffering=1)
    ep = AS.EpisodeAudio(Room(inputs / "scenes"), s2cfg, cfg, source if source.ndim == 1 else source.mean(1), log)
    enc = AS.EncoderService(Levels(), cfg["audio"]["gain_db"], scfg["audio"], SR, feats=AS.feature_settings(cfg, xcfg, scfg["audio"]))
    ops = {"start": ep.start, "frame": ep.add_frame, "window": ep.window, "end": ep.end}
    order = a.subset_of.read_text(encoding="utf-8").split() if a.subset_of else None
    session = SC.Session(Direct(lambda op, x: ops[op](**x)), Direct(lambda op, x: enc.tokens(**x)), ids, a.condition, d, 1e-3, features=True, order=order)
    rt, mind = SV.Runtime(scfg, "T", d), Mind(os.environ["SIDE_DRY_MIND"], a.condition)
    head = types.SimpleNamespace(seed=1140, stopa_audio=types.SimpleNamespace(counts={"forwards_with_audio": 0}))

    def served(payload):
        obs = rt.on_request(dict(payload))

        def forward(backbone, action_input, *x, **k):
            head.stopa_audio.counts["forwards_with_audio"] += 1
            tok = action_input[CM.KEY_TOKENS][0].numpy()
            return mind(obs["session_id"], session.query, {"tokens": tok, "present": float(action_input[CM.KEY_PRESENT][0])})
        return {"actions": rt.forward(head, forward, None, {})}

    HERE_NOW["server"] = served
    sys.modules["side_loop_dryrun"] = sys.modules[__name__]
    with tempfile.TemporaryDirectory() as t:
        for name, text in MODULES.items():
            (Path(t) / name).parent.mkdir(parents=True, exist_ok=True)
            (Path(t) / name).write_text(text, encoding="utf-8")
        sys.path.insert(0, t)
        W.install(session)
        SC.install(session)
        import GN_Bench
        from gn0.agents.remote import RemoteNavAgent as Agent
        env, agent = GN_Bench.Env([rows[e] for e in ids], metas), Agent()
        lose = int(os.environ.get("SIDE_DRY_LOSE", 0)) if a.condition == "swapped" and not a.subset_of else 0
        for k, e in enumerate(ids):
            if lose and k == len(ids) - lose:
                print("the made-up crash")
                return 1
            stop = run_episode(env, agent)
            with open(d / "rung1_episodes.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"id": e, "stop": stop}) + "\n")
        session.end_episode("process exit")
    return 0


# ----------------------------------------------------------------------------- the whole run
def cmd_run(a) -> int:
    a.work.mkdir(parents=True)
    rows = [json.loads(x) for x in (a.inputs / "starts.jsonl").read_text(encoding="utf-8").splitlines()]
    dev = [r["episode_id"] for r in rows if r["set"] == "development"]
    windows = a.work / "windows.jsonl"
    windows.write_text("".join(json.dumps({"episode_id": e, "k": 0, "level_dbfs": -30.0 if i < a.n else -120.0, "newest_dbfs": -30.0}) + "\n" for i, e in enumerate(dev)), encoding="utf-8")
    lines, failed, D = [], [], a.work / "starts"

    def say(text):
        lines.append(text)
        print(text, flush=True)

    def run(label, argv, want, **env):
        t0 = time.time()
        r = subprocess.run([str(x) for x in argv], cwd=HERE, capture_output=True, text=True, env={**os.environ, **env})
        out = (r.stdout + r.stderr).strip().splitlines()
        text = "\n".join(out)
        ok = want(r.returncode, text)
        say(f"$ {label}\n  exit {r.returncode} in {time.time() - t0:.0f} s; {'as expected' if ok else 'NOT AS EXPECTED'}")
        for x in [x for x in out if any(k in x for k in ("PASS", "intact against", "CLAIM", "reading:", "ENDED", "go on with them", "driven", "walks finished"))] + ([] if ok else out[-8:]):
            say("  | " + x)
        if not ok:
            failed.append(label)

    say("side_loop: the Mac dry run. Rooms' responses, encoder, simulator and model are made up (see side_loop_dryrun.py).")
    PQ = a.results / "gn-matrix-50a68253/InteriorGS/InteriorGS_test_unseen.parquet"
    run("side_loop.py starts --set development (all but the first ones marked as inaudible)", [sys.executable, "side_loop.py", "starts", "--inputs", a.inputs,
        "--windows", windows, "--gn-matrix", PQ, "--set", "development", "--out-dir", D], lambda rc, o: rc == 0 and f'"driven": {a.n}' in o)
    base = a.work / "test_unseen.yaml"
    base.write_text(yaml.safe_dump({"TASK_CONFIG": {"DATASET": {"DATA_PATH": "x"}, "ENVIRONMENT": {"ITERATOR_OPTIONS": {"SHUFFLE": True}}}}), encoding="utf-8")
    run("side_loop.py exp-config", [sys.executable, "side_loop.py", "exp-config", "--base", base, "--parquet", (D / "starts.parquet").resolve(), "--out", D / "exp-config.yaml"], lambda rc, o: rc == 0)
    filled = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    filled["plan_confirmed"] = "2026-12-26"
    filled["episodes"].update(candidates_file="dry-run", candidates_sha256="0" * 64, n=a.n, candidates_first_n=a.n)
    filled["server"].update(stopa_config="dry-run", stopa_config_sha256="0" * 64, trained_weights={})
    filled["rental"].update(machine="dry-run", disk_gb=0, quote_usd=0.0, stop_after_create_h=0)
    cfg = a.work / "config-eval-side.yaml"
    cfg.write_text(yaml.safe_dump(filled, sort_keys=False), encoding="utf-8")
    fake = a.work / "pass.sh"
    fake.write_text(f'exec "{sys.executable}" "{HERE / "side_loop_dryrun.py"}" pass "$@"\n', encoding="utf-8")
    env = {"SIDE_PY": sys.executable, "SIDE_PASS": str(fake), "SIDE_DRY_INPUTS": str(a.inputs.resolve())}
    for mind, lose, want in (("follower", 0, "CLAIM: two-ear sound makes the robot head toward the source"), ("deaf", 3, "CLAIM: no claim"),
                             ("halting", 0, "CLAIM: no claim"), ("slow", 0, "CLAIM: no claim")):
        root = a.work / mind
        run(f"side_loop_blocks/passes.sh, the made-up model '{mind}'" + (f", the pass with exchanged ears crashes {lose} starts before its end" if lose else ""),
            ["bash", "side_loop_blocks/passes.sh", root, D, cfg, "dry-run", "--"],
            lambda rc, o: rc == 0 and want in o and "PASS NOT CLEAN" not in o and ("go on with them" in o) == bool(lose) and " 0 left out" in o, SIDE_DRY_MIND=mind, SIDE_DRY_LOSE=str(lose), **env)
        if (root / "read.json").exists():
            rep = json.loads((root / "read.json").read_text(encoding="utf-8"))
            if mind == "slow" and [json.loads((root / f"{c}.json").read_text(encoding="utf-8"))["ends"] for c in ("intact", "exchanged", "off")] != [{W.QUERIED: a.n}] * 3:
                failed.append("the walks of the slow model do not all end at the 8th query")
            say("  toward after 2 m: " + ", ".join(f"{c} {rep['toward_after_2_m'][c]['toward']} of {rep['read']}" for c in ("intact", "exchanged", "off"))
                + f"; reached 2 m: " + ", ".join(f"{c} {rep['ends'][c]['reached_2_m']}" for c in ("intact", "exchanged", "off")))
    say("DRY RUN " + ("FAILED: " + "; ".join(failed) if failed else "PASSED"))
    a.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 1 if failed else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    for k in ("--results", "--check3", "--inputs", "--work", "--out"):
        p.add_argument(k, type=Path, required=True)
    p.add_argument("--n", type=int, default=24)
    p = sub.add_parser("pass")
    for k in ("--run-root", "--ids", "--config", "--exp-config"):
        p.add_argument(k, type=Path, required=True)
    p.add_argument("--subset-of", type=Path, default=None)
    for k in ("--variant", "--condition", "--repo-commit"):
        p.add_argument(k, required=True)
    p.add_argument("--walk-cap", action="store_true")
    a = ap.parse_args(argv)
    return {"run": cmd_run, "pass": cmd_pass}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
