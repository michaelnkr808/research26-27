#!/usr/bin/env python3
"""Can GN0's video collector render our own walks? A few of them, and one released walk through the same override (PLAN.md amendment
"2026-12-26: the source beside or behind", the video check). Runs on the rented machine in GN0's 'bae' environment, from the GN0 root.

  python export_walks.py render --config <exp>/config-side-probe.yaml --step2-config <step2>/config.yaml --inputs <dir> --out <dir>
  python export_walks.py read   --config ... --inputs <dir> --out <dir> --converted <lerobot root> [<root> ...]
      (writes <out>/video_check.json without ids and <out>/video_walks.jsonl with them)
  render --exp-config <yaml>: GN0's configuration in place of Step 2's (side_loop.py exp-config), so that walks of every set find their episode

A walk borrows the simulator episode of the route it joins (same scene, same target): only the positions and the first heading are
replaced. Headings, camera, resampling of time and the video writer stay the released collector's.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent.parent / "2026-11-26-step2-audio-check" / "src")]


def choose(rows: list, n) -> list:
    """n walks of the training set, half beside and half behind to one side, sides in turn, every one in another scene; "all": every walk of every set, scene by scene."""
    if n == "all":
        return sorted(rows, key=lambda r: (r["scene"], r["donor"], r["episode_id"]))
    out, used = [], set()
    for i in range(n):
        part, side = ("beside", "behind to one side")[i % 2], (1, -1)[(i // 2) % 2]
        r = next(r for r in rows if r["set"] == "train" and r["part"] == part and r["side"] == side and r["scene"] not in used)
        used.add(r["scene"])
        out.append(r)
    return out


def angle(a, b) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def verdict(asked: dict, got: dict, limits: dict) -> dict:
    """One walk: every frame where it was asked for, one video frame per pose, and the sound's frame the same."""
    n = len(asked["frames"])
    r = {"poses": n, "rendered": len(got["world"]), "video_frames": got["video_frames"]}
    if not (r["poses"] == r["rendered"] == r["video_frames"]):
        return {**r, "ok": False}
    r["eye_m"] = float(np.linalg.norm(np.asarray(got["world"])[:, :2] - np.asarray(asked["world_xy"]), axis=1).max())
    r["eye_gs_m"] = float(np.linalg.norm(np.asarray(got["gs_eye"])[:, :2] - np.array([f["gs_eye"][:2] for f in asked["frames"]]), axis=1).max())
    deg = lambda v: math.degrees(math.atan2(v[1], v[0]))
    r["yaw_deg"] = max(angle(deg(a["gs_forward"]), deg(b)) for a, b in zip(asked["frames"], got["gs_forward"]))
    r["ok"] = bool(r["eye_m"] <= limits["eye_max_m"] and r["eye_gs_m"] <= limits["eye_gs_max_m"] and r["yaw_deg"] <= limits["yaw_max_deg"])
    return r


def labels_agree(converted: np.ndarray, asked: dict) -> float:
    """Largest distance between the camera places WNM-3D's converter wrote and every third pose of the walk, in metres."""
    want = np.asarray(asked["world_xy"])[::3]
    return float("inf") if len(converted) != len(want) else float(np.linalg.norm(converted[:, :2, 3] - want, axis=1).max())


def cmd_render(a) -> int:
    import yaml
    from scipy.spatial.transform import Rotation as R
    from GN_Bench import Env
    from GN_Bench.sims.GN_Bench_simulator import GN_Bench_simulator as gsim
    from gn0.benchmark import get_config
    from gn0.collection import TrajectoryVideoCollector
    from gn0.evaluation.common import get_episode_id
    from gn0.evaluation.local import load_dataset_split, resolve_renderer_settings
    import export_poses as EP

    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))["video_check"]
    rows = [json.loads(x) for x in (a.inputs / "starts.jsonl").read_text(encoding="utf-8").splitlines()]
    walks = choose(rows, cfg["walks"])
    config = get_config(str(a.exp_config) if a.exp_config else yaml.safe_load(a.step2_config.read_text(encoding="utf-8"))["poses"]["exp_config"])
    split = load_dataset_split(config)
    by_id = {get_episode_id(e.ref_json): e for e in split.episodes}
    donors = list(dict.fromkeys(w["donor"] for w in walks))
    split.episodes = [by_id[d] for d in donors]
    seen = []
    released = gsim.render_camera_gsplat

    def watching(gaussians, gs_pos, gs_target, *args, **kwargs):
        seen.append((np.asarray(gs_pos, dtype=float).copy(), np.asarray(gs_target, dtype=float).copy()))
        return released(gaussians, gs_pos, gs_target, *args, **kwargs)

    gsim.render_camera_gsplat = watching

    class Asked(TrajectoryVideoCollector):
        """The released collector on given positions and a given first heading."""
        points, yaw, name = None, None, None

        def _build_smoothed_positions(self, *, episode, sim):
            if self.points is None:
                return super()._build_smoothed_positions(episode=episode, sim=sim)
            z = float(np.asarray(sim.get_agent_state().position, dtype=np.float32)[2])
            return [np.array([x, y, z], dtype=np.float32) for x, y in self.points]

        def _rotations_from_path_positions(self, positions, start_rotation):
            if self.yaw is not None:
                start_rotation = R.from_euler("z", self.yaw, degrees=True).as_quat()
            rotations = super()._rotations_from_path_positions(positions, start_rotation)
            self.kept = (np.array(positions, dtype=float), np.array(rotations, dtype=float), np.array(start_rotation, dtype=float))
            return rotations

        def _output_path(self, episode):
            return self.output_root / f"{self.name[0]}" / f"{self.name[1]}.mp4"

    a.out.mkdir(parents=True)
    env = Env(config.TASK_CONFIG, split)
    s = resolve_renderer_settings(config)
    rec = Asked(a.out / "videos", fps=s["video_fps"], codec=s["video_codec"], smooth_window=s["smooth_window"], resample_step_m=s["resample_step_m"],
                heading_lookahead_m=s["heading_lookahead_m"], yaw_smooth_window=s["yaw_smooth_window"])

    def collect(name, points, yaw):
        rec.name, rec.points, rec.yaw = name, points, yaw
        seen.clear()
        path, _ = rec.collect(episode=env.current_episode, sim=env.sim)
        eyes = np.array([p for p, _ in seen])
        return {"world": rec.kept[0].tolist(), "gs_eye": eyes.tolist(), "gs_forward": (np.array([t for _, t in seen]) - eyes).tolist(),
                "video_frames": len(EP.video_frames(path)), "video": str(path)}

    done = {}
    for _ in donors:
        env.reset()
        eid = get_episode_id(env.current_episode.ref_json)
        sc = eid.rsplit("_", 1)[0]
        if "replay" not in done:
            collect(("replay", "released"), None, None)
            pts, start = rec.kept[0][:, :2], R.from_quat(rec.kept[2]).as_euler("xyz", degrees=True)[2]
            collect(("replay", "override"), pts, start)
            x, y = (EP.video_frames(a.out / "videos/replay" / f"{k}.mp4") for k in ("released", "override"))
            mad = [float(np.abs(p - q).mean()) for p, q in zip(x, y)]
            done["replay"] = {"frames": [len(x), len(y)], "median_mad": float(np.median(mad)), "max_mad": max(mad)}
        for w in (w for w in walks if w["donor"] == eid):
            asked = json.loads((a.inputs / "poses/poses" / f"{w['episode_id']}.json").read_text(encoding="utf-8"))
            done[w["episode_id"]] = collect((sc, w["episode_id"].rsplit("_", 1)[1]), asked["world_xy"], w["start_yaw_world_deg"])
            print(f"[walks] {len(done) - 1} of {len(walks)}", flush=True)
    (a.out / "rendered.json").write_text(json.dumps(done) + "\n", encoding="utf-8")
    write_annotations(walks, a.inputs, a.out / "annotations.parquet")
    return 0


def write_annotations(walks: list, inputs: Path, path: Path) -> None:
    """The walks in the columns WNM-3D's converter reads; the paper's instruction for every episode."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    out = []
    for w in walks:
        xy = np.array(json.loads((inputs / "poses/poses" / f"{w['episode_id']}.json").read_text(encoding="utf-8"))["world_xy"])
        out.append({"scene": w["scene"], "trajectory_id": int(w["episode_id"].rsplit("_", 1)[1]), "instruction": "Go to the sound.",
                    "grounded_instruction": "Go to the sound.", "path_raster_world_x": xy[:, 0].tolist(), "path_raster_world_y": xy[:, 1].tolist(),
                    "start_facing_heading_degrees": w["start_yaw_world_deg"]})
    pq.write_table(pa.Table.from_pylist(out), path)


def converted_files(roots: list) -> dict:
    import stopa_common as C
    files = {}
    for root in roots:
        for r in C.converted_episodes(root / "meta"):
            files.setdefault(r["key"], []).append(next((root / "data").rglob(f"episode_{int(r['episode_index']):06d}.parquet")))
    return files


def extrinsics(path: Path) -> np.ndarray:
    import pyarrow.parquet as pq
    return np.array([np.array(m, dtype=float).reshape(4, 4) for m in pq.read_table(path)["observation.camera_extrinsic"].to_pylist()])


def cmd_read(a) -> int:
    import yaml
    limits = yaml.safe_load(a.config.read_text(encoding="utf-8"))["video_check"]
    done = json.loads((a.out / "rendered.json").read_text(encoding="utf-8"))
    rp = done.pop("replay")
    replay = bool(rp["frames"][0] == rp["frames"][1] and rp["median_mad"] <= limits["replay_median_mad"] and rp["max_mad"] <= limits["replay_max_mad"])
    rows = [json.loads(x) for x in (a.inputs / "starts.jsonl").read_text(encoding="utf-8").splitlines()]
    asked_for = {r["episode_id"] for r in choose(rows, limits["walks"])}
    files = converted_files(a.converted)
    walks = []
    for e in sorted(done):
        asked = json.loads((a.inputs / "poses/poses" / f"{e}.json").read_text(encoding="utf-8"))
        v = verdict(asked, done[e], limits)
        if len(files.get(e, [])) == 1:
            v["label_places_m"] = labels_agree(extrinsics(files[e][0]), asked)
        v["ok"] = bool(v["ok"] and v.get("label_places_m", math.inf) <= limits["eye_max_m"])
        walks.append({"episode_id": e, **v})
    (a.out / "video_walks.jsonl").write_text("".join(json.dumps(w) + "\n" for w in walks), encoding="utf-8")
    out = {"replay": {**rp, "ok": replay}, "walks": len(walks), "asked_for": len(asked_for), "fail": sum(not w["ok"] for w in walks),
           "largest": {k: max((w[k] for w in walks if k in w), default=None) for k in ("eye_m", "eye_gs_m", "yaw_deg", "label_places_m")},
           "passes": bool(replay and set(done) == asked_for and all(w["ok"] for w in walks))}
    (a.out / "video_check.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0 if out["passes"] else 5


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("render", "read"):
        s = sub.add_parser(c)
        for k in ("config", "inputs", "out", *(("step2-config",) if c == "render" else ())):
            s.add_argument(f"--{k}", required=True, type=Path)
        if c == "render":
            s.add_argument("--exp-config", type=Path)
        else:
            s.add_argument("--converted", required=True, type=Path, nargs="+")
    a = ap.parse_args(argv)
    return {"render": cmd_render, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
