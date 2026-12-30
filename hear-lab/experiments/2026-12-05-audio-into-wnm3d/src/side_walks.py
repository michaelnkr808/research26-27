#!/usr/bin/env python3
"""The walks from the new starts: poses as WNM-3D's teacher data has them, and their sound for the probe (PLAN.md amendment "2026-12-26: the source beside or behind").

  side_walks.py inputs --results <results> --check3 <check3_full> --starts <starts.jsonl> --out-dir <results/side-probe-inputs>
                      [--floor <results/side-scenes-v1>]     (needed with starts marked by side_floor.py: the smoothed walks are tested on the floor maps again)
  side_walks.py inputs ... --beside                                      (option (ii)'s gate sets: held-out and development starts beside only; starts.jsonl and counts.json)
  side_walks.py inputs ... --floor ... --test                            (the test pass's starts, of the scenes in no other set; the folder of the machine's lists is made from it)
  side_walks.py perfect --results <results> --check3 <check3_full> --inputs <dir> --out <perfect.json>       (a video without any fault through the video check, all walks)
  side_walks.py render --inputs <dir> --run <dir> --rlr-root ... --hrtf ... --sound ... --workers N        (Linux only)
  side_walks.py host   --run <dir> --saved <results/mesh-check-v1> --out <host.json>

A walk: the arc and the joined route of side_starts.py, smoothed over 9 points with a triangle, then resampled and given its headings
by the rules of GN0's video collector at c927781 (gn0/collection/trajectory_video.py, _resample_world_path, _path_yaws, _smooth_yaws).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import side_starts as S  # noqa: E402
from export_walks import choose, verdict  # noqa: E402
from side_floor import SPREAD_M  # noqa: E402

STEP, LOOKAHEAD_M, WINDOW = 0.05, 0.5, 9
SETS = {"train": 8, "heldout": 8, "development": 2}
TEST = {"test": 2}
TWO = ("beside", "behind to one side")
HOST_N, VIDEO_WALKS = 60, 6
TURN_MAX_DEG = 19.1
WINDOWS = Path("windows/repaired-r500-d1/windows.jsonl")
HOST = {"cue_side_same_min": 0.95, "level_diff_median_max_db": 1.0}


# ----------------------------------------------------------------------------- the collector's rules
def triangle(x: np.ndarray) -> np.ndarray:
    k = np.r_[np.arange(1, WINDOW // 2 + 2), np.arange(WINDOW // 2, 0, -1)].astype(float)
    p = np.pad(x, (WINDOW // 2, WINDOW // 2), mode="edge")
    return np.convolve(p, k / k.sum(), mode="valid")


def resample(points: np.ndarray, step: float = STEP) -> np.ndarray:
    keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-6]
    p = points[keep]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.linspace(0, s[-1], max(2, math.ceil(s[-1] / step) + 1))
    return np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]


def settle(points: np.ndarray, moves_m: float = 1e-5) -> np.ndarray:
    """The same number of points, spaced evenly along themselves: WNM-3D's converter spaces a path again by its length, and this one then stays where it is.
    In world coordinates, the converter's: the splat frame is not quite the same length in both directions."""
    while True:
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        t = np.linspace(0, s[-1], len(points))
        new = np.c_[np.interp(t, s, points[:, 0]), np.interp(t, s, points[:, 1])]
        if np.linalg.norm(new - points, axis=1).max() < moves_m:
            return new
        points = new


def yaws(points: np.ndarray, start: float) -> np.ndarray:
    """The camera's heading per frame: toward the point LOOKAHEAD_M further on, frame 0 the start's own, smoothed over 9 frames."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    out = [start]
    for i in range(1, len(points)):
        t = min(s[-1], s[i] + LOOKAHEAD_M)
        d = np.array([np.interp(t, s, points[:, k]) for k in (0, 1)]) - points[i] if t > s[i] + 1e-8 else points[i] - points[i - 1]
        out.append(math.atan2(d[1], d[0]) if np.linalg.norm(d) > 1e-6 else out[-1])
    if len(out) < WINDOW:
        return np.array(out)
    u = np.unwrap(out)
    v = triangle(u)
    v[0] = u[0]
    return v


def pose_file(eid: str, scene: str, target: str, goal_gs, world: np.ndarray, start_yaw_deg: float, A, b) -> dict:
    """A pose file as Step 2's export writes them, with what the renderer reads. The headings are made in world coordinates and then taken
    to the splat frame, as GN0 does it: the splat frame is stretched a little, so the same rule applied there gives other headings."""
    t = yaws(world, math.radians(start_yaw_deg))
    ahead = np.c_[np.cos(t), np.sin(t)] @ A.T
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    frames = [{"frame": i, "gs_eye": [float(x), float(y), S.EYE_M], "gs_forward": [float(u), float(v), 0.0]} for i, ((x, y), (u, v)) in enumerate(zip(world @ A.T + b, ahead))]
    return {"episode_id": eid, "scene": scene, "trajectory_id": eid.rsplit("_", 1)[1], "target_ins_id": str(target), "goal_gs_xy": [float(v) for v in goal_gs],
            "listener_height_m": S.EYE_M, "video_fps": 10.0, "n_frames": len(frames), "n_poses": len(frames), "error": None, "render_s": 0.0,
            "world_xy": world.tolist(), "frames": frames}


# ----------------------------------------------------------------------------- the inputs, on the Mac
def scenes_of(res: Path) -> dict:
    read = lambda p: {e.rsplit("_", 1)[0] for e in (res / p).read_text(encoding="utf-8").split()}
    return {"train": ("train_seen", read("train-split-v2-h20/train_ids.txt")), "heldout": ("train_seen", read("train-split-v2-h20/heldout_ids.txt")),
            "development": ("test_unseen", read("stopb-v1/dev_set_ids.txt"))}


def test_scenes_of(a) -> dict:
    import side_floor as FL
    import stopb_lib as sb
    mine = FL.test_scenes(a.floor)
    others = {**{k: s for k, (_, s) in scenes_of(a.results).items()}, "mirrored": sb.mirrored_scenes((a.check3 / "scenes.jsonl").read_text(encoding="utf-8").splitlines())}
    shared = {k: len(mine & s) for k, s in others.items() if mine & s}
    if shared or not mine <= set(S.rows_of(a.results, "test_unseen")):
        raise SystemExit(f"REFUSED: test scenes that are in another set or not in the test split: {shared}")
    return {"test": ("test_unseen", mine)}


def walk_of(tree, route: np.ndarray, row: dict, src_xy) -> tuple:
    """(heading at the start, the walk every 0.05 m, how far along it the route is joined) of one drawn start; the same arc as the scan's."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))]
    i = int(np.searchsorted(s, row["at_m"]))
    v = np.asarray(src_xy) - route[i]
    h = math.atan2(v[1], v[0]) - math.radians(row["azimuth"])
    c, walk, n = S.best_walk(tree, route[i], h, row["side"], route[i:])
    if abs(c - row["turned"][str(row["azimuth"])]["arc_clear_m"]) > 1e-9:
        raise SystemExit("the walk is not the scan's")
    smooth = np.c_[triangle(walk[:, 0]), triangle(walk[:, 1])]
    smooth[0], smooth[-1] = walk[0], walk[-1]
    return h, resample(smooth), float(np.linalg.norm(np.diff(walk[:n], axis=0), axis=1).sum())


def cmd_inputs(a) -> int:
    import geometry
    import repaired_detours as D
    import evalfs1_read as ER
    import side_floor as FL
    import step2lib as s2
    import teacher_turns as TT
    if a.out_dir.exists():
        raise SystemExit(f"{a.out_dir} exists; never overwritten")
    allrows = [json.loads(x) for x in a.starts.read_text(encoding="utf-8").splitlines()]
    jobs = {(j[0], j[1]): j for j in (FL.test_jobs(a) if a.test else S.scan_jobs(a.results, a.check3))}
    (a.out_dir / "poses" / "poses").mkdir(parents=True)
    rows, dropped, off_floor, not_beside, room = [], 0, 0, 0, {}
    narrow = {(split, scene, str(r["trajectory_id"])) for (split, scene), j in jobs.items() for r in j[4] if S.spread(r) < SPREAD_M}
    left_out = {k for k in ((r["split"], r["scene"], str(r["id"])) for r in allrows if "at_m" in r) if k in narrow}
    allrows = [r for r in allrows if "at_m" not in r or (r["split"], r["scene"], str(r["id"])) not in narrow]

    def scene_of(split, sc):
        if (split, sc) not in room:
            _, _, folder, mat, routes, known = jobs[split, sc]
            A, b, _, _ = S.scene_frame(routes, known)
            structure, labels = geometry.load_scene_files(Path(folder))
            room[split, sc] = {"folder": Path(folder), "A": A, "b": b, "tree": S.obstacles(folder, mat, structure, labels), "floor": a.floor and FL.Floor(a.floor / sc),
                               "box": {str(x.get("ins_id")): geometry.box_corners(x) for x in labels if "bounding_box" in x},
                               "rows": {str(r["trajectory_id"]): r for r in routes}, "routes": {str(r["trajectory_id"]): np.c_[r["path_raster_world_x"], r["path_raster_world_y"]].astype(float) @ A.T + b for r in routes}}
        return room[split, sc]

    def build(split, r):
        o, t = scene_of(split, r["scene"]), str(r["target"])
        route = o["routes"][str(r["id"])]
        h, walk, join = walk_of(o["tree"], route, r, o["box"][t].mean(0)[:2])
        world = settle((walk - o["b"]) @ np.linalg.inv(o["A"]).T)
        walk = world @ o["A"].T + o["b"]
        facing = np.linalg.inv(o["A"]) @ [math.cos(h), math.sin(h)]
        yaw = math.degrees(math.atan2(facing[1], facing[0]))
        on_floor = True
        if a.floor:
            to_world = lambda p: (p - o["b"]) @ np.linalg.inv(o["A"]).T
            at = route[int(np.searchsorted(FL.along(route), r["at_m"]))]
            on_floor = FL.verdict(o["floor"], world, join, FL.arcs_of(at, h, r["azimuth"], to_world), r["side"], split == "test_unseen")["ok"]
        steps = np.concatenate([TT.nav_actions(TT.build_extrinsics(world[::3], yaw), i)[:8] for i in range(0, max(1, len(world[::3]) - 8), 8)])
        d = s2.source_direction([*walk[0], S.EYE_M], [math.cos(h), math.sin(h), 0.0], o["box"][t].mean(0))
        to_a_side = d["true_side"] == r["side"] and abs(d["lateral_deg"]) >= ER.MIN_LAT
        return yaw, world, walk, route[-1], float(np.degrees(np.abs(steps[:, 2])).max()), float(np.linalg.norm(steps[:, :2], axis=1).max()), on_floor, to_a_side

    gaps = []
    parts, sets = (("beside",), {k: SETS[k] for k in ("heldout", "development")}) if a.beside else (TWO, TEST if a.test else SETS)
    for name, (split, scenes) in (test_scenes_of(a) if a.test else scenes_of(a.results)).items():
        if name not in sets:
            continue
        places, built = S.free_places(allrows, split, lambda s: s in scenes), {}
        while True:
            got, bad = S.pick(places, parts, sets[name]), 0
            for r in got:
                key = (r["scene"], r["id"], r["at_m"], r["azimuth"])
                built[key] = built.get(key) or build(split, r)
                turn, floor_ok, to_a_side = built[key][4], built[key][6], built[key][7] or not a.test
                if turn > TURN_MAX_DEG or not floor_ok or not to_a_side:
                    bad += 1
                    off_floor += turn <= TURN_MAX_DEG and not floor_ok
                    not_beside += turn <= TURN_MAX_DEG and floor_ok
                    r["turned"][str(r["azimuth"])]["arc_clear_m"] = None
            dropped += bad
            if not bad:
                break
        for r in sorted(got, key=lambda r: r["scene"]):
            o, t = scene_of(split, r["scene"]), str(r["target"])
            to = a.out_dir / "scenes" / r["scene"]
            if not to.exists():
                to.mkdir(parents=True)
                for f in ("structure.json", "labels.json"):
                    shutil.copyfile(o["folder"] / f, to / f)
            yaw, world, walk, goal, turn, step, _, _ = built[r["scene"], r["id"], r["at_m"], r["azimuth"]]
            eid = f"{r['scene']}_{900001 + len(rows)}"
            p = pose_file(eid, r["scene"], t, goal, world, yaw, o["A"], o["b"])
            (a.out_dir / "poses" / "poses" / f"{eid}.json").write_text(json.dumps(p) + "\n", encoding="utf-8")
            if a.test:
                gaps.append(math.dist(o["floor"].simulated(o["rows"][str(r["id"])], world[0]), p["frames"][0]["gs_eye"][:2]))
            surface = D.box_surface(o["box"][t])
            seen = [i for i, f in enumerate(p["frames"]) if D.in_frame(surface, np.array(f["gs_eye"]), f["gs_forward"]).any()]
            rows.append({"episode_id": eid, "set": name, "scene": r["scene"], "donor": f"{r['scene']}_{r['id']}", "target": t, "at_m": r["at_m"], "part": r["part"],
                         "side": r["side"], "azimuth": r["azimuth"], "distance_m": r["distance_m"], "frames": len(walk), "in_picture_from": seen[0] if seen else None,
                         "clear_m": float(o["tree"].query(walk)[0].min()), "start_yaw_world_deg": yaw, "turn_max_deg": turn,
                         "step_max_m": step, "label_gap_m": float(np.linalg.norm(TT.resample_path(p["world_xy"], len(walk)) - np.array(p["world_xy"]), axis=1).max())})
    out = {"what": "the walks from the new starts; geometry only", "walks_dropped_for_a_turn_above_the_teachers_largest": dropped - off_floor - not_beside,
           **({"smoothed_walks_dropped_as_off_the_floor": off_floor} if a.floor else {}),
           **({"starts_dropped_as_not_clearly_to_one_side": not_beside, "largest_gap_to_the_simulators_start_m": max(gaps)} if a.test else {}),
           "scanned_routes_left_out_as_too_narrow_for_the_simulators_map": len(left_out), **summary(rows)}
    (a.out_dir / "starts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (a.out_dir / "counts.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    if a.beside:
        return 0
    for f in ("inputs.json", "telephone.wav"):
        shutil.copyfile(a.results / "mesh-check-inputs" / f, a.out_dir / f)
    ids = [r["episode_id"] for r in rows]
    if a.test:
        from dagger_windows import round_the_scenes
        from side_loop import ORDER_SEED
        (a.out_dir / "ids.txt").write_text("".join(f"{e}\n" for e in round_the_scenes(ids, ORDER_SEED)), encoding="utf-8")
        return 0
    known = (a.results / "mesh-check-inputs" / "ids.txt").read_text(encoding="utf-8").split()[:HOST_N]
    for e in known:
        shutil.copyfile(a.results / "mesh-check-inputs/poses/poses" / f"{e}.json", a.out_dir / "poses/poses" / f"{e}.json")
        to = a.out_dir / "scenes" / e.rsplit("_", 1)[0]
        if not to.exists():
            shutil.copytree(a.results / "mesh-check-inputs/scenes" / to.name, to)
    (a.out_dir / "ids.txt").write_text("".join(f"{e}\n" for e in known + ids), encoding="utf-8")
    saved, there = a.results / "mesh-check-v1" / WINDOWS, a.out_dir / "saved" / WINDOWS
    there.parent.mkdir(parents=True)
    there.write_text("".join(x + "\n" for x in saved.read_text(encoding="utf-8").splitlines() if json.loads(x)["episode_id"] in known), encoding="utf-8")
    donors = "".join(f"{e}\n" for e in sorted({r["donor"] for r in choose(rows, VIDEO_WALKS)}))
    (a.out_dir / "donors").mkdir()
    (a.out_dir / "donors" / "available_ids.txt").write_text(donors, encoding="utf-8")
    (a.out_dir / "donors" / "manifest.sha256").write_text(f"{hashlib.sha256(donors.encode()).hexdigest()}  available_ids.txt\n", encoding="utf-8")
    return 0


def cmd_perfect(a) -> int:
    """What GN0 would render of each walk without any fault, through the video check: its positions in float32, its heading rule in world coordinates
    and the simulator's own map of the donor episode. That map is first compared with the ones stop D saved. The map's corner is stop D's; where
    it is not known (no saved episode of the scene) it is the floor map's (--floor), and without that three guessed corners are tried and the worst counts."""
    import yaml
    limits = yaml.safe_load((S.EXP / "config-side-probe.yaml").read_text(encoding="utf-8"))["video_check"]
    rows = [json.loads(x) for x in (a.inputs / "starts.jsonl").read_text(encoding="utf-8").splitlines()]
    six, saved, corner, routes = {r["episode_id"] for r in choose(rows, VIDEO_WALKS)}, {}, {}, {}
    for p in (a.results / "stopd-v1/export/poses").glob("*.json"):
        q = json.loads(p.read_text(encoding="utf-8"))
        saved[q["episode_id"]], corner[q["scene"]] = q["affine"], (q["occupancy_meta"]["left"], q["occupancy_meta"]["top"])
    for _, scene, _, _, those, _ in S.scan_jobs(a.results, a.check3):
        routes.update({f"{scene}_{r['trajectory_id']}": r for r in those})
    gap = [max(abs(x - y) for x, y in zip(S.simulator_map(routes[e], *corner[e.rsplit("_", 1)[0]]), m)) for e, m in saved.items()]
    names = (("training_and_held_out", True), ("development_corners_guessed", False))
    guess = lambda scene: [(-5.0, 5.0), (-12.0, 9.0), (-20.0, 20.0)]
    if a.floor:
        from side_floor import Floor
        names = (("training_and_held_out", True), ("development", False))
        guess = lambda scene: [Floor(a.floor / scene).corner]
        off = [max(abs(x - y) for x, y in zip(Floor(a.floor / s).corner, c)) for s, c in corner.items() if (a.floor / s).exists()]
        if max(off) > 1e-9:
            raise SystemExit("a floor map's corner is not the saved one")
    out = {"saved_maps": len(gap), "equal_to_the_last_bit": sum(g == 0 for g in gap), "largest_difference": float(max(gap))}
    for name, known in names:
        o = out[name] = {"walks": 0, "fail": 0, "of_the_six_fail": 0, "eye_max_m": 0.0, "eye_gs_max_m": 0.0, "yaw_max_deg": 0.0}
        for r in (r for r in rows if (r["scene"] in corner) == known):
            asked = json.loads((a.inputs / "poses/poses" / f"{r['episode_id']}.json").read_text(encoding="utf-8"))
            w = np.array(asked["world_xy"], dtype=np.float32).astype(float)
            t, want = yaws(w, math.radians(r["start_yaw_world_deg"])), np.array([f["gs_eye"][:2] for f in asked["frames"]])
            o["walks"] += 1
            bad = False
            for c in [corner[r["scene"]]] if known else guess(r["scene"]):
                m = S.simulator_map(routes[r["donor"]], *c)
                scale, off = np.array([-m[0], -m[2]]), -np.array([m[1], m[3]])
                eye = w * scale + off
                eye += np.median(want - eye, axis=0)
                v = verdict(asked, {"world": w.tolist(), "gs_eye": eye.tolist(), "gs_forward": (np.c_[np.cos(t), np.sin(t)] * scale).tolist(), "video_frames": len(w)}, limits)
                bad = bad or not v["ok"]
                for k, x in (("eye_max_m", v["eye_m"]), ("eye_gs_max_m", v["eye_gs_m"]), ("yaw_max_deg", v["yaw_deg"])):
                    o[k] = max(o[k], round(x, 6))
            o["fail"] += bad
            o["of_the_six_fail"] += bad and r["episode_id"] in six
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


def summary(rows: list) -> dict:
    out = {}
    for name in (*SETS, *TEST):
        x = [r for r in rows if r["set"] == name]
        if x:
            two = [r["in_picture_from"] is not None and r["in_picture_from"] <= 40 for r in x]
            out[name] = {"starts": len(x), "scenes": len({r["scene"] for r in x}), "frames": sum(r["frames"] for r in x),
                         "windows": sum(max(0, r["frames"] // 3 - 7) for r in x),
                         **{f"{p}, {k}": sum(r["part"] == p and r["side"] == s for r in x) for p in TWO for k, s in (("left", 1), ("right", -1))},
                         "source_in_the_picture_within_2_m": round(float(np.mean(two)), 3), "walks_closer_than_0.05_m": sum(r["clear_m"] < 0.05 for r in x),
                         "largest_turn_per_step_deg": round(max(r["turn_max_deg"] for r in x), 1), "largest_step_m": round(max(r["step_max_m"] for r in x), 3),
                         "largest_gap_to_the_converters_places_mm": round(1000 * max(r["label_gap_m"] for r in x), 3)}
    return out


# ----------------------------------------------------------------------------- the render, on the rented machine
def cmd_render(a) -> int:
    import mesh_check as M
    import stopc_paths as sp
    import yaml
    cfg = yaml.safe_load((S.EXP / "config-side-probe.yaml").read_text(encoding="utf-8"))
    ids = (a.inputs / "ids.txt").read_text(encoding="utf-8").split()
    load = sp.load_step2

    def with_new(c):
        s2cfg, order = load(c)
        have = set(order)
        return s2cfg, order + [e for e in ids if e not in have]

    sp.load_step2 = with_new
    try:
        return M.cmd_render(argparse.Namespace(mesh="repaired", rays=500, draw=1, inputs=a.inputs, run=a.run, rlr_root=a.rlr_root, hrtf=a.hrtf, sound=a.sound, workers=a.workers), cfg)
    finally:
        sp.load_step2 = load


def cmd_host(a) -> int:
    """The first HOST_N episodes were rendered in mesh-check-v1 too: is this machine's sound the same sound?"""
    read = lambda d: {(r["episode_id"], r["k"]): r for r in map(json.loads, (d / WINDOWS).read_text(encoding="utf-8").splitlines())}
    new, old = read(a.run), read(a.saved)
    both = [k for k in new if k in old]
    out = host(new, old, both)
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out))
    return 0 if out["passes"] else 1


def host(new: dict, old: dict, both: list) -> dict:
    use = [k for k in both if old[k]["los"] and abs(old[k]["lateral_deg"]) >= 20]
    same = float(np.mean([new[k]["cue_side"] == old[k]["cue_side"] for k in use]))
    gap = float(np.median([abs(new[k]["level_dbfs"] - old[k]["level_dbfs"]) for k in use]))
    return {"windows": len(use), "cue_side_same": same, "level_diff_median_db": gap, "rule": HOST,
            "passes": bool(same >= HOST["cue_side_same_min"] and gap <= HOST["level_diff_median_max_db"])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c, need in {"inputs": ("results", "check3", "starts", "out-dir"), "perfect": ("results", "check3", "inputs", "out"), "render": ("inputs", "run", "rlr-root", "hrtf", "sound"), "host": ("run", "saved", "out")}.items():
        s = sub.add_parser(c)
        for k in need:
            s.add_argument(f"--{k}", required=True, type=Path)
        s.add_argument("--workers", type=int, default=6)
        if c == "inputs":
            which = s.add_mutually_exclusive_group()
            which.add_argument("--beside", action="store_true")
            which.add_argument("--test", action="store_true")
        if c in ("inputs", "perfect"):
            s.add_argument("--floor", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "inputs" and a.test and not a.floor:
        ap.error("--test needs --floor")
    return {"inputs": cmd_inputs, "perfect": cmd_perfect, "render": cmd_render, "host": cmd_host}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
