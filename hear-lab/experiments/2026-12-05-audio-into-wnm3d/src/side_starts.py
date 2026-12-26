#!/usr/bin/env python3
"""Starts with the source beside or behind and nothing in between: what the scenes on the Mac allow (PLAN.md amendment "2026-12-26: the source beside or behind").

  side_starts.py scan  --results <results> --check3 <check3_full> --out <local starts.jsonl>
  side_starts.py count --results <results> --check3 <check3_full> --starts <starts.jsonl> --out <counts.json>     (counts only, no ids)

A place is a point of an existing GN-Matrix route, every 0.5 m, with at least MIN_WALK_M of the route left and the source at least MIN_DIST_M away.
Any heading can be given to it; the walk then leaves along the heading, turns to the source's side on an arc and joins the route.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path[:0] = [str(HERE), str(EXP.parents[1] / "src"), str(EXP.parent / "2026-11-26-step2-audio-check" / "src")]

STEP_M, MIN_WALK_M, MIN_DIST_M, EYE_M = 0.5, 2.5, 1.5, 1.3
AZIMUTHS = tuple(s * a for a in (45, 60, 75, 90, 105, 120, 135, 150, 165, 180) for s in (1, -1))
RADIUS_M, JOIN_M, BODY_Z = 0.8, (1.0, 1.5, 2.0, 2.5), (0.1, 1.3)
SCALE = 0.05
SPLITS = ("train_seen", "test_unseen")


def rows_of(res: Path, split: str) -> dict:
    import pyarrow.parquet as pq
    cols = ["scene", "trajectory_id", "label_ins_id", "start_facing_heading_degrees", "path_raster_world_x", "path_raster_world_y",
            "path_raster_pixel_x", "path_raster_pixel_y"]
    out = defaultdict(list)
    for r in pq.read_table(res / f"gn-matrix-50a68253/InteriorGS/InteriorGS_{split}.parquet", columns=cols).to_pylist():
        out[r["scene"]].append(r)
    return out


def scene_frame(rows: list, known: list):
    """World to splat coordinates of a scene: the raster gives world to pixel, known eyes give the map's corner. Returns (A, b, worst residual)."""
    w = np.concatenate([np.c_[r["path_raster_world_x"], r["path_raster_world_y"]] for r in rows]).astype(float)
    p = np.concatenate([np.c_[r["path_raster_pixel_x"], r["path_raster_pixel_y"]] for r in rows]).astype(float)
    c = np.linalg.lstsq(np.c_[w, np.ones(len(w))], p, rcond=None)[0]
    flip = np.diag([-SCALE, SCALE])
    A, off = flip @ c[:2].T, flip @ c[2]
    gap = np.array([np.asarray(eye) - (A @ np.asarray(xy) + off) for xy, eye in known])
    b = np.median(gap, axis=0)
    return A, off + b, float(np.abs(gap - b).max()), len(gap)


def spread(row: dict) -> float:
    """How far a route reaches on its narrower axis: the smaller standard deviation of its world x and y, in metres."""
    return float(min(np.std(row[f"path_raster_world_{q}"]) for q in ("x", "y")))


def simulator_map(row: dict, left: float, top: float) -> tuple:
    """The simulator's own world to splat map of one episode as (a_x, b_x, a_y, b_y): GN-Bench-Tools fits it to that episode's raster alone, each axis
    by itself, in float32 (derive_affine_transform at 0ce8367). On a route with little spread along an axis that slope is rounding noise."""
    f, out = np.float32, []
    for q, corner, step in (("x", left, SCALE), ("y", top, -SCALE)):
        u, m = np.array(row[f"path_raster_world_{q}"], dtype=f), corner + np.array(row[f"path_raster_pixel_{q}"]).astype(int) * step
        n, su, s2, um, sm = f(len(u)), f(0), f(0), f(0), 0.0
        for x, y in zip(u, m.tolist()):
            su, s2, um, sm = f(su + x), f(s2 + f(x * x)), f(um + f(x * f(y))), sm + y
        below = f(f(n * s2) - f(su * su))
        if len(u) < 2 or abs(below) < 1e-8:
            return 1.0, 0.0, 1.0, 0.0
        slope = f(f(f(n * um) - f(su * f(sm))) / below)
        out += [float(slope), float(f(f(f(sm) - f(slope * su)) / n))]
    return tuple(out)


def arc_walk(p, heading: float, side: int, route: np.ndarray):
    """The walk from p along the heading, turning to one side at RADIUS_M until it faces a point of the route, then the route. One per joining point."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))]
    t = np.arange(0, 2 * np.pi, SCALE / RADIUS_M)
    c = p + RADIUS_M * side * np.array([-np.sin(heading), np.cos(heading)])
    a = heading - side * np.pi / 2 + side * t
    arc, face = c + RADIUS_M * np.c_[np.cos(a), np.sin(a)], heading + side * t
    for j in JOIN_M:
        k = int(np.searchsorted(s, j))
        if k >= len(route):
            return
        v = route[k] - arc
        off = side * ((np.arctan2(v[:, 1], v[:, 0]) - face + np.pi) % (2 * np.pi) - np.pi)
        ready = np.flatnonzero(np.abs(off) <= SCALE / RADIUS_M)
        if not len(ready):
            continue
        i = int(ready[0])
        n = max(int(np.linalg.norm(route[k] - arc[i]) / SCALE), 1)
        line = arc[i] + np.linspace(0, 1, n + 1)[1:, None] * (route[k] - arc[i])
        yield np.concatenate([arc[: i + 1], line]), route[k + 1:]


def plain_arc(p, heading: float, side: int, angle: float, ahead_m: float = 0.5) -> np.ndarray:
    """The same turn without a goal: through the angle at RADIUS_M, then ahead_m straight on."""
    t = np.arange(0, angle + 1e-9, SCALE / RADIUS_M)
    a = heading - side * np.pi / 2 + side * t
    arc = p + RADIUS_M * side * np.array([-np.sin(heading), np.cos(heading)]) + RADIUS_M * np.c_[np.cos(a), np.sin(a)]
    out = heading + side * angle
    return np.concatenate([arc, arc[-1] + np.arange(SCALE, ahead_m + 1e-9, SCALE)[:, None] * np.array([np.cos(out), np.sin(out)])])


def at_length(walk: np.ndarray, d: float):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(walk, axis=0), axis=1))]
    return None if s[-1] < d else np.array([np.interp(d, s, walk[:, k]) for k in (0, 1)])


def side_angle(v, heading: float) -> float:
    return float(np.degrees((np.arctan2(v[1], v[0]) - heading + np.pi) % (2 * np.pi) - np.pi))


def obstacles(folder: Path, mat: Path, structure, labels):
    """The scene's surfaces between ankle and ear height as a tree of floor points. Walls and label boxes, not the simulator's own map."""
    import geometry
    from scipy.spatial import cKDTree
    whole = geometry.build_scene_mesh(Path(folder), Path(mat), lambda q: np.asarray(q, dtype=np.float64), exclude_ins_ids=geometry.opening_linings(structure, labels))
    tri = whole.vertices[whole.faces.astype(int)]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    rng = np.random.default_rng(0)
    f = np.repeat(np.arange(len(tri)), np.minimum(np.ceil(area / 0.0016).astype(int), 200000))
    u, v = rng.random((2, len(f)))
    u, v = np.where(u + v > 1, 1 - u, u), np.where(u + v > 1, 1 - v, v)
    pts = tri[f, 0] + u[:, None] * (tri[f, 1] - tri[f, 0]) + v[:, None] * (tri[f, 2] - tri[f, 0])
    return cKDTree(pts[(pts[:, 2] > BODY_Z[0]) & (pts[:, 2] < BODY_Z[1]), :2])


def best_walk(tree, p, heading: float, side: int, route: np.ndarray):
    """The clearest of the arc's joining points: (least distance to an obstacle before the route is reached, the whole walk, its length in points up to the route), or None."""
    best = None
    for new, rest in arc_walk(p, heading, side, route):
        c = float(tree.query(new)[0].min())
        if best is None or c > best[0]:
            best = (c, np.concatenate([new, rest]), len(new))
    return best


def scan_scene(job) -> list:
    import geometry
    import repaired_detours as D
    split, scene, folder, mat, rows, known = job
    if not known:
        return [{"scene": scene, "split": split, "skipped": "no known eye"}]
    A, b, gap, n = scene_frame(rows, known)
    structure, labels = geometry.load_scene_files(Path(folder))
    same = lambda q: np.asarray(q, dtype=np.float64)
    try:
        tree = obstacles(folder, mat, structure, labels)
    except ValueError as exc:
        return [{"scene": scene, "split": split, "skipped": f"mesh does not build: {exc}"}]
    box = {str(x.get("ins_id")): geometry.box_corners(x) for x in labels if "bounding_box" in x}
    seen, out = {}, [{"scene": scene, "split": split, "frame_residual_m": gap, "known_eyes": n}]
    for r in rows:
        t = str(r["label_ins_id"])
        if t not in box:
            continue
        src = box[t].mean(0)
        if t not in seen:
            m = geometry.build_scene_mesh(Path(folder), Path(mat), same, exclude_ins_ids=geometry.repaired_excludes(structure, labels, t, src))
            seen[t] = (m.vertices[m.faces.astype(int)], D.box_surface(box[t]))
        route = np.c_[r["path_raster_world_x"], r["path_raster_world_y"]].astype(float) @ A.T + b
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))]
        ends = float(np.linalg.norm(route[-1] - src[:2]))
        h = np.radians(float(r["start_facing_heading_degrees"]))
        h = np.arctan2(*(A @ np.array([np.cos(h), np.sin(h)]))[::-1])
        for d in np.arange(0, s[-1] - MIN_WALK_M + 1e-9, STEP_M):
            i = int(np.searchsorted(s, d))
            p = route[i]
            eye = np.array([*p, EYE_M])
            v = src[:2] - p
            dist = float(np.linalg.norm(v))
            los = not D.blocked(seen[t][0], eye, src)
            row = {"scene": scene, "split": split, "id": r["trajectory_id"], "target": t, "at_m": float(d), "left_m": float(s[-1] - s[i]), "goal_to_source_m": ends,
                   "xy": p.tolist(), "distance_m": dist, "los": los, "clear_m": float(tree.query(route[i:])[0].min())}
            if d == 0:
                row["own_azimuth"] = side_angle(v, h)
                q = at_length(route, 2.0)
                row["own_at_2_m_deg"] = side_angle(q - p, h)
                row["own_in_picture"] = bool(D.in_frame(seen[t][1], eye, [np.cos(h), np.sin(h), 0]).any())
            if los and dist >= MIN_DIST_M:
                row["turned"] = {}
                for az in AZIMUTHS:
                    hd = np.arctan2(v[1], v[0]) - np.radians(az)
                    best = best_walk(tree, p, hd, 1 if az > 0 else -1, route[i:])
                    q = best and at_length(best[1], 2.0)
                    row["turned"][az] = {"in_picture": bool(D.in_frame(seen[t][1], eye, [np.cos(hd), np.sin(hd), 0]).any()),
                                         "arc_clear_m": best and best[0],
                                         "both_ways_m": [float(tree.query(plain_arc(p, hd, w, np.radians(abs(az))))[0].min()) for w in (1, -1)], 
                                         "at_2_m_deg": None if q is None else side_angle(q - p, hd),
                                         "walk_m": best and float(np.linalg.norm(np.diff(best[1], axis=0), axis=1).sum())}
            out.append(row)
    return out


def scan_jobs(res: Path, check3: Path) -> list:
    base = res / "evalfs1-scenecheck"
    folder = {}
    for d in (res.parent.parent / "2026-12-01-scored-run-10s/results/inputs/scenes", base / "train-scenes", base / "scenes"):
        folder.update({p.name: p for p in d.iterdir() if (p / "labels.json").exists()})
    eyes = defaultdict(dict)
    table = {}
    for split in SPLITS:
        for r in csv.DictReader((check3 / f"check3_InteriorGS_{split}.csv").open(encoding="utf-8")):
            table[f"{r['scene']}_{r['trajectory_id']}"] = (float(r["start_world_x"]), float(r["start_world_y"]))
    for l in (res / "stopc-v1/start/start_records.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(l)
        eyes[r["episode_id"].rsplit("_", 1)[0]][r["episode_id"]] = (table[r["episode_id"]], r["eye_gs"][:2])
    for p in (res / "stopd-v1/export/poses").glob("*.json"):
        if p.stem in table:
            eyes[p.stem.rsplit("_", 1)[0]][p.stem] = (table[p.stem], json.loads(p.read_text(encoding="utf-8"))["frames"][0]["gs_eye"][:2])
    mat = base / "rlr/RLRAudioPropagationPkg/data/mp3d_material_config.json"
    return [(split, s, str(folder[s]), str(mat), rows, list(eyes[s].values())) for split in SPLITS for s, rows in rows_of(res, split).items() if s in folder]


def cmd_scan(a) -> int:
    jobs = scan_jobs(a.results, a.check3)
    print(len(jobs), "scenes", sum(not j[5] for j in jobs), "without a known eye", flush=True)
    with get_context("spawn").Pool(a.workers) as pool, a.out.open("w", encoding="utf-8") as fh:
        for k, rows in enumerate(pool.imap_unordered(scan_scene, jobs)):
            fh.writelines(json.dumps(r) + "\n" for r in rows)
            if k % 40 == 0:
                print(k, flush=True)
    return 0


# ----------------------------------------------------------------------------- counting
BINS = {"45 to 75": (45, 60), "75 to 105": (75, 90, 105), "105 to 135": (120, 135), "135 to 160": (150,), "160 to 180": (165, 180)}
PARTS = {"beside": (60, 75, 90, 105), "behind to one side": (120, 135, 150), "straight behind": (165, 180)}
CLEAR_M, FAR_M, GOAL_M, SEED = 0.15, 2.0, 1.5, 20261226


def allowed(row: dict, azimuths, side: int, both_ways: bool = True) -> list:
    """The azimuths on this side with the source out of the picture, room for the arc, the walk on the source's side after 2 m and,
    unless switched off, room for the same turn to the other side, so that the open side does not give the source away. On the simulator's floor where side_floor.py marked it."""
    out = []
    for a in azimuths:
        t = row["turned"][str(side * a)]
        if (t.get("on_floor", True) and not t["in_picture"] and (t["arc_clear_m"] or 0) >= CLEAR_M and t["at_2_m_deg"] is not None and np.sign(t["at_2_m_deg"]) == side
                and (not both_ways or min(t["both_ways_m"]) >= CLEAR_M)):
            out.append(a)
    return out


def usable(row: dict, azimuths, side: int, both_ways: bool = True) -> bool:
    return bool(allowed(row, azimuths, side, both_ways))


def windows(walk_m: float) -> int:
    """Training windows of a walk: 0.05 m per frame, every third frame, blocks of 8 (stop D's 462 inputs, train-fs1)."""
    return max(0, int(walk_m / SCALE) // 3 - 8 + 1)


def tally(rows: list) -> dict:
    return {"places": len({(r["scene"], r["target"], round(r["xy"][0]), round(r["xy"][1])) for r in rows}),
            "targets": len({(r["scene"], r["target"]) for r in rows}), "scenes": len({r["scene"] for r in rows})}


def pick(rows: list, parts, per_scene: int, both_ways: bool = True, seed: int = SEED) -> list:
    """A balanced draw: scenes in random order, each start to the least filled part and side it allows and there to the least used angle,
    a target used once. Rows with part, side and azimuth."""
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for r in rows:
        by[r["scene"]].append(r)
    got, used, out = {(p, s): 0 for p in parts for s in (1, -1)}, defaultdict(int), []
    for _ in range(per_scene):
        for sc in rng.permutation(sorted(by)):
            for cell in sorted(got, key=lambda c: (got[c], c)):
                pool = [r for r in by[sc] if usable(r, PARTS[cell[0]], cell[1], both_ways)]
                if pool:
                    can = [allowed(r, PARTS[cell[0]], cell[1], both_ways) for r in pool]
                    a = min({x for c in can for x in c}, key=lambda x: (used[x, cell[1]], x))
                    pool = [r for r, c in zip(pool, can) if a in c]
                    one = pool[int(rng.integers(len(pool)))]
                    by[sc] = [r for r in by[sc] if r["target"] != one["target"]]
                    got[cell] += 1
                    used[a, cell[1]] += 1
                    out.append({**one, "part": cell[0], "side": cell[1], "azimuth": cell[1] * a})
                    break
    return out


def draw(rows: list, parts, per_scene: int, both_ways: bool = True) -> dict:
    """How many starts pick gives, per part and side, and what their walks amount to."""
    got = pick(rows, parts, per_scene, both_ways)
    walks = [r["turned"][str(r["azimuth"])]["walk_m"] for r in got]
    return {"starts": len(got), "scenes": len({r["scene"] for r in got}), "mean_walk_m": round(float(np.mean(walks)), 2) if walks else None,
            "training_windows": sum(windows(w) for w in walks),
            **{f"{p}, {'left' if s > 0 else 'right'}": sum(r["part"] == p and r["side"] == s for r in got) for p in parts for s in (1, -1)}}


def free_places(allrows: list, split: str, keep) -> list:
    """The scan's places a start may be drawn from: the scene's frame is known, the route ends at the source, acoustic sight, far enough."""
    bad = {r["scene"] for r in allrows if "at_m" not in r and r.get("frame_residual_m", 0) > SCALE and r["known_eyes"] < 3}
    return [r for r in allrows if "at_m" in r and r["split"] == split and keep(r["scene"]) and r["scene"] not in bad
            and r["goal_to_source_m"] <= GOAL_M and r["los"] and r["distance_m"] >= FAR_M]


def cmd_count(a) -> int:
    import stopb_lib as sb
    allrows = [json.loads(x) for x in a.starts.read_text(encoding="utf-8").splitlines()]
    info, rows = [r for r in allrows if "at_m" not in r], [r for r in allrows if "at_m" in r]
    bad = {r["scene"] for r in info if r.get("frame_residual_m", 0) > SCALE and r["known_eyes"] < 3}
    dev = {e.rsplit("_", 1)[0] for e in (a.results / "stopb-v1/dev_set_ids.txt").read_text(encoding="utf-8").split()}
    turned = sb.mirrored_scenes((a.check3 / "scenes.jsonl").read_text(encoding="utf-8").splitlines())
    table = {f"{r['scene']}_{r['trajectory_id']}": r for r in csv.DictReader((a.check3 / "check3_InteriorGS_test_unseen.csv").open(encoding="utf-8"))}
    out = {"what": "possible starts with the source out of the picture and in acoustic sight; geometry only, no model and no sound", "rule": {
        "clear_m": CLEAR_M, "source_at_least_m": FAR_M, "goal_to_source_at_most_m": GOAL_M, "route_left_at_least_m": MIN_WALK_M, "arc_radius_m": RADIUS_M}}
    fit, held = ({e.rsplit("_", 1)[0] for e in (a.results / "train-split-v2-h20" / f"{k}_ids.txt").read_text(encoding="utf-8").split()} for k in ("train", "heldout"))
    for name, split, keep in (("training, all scenes with files", "train_seen", lambda s: s not in turned), ("training, train-fs1's 58 scenes", "train_seen", lambda s: s in fit),
                              ("training, train-fs1's 14 held-out scenes", "train_seen", lambda s: s in held), ("development", "test_unseen", lambda s: s in dev)):
        x = [r for r in rows if r["split"] == split and keep(r["scene"]) and r["scene"] not in bad and r["goal_to_source_m"] <= GOAL_M]
        here = [r for r in info if r["split"] == split and keep(r["scene"])]
        own = [r for r in x if r["at_m"] == 0]
        nat = [r for r in own if r["los"] and not r["own_in_picture"] and r["distance_m"] >= FAR_M]
        free = free_places(allrows, split, keep)
        b = {"scenes_with_files": len(here), "scenes_counted": len({r["scene"] for r in x}), "routes": len(own),
             "starts_as_they_are": {"in_acoustic_sight": sum(r["los"] for r in own), "and_out_of_the_picture": tally(nat), "of_them_starts": len(nat), "by_angle": {}},
             "places_in_acoustic_sight": tally(free), "turned": {}}
        for k, (lo, hi) in {"43 to 60": (0, 60), "60 to 110": (60, 110), "110 to 160": (110, 160), "160 to 180": (160, 181)}.items():
            y = [r for r in nat if lo <= abs(r["own_azimuth"]) < hi]
            b["starts_as_they_are"]["by_angle"][k] = {"left": sum(r["own_azimuth"] > 0 for r in y), "right": sum(r["own_azimuth"] < 0 for r in y),
                                                      "scenes": len({r["scene"] for r in y}),
                                                      "route_on_the_source_side_after_2_m": sum(bool(np.sign(r["own_at_2_m_deg"]) == np.sign(r["own_azimuth"])) for r in y)}
        for how, both in (("room to both sides", True), ("room to the source's side only", False)):
            b["turned"][how] = {k: {n: tally([r for r in free if usable(r, az, s, both)]) for n, s in (("left", 1), ("right", -1))} for k, az in BINS.items()}
        b["share_of_one_sided_places_with_room_to_both"] = {k: round(sum(usable(r, az, s) for r in free for s in (1, -1)) / max(1, sum(usable(r, az, s, False) for r in free for s in (1, -1))), 3)
                                                           for k, az in BINS.items()}
        walk = [r["left_m"] for r in nat if 60 <= abs(r["own_azimuth"]) < 110 and np.sign(r["own_at_2_m_deg"]) == np.sign(r["own_azimuth"])]
        b["starts_as_they_are"]["beside, route on the source's side"] = {"starts": len(walk), "training_windows": sum(windows(w) for w in walk)}
        d = [r["distance_m"] for r in free if usable(r, PARTS["beside"], 1) or usable(r, PARTS["beside"], -1)]
        b["distance_m_10_50_90"] = np.quantile(d, [0.1, 0.5, 0.9]).round(1).tolist()
        two = ("beside", "behind to one side")
        b["balanced_draw"] = {"one per scene": draw(free, two, 1), "two per scene": draw(free, two, 2), "six per scene": draw(free, two, 6), "eight per scene": draw(free, two, 8),
                              "beside only, one per scene": draw(free, ("beside",), 1), "beside only, eight per scene": draw(free, ("beside",), 8),
                              "straight behind, one per scene": draw(free, ("straight behind",), 1)}
        out[name] = b
        if name == "development":
            seen = {f"{r['scene']}_{r['id']}": r for r in own}
            v = [r for e, r in seen.items() if table[e]["visible_primary"] == "1" and float(table[e]["cam_to_box_centre_m"]) >= FAR_M]
            out["check_on_development_scenes"] = {"starts_with_the_source_in_the_picture_2_m_away": tally(v), "of_them_starts": len(v),
                "in_acoustic_sight": sum(r["los"] for r in v), "usable_beside": sum(any(usable(r, PARTS["beside"], s) for s in (1, -1)) for r in v if "turned" in r),
                "usable_behind_to_one_side": sum(any(usable(r, PARTS["behind to one side"], s) for s in (1, -1)) for r in v if "turned" in r),
                "balanced_draw_two_per_scene": draw([r for r in v if r["los"]], two, 2)}
    t = [r for r in table.values() if r["scene"] not in dev and r["scene"] not in turned and r["status"] == "ok" and float(r["goal_to_box_horiz_m"]) <= GOAL_M]
    v = [r for r in t if r["visible_primary"] == "1" and float(r["cam_to_box_centre_m"]) >= FAR_M and float(r["path_length_m"]) >= MIN_WALK_M]
    out["test_scene_files_not_on_the_mac"] = {"routes": len(t), "scenes": len({r["scene"] for r in t}),
        "starts_with_the_source_in_the_picture_2_m_away": len(v), "their_scenes": len({r["scene"] for r in v})}
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("scan", "count"):
        s = sub.add_parser(c)
        for k in ("results", "check3", "out"):
            s.add_argument(f"--{k}", required=True, type=Path)
        s.add_argument("--workers", type=int, default=10)
        s.add_argument("--starts", type=Path)
    a = ap.parse_args(argv)
    return {"scan": cmd_scan, "count": cmd_count}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
