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
RADIUS_M, JOIN_M, BODY_Z = 0.6, (1.0, 1.5, 2.0, 2.5), (0.1, 1.3)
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


def at_length(walk: np.ndarray, d: float):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(walk, axis=0), axis=1))]
    return None if s[-1] < d else np.array([np.interp(d, s, walk[:, k]) for k in (0, 1)])


def side_angle(v, heading: float) -> float:
    return float(np.degrees((np.arctan2(v[1], v[0]) - heading + np.pi) % (2 * np.pi) - np.pi))


def scan_scene(job) -> list:
    import geometry
    import repaired_detours as D
    from scipy.spatial import cKDTree
    split, scene, folder, mat, rows, known = job
    if not known:
        return [{"scene": scene, "split": split, "skipped": "no known eye"}]
    A, b, gap, n = scene_frame(rows, known)
    structure, labels = geometry.load_scene_files(Path(folder))
    same = lambda q: np.asarray(q, dtype=np.float64)
    try:
        whole = geometry.build_scene_mesh(Path(folder), Path(mat), same, exclude_ins_ids=geometry.opening_linings(structure, labels))
    except ValueError as exc:
        return [{"scene": scene, "split": split, "skipped": f"mesh does not build: {exc}"}]
    tri = whole.vertices[whole.faces.astype(int)]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    rng = np.random.default_rng(0)
    f = np.repeat(np.arange(len(tri)), np.minimum(np.ceil(area / 0.0016).astype(int), 200000))
    u, v = rng.random((2, len(f)))
    u, v = np.where(u + v > 1, 1 - u, u), np.where(u + v > 1, 1 - v, v)
    pts = tri[f, 0] + u[:, None] * (tri[f, 1] - tri[f, 0]) + v[:, None] * (tri[f, 2] - tri[f, 0])
    pts = pts[(pts[:, 2] > BODY_Z[0]) & (pts[:, 2] < BODY_Z[1]), :2]
    tree = cKDTree(pts)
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
                    best = None
                    for new, rest in arc_walk(p, hd, 1 if az > 0 else -1, route[i:]):
                        c = float(tree.query(new)[0].min())
                        if best is None or c > best[0]:
                            w = np.concatenate([new, rest])
                            q = at_length(w, 2.0)
                            best = (c, None if q is None else side_angle(q - p, hd), float(np.linalg.norm(np.diff(w, axis=0), axis=1).sum()))
                    row["turned"][az] = {"in_picture": bool(D.in_frame(seen[t][1], eye, [np.cos(hd), np.sin(hd), 0]).any()),
                                         "arc_clear_m": best and best[0], "at_2_m_deg": best and best[1], "walk_m": best and best[2]}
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


def usable(row: dict, azimuths, side: int) -> bool:
    """At one of these azimuths on this side: the source out of the picture, room for the arc, and the walk on the source's side after 2 m."""
    for a in azimuths:
        t = row["turned"][str(side * a)]
        if not t["in_picture"] and (t["arc_clear_m"] or 0) >= CLEAR_M and t["at_2_m_deg"] is not None and np.sign(t["at_2_m_deg"]) == side:
            return True
    return False


def tally(rows: list) -> dict:
    return {"places": len({(r["scene"], r["target"], round(r["xy"][0]), round(r["xy"][1])) for r in rows}),
            "targets": len({(r["scene"], r["target"]) for r in rows}), "scenes": len({r["scene"] for r in rows})}


def draw(rows: list, parts, per_scene: int, seed: int = SEED) -> dict:
    """How many starts a balanced draw gives: scenes in random order, each start to the least filled part and side it allows, a target used once."""
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for r in rows:
        by[r["scene"]].append(r)
    got = {(p, s): 0 for p in parts for s in (1, -1)}
    scenes = set()
    for _ in range(per_scene):
        for sc in rng.permutation(sorted(by)):
            for cell in sorted(got, key=lambda c: (got[c], c)):
                pool = [r for r in by[sc] if usable(r, PARTS[cell[0]], cell[1])]
                if pool:
                    pick = pool[int(rng.integers(len(pool)))]
                    by[sc] = [r for r in by[sc] if r["target"] != pick["target"]]
                    got[cell] += 1
                    scenes.add(sc)
                    break
    return {"starts": sum(got.values()), "scenes": len(scenes), **{f"{p}, {'left' if s > 0 else 'right'}": n for (p, s), n in got.items()}}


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
    for name, split, keep in (("training", "train_seen", lambda s: s not in turned), ("development", "test_unseen", lambda s: s in dev)):
        x = [r for r in rows if r["split"] == split and keep(r["scene"]) and r["scene"] not in bad and r["goal_to_source_m"] <= GOAL_M]
        here = [r for r in info if r["split"] == split and keep(r["scene"])]
        own = [r for r in x if r["at_m"] == 0]
        nat = [r for r in own if r["los"] and not r["own_in_picture"] and r["distance_m"] >= FAR_M]
        free = [r for r in x if r["los"] and r["distance_m"] >= FAR_M]
        b = {"scenes_with_files": len(here), "scenes_counted": len({r["scene"] for r in x}), "routes": len(own),
             "starts_as_they_are": {"in_acoustic_sight": sum(r["los"] for r in own), "and_out_of_the_picture": tally(nat), "of_them_starts": len(nat), "by_angle": {}},
             "places_in_acoustic_sight": tally(free), "turned": {}}
        for k, (lo, hi) in {"43 to 60": (0, 60), "60 to 110": (60, 110), "110 to 160": (110, 160), "160 to 180": (160, 181)}.items():
            y = [r for r in nat if lo <= abs(r["own_azimuth"]) < hi]
            b["starts_as_they_are"]["by_angle"][k] = {"left": sum(r["own_azimuth"] > 0 for r in y), "right": sum(r["own_azimuth"] < 0 for r in y),
                                                      "scenes": len({r["scene"] for r in y}),
                                                      "route_on_the_source_side_after_2_m": sum(bool(np.sign(r["own_at_2_m_deg"]) == np.sign(r["own_azimuth"])) for r in y)}
        for k, az in BINS.items():
            b["turned"][k] = {n: tally([r for r in free if usable(r, az, s)]) for n, s in (("left", 1), ("right", -1))}
        d = [r["distance_m"] for r in free if usable(r, PARTS["beside"], 1) or usable(r, PARTS["beside"], -1)]
        b["distance_m_10_50_90"] = np.quantile(d, [0.1, 0.5, 0.9]).round(1).tolist()
        two = ("beside", "behind to one side")
        b["balanced_draw"] = {"one per scene": draw(free, two, 1), "two per scene": draw(free, two, 2), "six per scene": draw(free, two, 6),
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
