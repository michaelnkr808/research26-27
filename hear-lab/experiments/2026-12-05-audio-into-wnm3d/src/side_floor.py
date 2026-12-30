#!/usr/bin/env python3
"""The starts on the simulator's own floor map (PLAN.md amendment "2026-12-26: the walks on the simulator's floor maps").

  side_floor.py check --results <results> --check3 <check3_full> --floor <results/side-scenes-v1> --out <results/side-starts-v2/floor-check.json>
                      (GN-Matrix's own routes through this reading of the maps; the map's corner against saved eyes)
  side_floor.py scan  --results ... --check3 ... --floor ... --out <local test-scan.jsonl>              (side_starts.py's scan on the test scenes; geometry only)
  side_floor.py mark  --results ... --check3 ... --floor ... --starts <scan.jsonl> [<scan.jsonl>] --out <local marked.jsonl>
  side_floor.py count --results ... --check3 ... --floor ... --starts <marked.jsonl> --out <results/side-starts-v2/floor.json>          (counts only, no ids)

From GN-Bench-Tools at 0ce8367 (GN_Bench_simulator.py): a cell of occupancy.png is passable from 200 up; a robot is stopped, and one that stands
there cannot leave, where a cell that is not passable lies within MARGIN cells (margins[-1], fixed in the code).
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import side_starts as S

PASSABLE, MARGIN, MEASURED_M, SPREAD_M, FRAME_M = 200, 4, 2.0, 0.2, 0.01
CAUSES = ("own side", "other side only", "first 2 m only", "rest of the route only")
TWO = ("beside", "behind to one side")


# ----------------------------------------------------------------------------- the simulator's map
class Floor:
    def __init__(self, folder: Path):
        from PIL import Image
        from scipy.ndimage import distance_transform_edt
        o = json.loads((folder / "occupancy.json").read_text(encoding="utf-8"))
        image = Image.open(folder / "occupancy.png")
        if image.mode != "L":
            raise SystemExit(f"the floor map is not 8-bit grey but {image.mode}")
        grey = np.asarray(image)
        self.h, self.w = grey.shape
        self.lower, self.upper, self.scale = o["lower"], o["upper"], float(o["scale"])
        self.corner = (float(o["min"][0]), float(o["max"][1]))
        self.right, self.bottom = self.corner[0] + self.w * self.scale, self.corner[1] - self.h * self.scale
        self.away = distance_transform_edt(np.pad(grey >= PASSABLE, 1, constant_values=True))[1:-1, 1:-1]
        if (grey >= PASSABLE).all():
            self.away = np.full(grey.shape, np.inf)

    def cells(self, world: np.ndarray) -> tuple:
        """transform_from_world_to_pixel."""
        sx, sy = (self.upper[0] - self.lower[0]) / self.w, (self.upper[1] - self.lower[1]) / self.h
        x = np.rint((-world[:, 0] - self.lower[0]) / sx - 0.5).astype(int)
        y = np.rint((self.upper[1] + world[:, 1]) / sy - 0.5).astype(int)
        return np.clip(x, 0, self.w - 1), np.clip(y, 0, self.h - 1)

    def free(self, world: np.ndarray, margin: int = MARGIN) -> np.ndarray:
        """Per place: no cell that is not passable within margin cells."""
        x, y = self.cells(np.asarray(world, dtype=float).reshape(-1, 2))
        return self.away[y, x] > margin

    def eye_of(self, pixel) -> list:
        """Where the simulator puts the eye of a raster point, in the splat frame."""
        return [self.right - float(pixel[0]) * self.scale, self.bottom + float(pixel[1]) * self.scale]

    def simulated(self, row: dict, world) -> list:
        """Where the simulator puts the eye of a place in an episode with this GN-Matrix row (transform_from_world_to_GS)."""
        m, (x, y) = S.simulator_map(row, *self.corner), np.asarray(world, dtype=np.float32).tolist()
        return [self.corner[0] + self.right - (m[0] * x + m[1]), self.corner[1] + self.bottom - (m[2] * y + m[3])]


def along(points: np.ndarray) -> np.ndarray:
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]


def verdict(floor: Floor, walk: np.ndarray, join_m: float, arcs: dict, side: int, driven: bool) -> dict:
    """The rule on one start, everything in world coordinates. walk: every place of the walk; join_m: where it joins the route; arcs: side to the plain turn;
    driven: a development or test start, whose first 2 m carry the margin too."""
    s = along(walk)
    out = {"own": bool(floor.free(walk[s <= join_m + 1e-9]).all() and floor.free(arcs[side]).all()), "other": bool(floor.free(arcs[-side]).all()),
           "first_2_m": bool(not driven or floor.free(walk[s <= MEASURED_M + 1e-9]).all()), "rest": bool(floor.free(walk, 0).all())}
    return {**out, "ok": all(out.values())}


def arcs_of(p, heading: float, azimuth: int, world) -> dict:
    """The plain turn of this angle to both sides, in world coordinates."""
    return {w: world(S.plain_arc(p, heading, w, math.radians(abs(azimuth)))) for w in (1, -1)}


def cause(v: dict) -> str | None:
    """The first reason a start is lost, or None."""
    return next((c for c, k in zip(CAUSES, ("own", "other", "first_2_m", "rest")) if not v[k]), None)


# ----------------------------------------------------------------------------- the scans
def test_scenes(floor: Path) -> set:
    return {p.name for p in floor.iterdir() if (p / "labels.json").exists()}


def test_jobs(a) -> list:
    """The test scenes as jobs of side_starts.scan_scene: the map's corner stands in for the saved eyes."""
    mat = a.results / "evalfs1-scenecheck/rlr/RLRAudioPropagationPkg/data/mp3d_material_config.json"
    jobs = []
    for scene, rows in S.rows_of(a.results, "test_unseen").items():
        folder = a.floor / scene
        if (folder / "labels.json").exists():
            f = Floor(folder)
            known = [((r["path_raster_world_x"][0], r["path_raster_world_y"][0]), f.eye_of((r["path_raster_pixel_x"][0], r["path_raster_pixel_y"][0]))) for r in rows]
            jobs.append(("test_unseen", scene, str(folder), str(mat), rows, known))
    return jobs


def frame_gap(floor: Floor, routes: list, A, b) -> float:
    """Largest distance between a route's first eye in the scan's frame and in the simulator's own; routes too narrow for a map are not asked."""
    gap = [np.abs(A @ [r["path_raster_world_x"][0], r["path_raster_world_y"][0]] + b - floor.eye_of((r["path_raster_pixel_x"][0], r["path_raster_pixel_y"][0]))).max()
           for r in routes if S.spread(r) >= SPREAD_M]
    return float(max(gap, default=0.0))


def jobs_of(a) -> dict:
    return {(j[0], j[1]): j for j in S.scan_jobs(a.results, a.check3) + test_jobs(a)}


def mark_scene(job) -> list:
    """Every place and angle side_starts.py would allow in a scene gets the rule's verdict and "on_floor". A scene whose frame in the scan is not the
    simulator's loses all its places."""
    import geometry
    (split, scene, folder, mat, routes, known), rows, floor_dir = job
    places = [r for r in rows if "at_m" in r and "turned" in r]
    if not places:
        return rows
    floor = Floor(Path(floor_dir) / scene)
    A, b, _, _ = S.scene_frame(routes, known)
    if frame_gap(floor, routes, A, b) > FRAME_M:
        return [r for r in rows if "at_m" not in r]
    back = np.linalg.inv(A).T
    world = lambda p: (p - b) @ back
    structure, labels = geometry.load_scene_files(Path(folder))
    tree = S.obstacles(folder, mat, structure, labels)
    centre = {str(x.get("ins_id")): geometry.box_corners(x).mean(0)[:2] for x in labels if "bounding_box" in x}
    path = {str(r["trajectory_id"]): np.c_[r["path_raster_world_x"], r["path_raster_world_y"]].astype(float) @ A.T + b for r in routes}
    for r in places:
        route = path[str(r["id"])]
        i = int(np.searchsorted(along(route), r["at_m"]))
        v = centre[str(r["target"])] - route[i]
        for az, t in r["turned"].items():
            side = 1 if int(az) > 0 else -1
            if not S.allowed(r, (abs(int(az)),), side):
                continue
            h = math.atan2(v[1], v[0]) - math.radians(int(az))
            c, walk, n = S.best_walk(tree, route[i], h, side, route[i:])
            if abs(c - t["arc_clear_m"]) > 1e-9:
                raise SystemExit("the walk is not the scan's")
            t["floor"] = verdict(floor, world(walk), float(along(world(walk))[n - 1]), arcs_of(route[i], h, int(az), world), side, split == "test_unseen")
            t["on_floor"] = t["floor"]["ok"]
    return rows


def cmd_scan(a) -> int:
    jobs = test_jobs(a)
    with get_context("spawn").Pool(a.workers) as pool, a.out.open("w", encoding="utf-8") as fh:
        for rows in pool.imap_unordered(S.scan_scene, jobs):
            fh.writelines(json.dumps(r) + "\n" for r in rows)
    print(len(jobs), "test scenes scanned")
    return 0


def cmd_mark(a) -> int:
    by = defaultdict(list)
    for p in a.starts:
        for r in map(json.loads, p.read_text(encoding="utf-8").splitlines()):
            by[r["split"], r["scene"]].append(r)
    jobs = jobs_of(a)
    want = {k for k in by if (a.floor / k[1] / "occupancy.png").exists()}
    with get_context("spawn").Pool(a.workers) as pool, a.out.open("w", encoding="utf-8") as fh:
        for rows in pool.imap(mark_scene, [(jobs[k], by[k], str(a.floor)) for k in by if k in want]):
            fh.writelines(json.dumps(r) + "\n" for r in rows)
    print(len(want), "scenes marked,", len(by) - len(want), "without a floor map left out")
    return 0


# ----------------------------------------------------------------------------- counting
def sets_of(a) -> dict:
    from side_walks import SETS, scenes_of
    return {**{k: (split, scenes, SETS[k]) for k, (split, scenes) in scenes_of(a.results).items()}, "test": ("test_unseen", test_scenes(a.floor), 1)}


def cmd_count(a) -> int:
    allrows = [json.loads(x) for p in a.starts for x in p.read_text(encoding="utf-8").splitlines()]
    narrow = {(split, scene, str(r["trajectory_id"])) for (split, scene), j in jobs_of(a).items() for r in j[4] if S.spread(r) < SPREAD_M}
    allrows = [r for r in allrows if "at_m" not in r or (r["split"], r["scene"], str(r["id"])) not in narrow]
    out = {"what": "possible starts on the simulator's own floor maps; geometry only, no model and no sound", "rule": {"passable_from": PASSABLE, "margin_cells": MARGIN, "cell_m": S.SCALE, "measured_m": MEASURED_M}}
    for name, (split, scenes, per_scene) in sets_of(a).items():
        free = S.free_places(allrows, split, lambda s: s in scenes)
        cases = [(r, az, t) for r in free for az, t in r["turned"].items() if 60 <= abs(int(az)) <= 150 and "floor" in t]
        lost = [(r["scene"], cause(t["floor"])) for r, az, t in cases if not t["on_floor"]]
        plain = [{**r, "turned": {k: {**t, "on_floor": True} for k, t in r["turned"].items()}} for r in free]
        before, after = S.draw(plain, TWO, per_scene), S.draw(free, TWO, per_scene)
        drawn = [(r["scene"], cause(r["turned"][str(r["azimuth"])]["floor"])) for r in S.pick(plain, TWO, per_scene)]
        ok = {r["scene"] for r, az, t in cases if t["on_floor"]}
        out[name] = {"scenes": len(scenes), "place_and_angle_before": {"n": len(cases), "scenes": len({r["scene"] for r, _, _ in cases})},
                     "after": {"n": len(cases) - len(lost), "scenes": len(ok)}, "lost_by_first_cause": dict(Counter(c for _, c in lost)),
                     "scenes_with_nothing_left": len({r["scene"] for r, _, _ in cases} - ok),
                     "failing_each_part": {k: sum(not t["floor"][k] for _, _, t in cases) for k in ("own", "other", "first_2_m", "rest")},
                     "scenes_left_if_only_this_part_were_asked": {k: len({r["scene"] for r, _, t in cases if t["floor"][k]}) for k in ("own", "other", "first_2_m", "rest")},
                     "draw_before": {**before, "of_them_lost": {c: {"starts": sum(k == c for _, k in drawn), "scenes": len({s for s, k in drawn if k == c})} for c in CAUSES}}, "draw_after": after}
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


def cmd_check(a) -> int:
    """GN-Matrix made its routes on these maps, so they show whether the maps are read the right way round."""
    out = {"what": "GN-Matrix's own routes on the floor maps, read as the simulator reads them", "scenes": 0, "scenes_with_saved_eyes": 0, "of_them_off_by_more_than_1_cm": 0, "largest_gap_of_the_others_m": 0.0}
    known = {(j[0], j[1]): j for j in S.scan_jobs(a.results, a.check3)}
    for split in S.SPLITS:
        n, gap = Counter(), Counter()
        for scene, rows in S.rows_of(a.results, split).items():
            if not (a.floor / scene / "occupancy.png").exists():
                continue
            f, out["scenes"] = Floor(a.floor / scene), out["scenes"] + 1
            if known.get((split, scene), [None] * 6)[5]:
                g = frame_gap(f, rows, *S.scene_frame(rows, known[split, scene][5])[:2])
                out["scenes_with_saved_eyes"] += 1
                if g > FRAME_M:
                    out["of_them_off_by_more_than_1_cm"] += 1
                else:
                    out["largest_gap_of_the_others_m"] = max(out["largest_gap_of_the_others_m"], g)
            for r in rows:
                w, p = np.c_[r["path_raster_world_x"], r["path_raster_world_y"]].astype(float), np.c_[r["path_raster_pixel_x"], r["path_raster_pixel_y"]].astype(int)
                gap[int(np.abs(np.stack(f.cells(w), 1) - p).max())] += 1
                n["routes"] += 1
                n["places"] += len(w)
                n["places free with the margin"] += int(f.free(w).sum())
                for m in (0, MARGIN):
                    n[f"routes free throughout, margin {m}"] += bool(f.free(w, m).all())
        out[split] = {**n, "largest_gap_to_the_listed_pixel": dict(sorted(gap.items()))}
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c, f in {"check": cmd_check, "scan": cmd_scan, "mark": cmd_mark, "count": cmd_count}.items():
        s = sub.add_parser(c)
        for k in ("results", "check3", "floor", "out"):
            s.add_argument(f"--{k}", required=True, type=Path)
        if c in ("mark", "count"):
            s.add_argument("--starts", required=True, type=Path, nargs="+")
        s.add_argument("--workers", type=int, default=8)
        s.set_defaults(run=f)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; never overwritten")
    return a.run(a)


if __name__ == "__main__":
    raise SystemExit(main())
