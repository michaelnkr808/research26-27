#!/usr/bin/env python3
"""PLAN amendment 2026-12-25 on the near-silent windows, items A and B: whether our acoustic mesh leaves a way through the
air from the listener to the source, and what Step 2's cue points at in audible out-of-sight windows. Ours. Reads saved
files and the pinned scene files, writes counts and shares without ids.

  python near_silent_why.py --results RESULTS --scenes DIR [DIR ...] --materials mp3d_material_config.json --out OUT.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parent.parent.parent
for p in (HERE, HERE.parent.parent / "2026-11-26-step2-audio-check" / "src", LAB / "src"):
    sys.path.insert(0, str(p))

import near_silent_read as N  # noqa: E402
import step2lib as S2  # noqa: E402
import teacher_turns as TT  # noqa: E402

QUIET_DBFS, AUDIBLE_DBFS, MIN_LAT = -130.0, -100.0, 20.0
CELLS = (0.05, 0.10)
SNAP_M, MARGIN_M = 0.15, 0.5
KNOWN_OPEN_MIN, CLOSED_MIN, MAX_MOVE = 0.95, 0.80, 0.10
AHEAD_M = (2.0, 1.0, 4.0)
TURNS = ((8, 5.0), (32, 15.0))
MIN_N, MIN_SCENES = 100, 10
DOOR_MIN_HEIGHT_M, DOOR_MAX_THICK_M, DOOR_AT_HOLE_M = 1.7, 0.35, 0.3
REPAIRS = ("door_boxes_out", "boxes_around_the_source_out", "both_out", "both_and_walked_through_out")
NAMES = ("open", "boxed_in", "walk_cut", "not_placed")


def group_of(level: float) -> str:
    return "quiet" if level < QUIET_DBFS else "audible" if level > AUDIBLE_DBFS else "between"


def surface_points(tri: np.ndarray, spacing: float) -> np.ndarray:
    out = []
    steps = lambda x: np.linspace(0.0, 1.0, max(1, int(np.ceil(np.linalg.norm(x) / spacing))) + 1)
    for t in tri:
        k = int(np.argmax([np.linalg.norm(t[(i + 2) % 3] - t[(i + 1) % 3]) for i in range(3)]))
        a, b, c = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
        u, v = (x.ravel() for x in np.meshgrid(steps(b - a), steps(c - a)))
        inside = u + v <= 1.0
        out.append(a + u[inside, None] * (b - a) + v[inside, None] * (c - a))
        out.append(b + steps(c - b)[:, None] * (c - b))
    return np.concatenate(out)


class Grid:
    def __init__(self, lo, hi, cell: float):
        self.lo, self.cell = np.asarray(lo) - MARGIN_M, cell
        self.shape = tuple(int(x) for x in np.ceil((np.asarray(hi) + MARGIN_M - self.lo) / cell).astype(int) + 1)

    def index(self, p) -> np.ndarray:
        return np.floor((np.atleast_2d(p) - self.lo) / self.cell).astype(int)

    def flat(self, p) -> np.ndarray:
        return np.unique(np.ravel_multi_index(self.index(p).T, self.shape))

    def regions(self, closed_flat) -> np.ndarray:
        from scipy.ndimage import label
        free = np.ones(self.shape, dtype=bool)
        free.reshape(-1)[closed_flat] = False
        return label(free)[0]

    def place(self, regions, p) -> int:
        i = self.index(p)[0]
        if regions[tuple(i)]:
            return int(regions[tuple(i)])
        r = int(np.ceil(SNAP_M / self.cell))
        lo, hi = np.maximum(i - r, 0), np.minimum(i + r + 1, self.shape)
        w = np.argwhere(regions[tuple(slice(a, b) for a, b in zip(lo, hi))] > 0) + lo
        if not len(w):
            return 0
        d = np.linalg.norm(self.lo + (w + 0.5) * self.cell - np.asarray(p), axis=1)
        k = int(np.argmin(d))
        return int(regions[tuple(w[k])]) if d[k] <= SNAP_M else 0


def name_of(listener: int, end: int, source: int) -> str:
    if not (listener and end and source):
        return "not_placed"
    return "open" if listener == source else "boxed_in" if listener == end else "walk_cut"


def crossings(eyes: np.ndarray, tri: np.ndarray) -> list:
    a, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    out = []
    for i in range(len(eyes) - 1):
        d = eyes[i + 1] - eyes[i]
        if not np.any(d):
            continue
        h = np.cross(d, e2)
        det = (e1 * h).sum(1)
        ok = np.abs(det) > 1e-12
        f = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        s = eyes[i] - a
        u = f * (s * h).sum(1)
        q = np.cross(s, e1)
        v = f * (q @ d)
        t = f * (e2 * q).sum(1)
        hit = np.flatnonzero(ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1))
        if len(hit):
            k = hit[np.argmin(t[hit])]
            out.append((i, int(k), eyes[i] + t[k] * d))
    return out


def is_door_box(corners: np.ndarray, doors: list) -> bool:
    lo, hi = corners.min(0), corners.max(0)
    a = np.radians(np.arange(0, 180))
    p = corners[:, :2] @ np.stack([np.cos(a), np.sin(a)])
    c = corners[:, :2].mean(0)
    return bool(hi[2] - lo[2] > DOOR_MIN_HEIGHT_M and np.ptp(p, axis=0).min() < DOOR_MAX_THICK_M
                and any(np.linalg.norm(np.clip(c, h.min(0), h.max(0)) - c) <= DOOR_AT_HOLE_M for h in doors))


def scene_job(job) -> list:
    import geometry
    scene_dir, materials, episodes = job
    structure, labels = geometry.load_scene_files(Path(scene_dir))
    mesh = geometry.build_scene_mesh(Path(scene_dir), Path(materials), lambda q: np.asarray(q, dtype=np.float64))
    V, F = mesh.vertices, mesh.faces.astype(int)
    parts = [(p.kind, str(p.ident), str(p.label), p.face_start, p.face_end) for p in mesh.parts]
    owner = np.empty(len(F), dtype=int)
    for i, p in enumerate(parts):
        owner[p[3]:p[4]] = i
    holes = [np.asarray(h["profile"], dtype=float)[:, :2] for h in structure.get("holes", []) if h.get("profile")]
    kinds = [str(h.get("type", "")) for h in structure.get("holes", []) if h.get("profile")]
    doors = [h for h, k in zip(holes, kinds) if k.upper() in ("DOOR", "OPENING")]
    byid = {str(x.get("ins_id")): x for x in labels if "bounding_box" in x}
    door_boxes = {i for i, p in enumerate(parts) if p[0] == "box" and is_door_box(geometry.box_corners(byid[p[1]]), doors)}
    filled = sum(any(np.linalg.norm(np.clip(c, h.min(0), h.max(0)) - c) <= DOOR_AT_HOLE_M for c in
                     (geometry.box_corners(byid[parts[i][1]])[:, :2].mean(0) for i in door_boxes)) for h in doors)
    grids = []
    for c in CELLS:
        g = Grid(V.min(0), V.max(0), c)
        grids.append((g, [g.flat(surface_points(V[F[p[3]:p[4]]], c / 4)) if p[4] > p[3] else np.empty(0, int) for p in parts]))
    out = []
    for ep in episodes:
        eyes, src = np.asarray(ep["eyes"], dtype=float), np.asarray(ep["source"], dtype=float)
        keep = [i for i, p in enumerate(parts) if not (p[0] == "box" and p[1] == str(ep["target"]))]
        rec = {"episode_id": ep["episode_id"], "faces_match": int(sum(parts[i][4] - parts[i][3] for i in keep)) == ep["n_faces"],
               "names": {}, "scene": Path(scene_dir).name, "openings": len(doors), "openings_filled": filled}
        for (g, cells), c in zip(grids, CELLS):
            reg = g.regions(np.unique(np.concatenate([cells[i] for i in keep])))
            s, e = g.place(reg, src), g.place(reg, eyes[-1])
            rec["names"][str(c)] = {f: name_of(g.place(reg, eyes[f]), e, s) for f in ep["frames"]}
        faces = np.flatnonzero(np.isin(owner, keep))
        cr = crossings(eyes, V[F[faces]])
        inside = {i for i in keep if parts[i][0] == "box" and parts[i][1] in ep["containers"]}
        walked = {int(owner[faces[k]]) for _, k, _ in cr if parts[owner[faces[k]]][0] == "box"}
        (g, cells), rec["repairs"] = grids[0], {}
        for r, drop in (("door_boxes_out", door_boxes), ("boxes_around_the_source_out", inside), ("both_out", door_boxes | inside),
                        ("both_and_walked_through_out", door_boxes | inside | walked)):
            reg = g.regions(np.unique(np.concatenate([cells[i] for i in keep if i not in drop])))
            s, e = g.place(reg, src), g.place(reg, eyes[-1])
            rec["repairs"][r] = {f: name_of(g.place(reg, eyes[f]), e, s) for f in ep["frames"]}
        rec["crossings"] = []
        for i, k, at in cr:
            kind, _, cat, _, _ = parts[owner[faces[k]]]
            near = [kinds[j] for j, h in enumerate(holes) if np.linalg.norm(np.clip(at[:2], h.min(0), h.max(0)) - at[:2]) <= 1.0]
            rec["crossings"].append({"frame": i, "kind": kind, "label": cat, "opening_within_1_m": sorted(set(near))})
        out.append(rec)
    return out


def shares(names) -> dict:
    c, n = Counter(names), len(names)
    return {"n": n, **{k: c[k] / n if n else None for k in NAMES}}


def reading_a(table: dict) -> str:
    a, b = table["0.05"], table["0.1"]
    if a["line_of_sight"]["open"] is None or a["line_of_sight"]["open"] < KNOWN_OPEN_MIN:
        return "not read: line-of-sight windows do not come out open"
    if any(abs(a[g][k] - b[g][k]) > MAX_MOVE for g in ("quiet", "audible") for k in NAMES):
        return "not read: the shares move with the cell size"
    q = a["quiet"]
    if q["boxed_in"] + q["walk_cut"] >= CLOSED_MIN and a["audible"]["open"] >= CLOSED_MIN:
        return "sound through walls only; mostly " + ("our source placement" if q["boxed_in"] >= q["walk_cut"] else "our mesh")
    if q["boxed_in"] + q["walk_cut"] < CLOSED_MIN:
        return "an air path exists in too many quiet windows; the settings are the suspect"
    return "the quiet windows are closed off, but too many audible ones are too"


def boot_share(hits, scenes) -> dict:
    hits, scenes = np.asarray(hits, dtype=float), np.asarray(scenes)
    if not len(hits):
        return {"n": 0, "n_scenes": 0, "share": None}
    uniq, inv = np.unique(scenes, return_inverse=True)
    S = len(uniq)
    counts = np.random.default_rng(N.BOOT["seed"]).multinomial(S, np.full(S, 1.0 / S), size=N.BOOT["resamples"]).astype(float)
    b = (counts @ np.bincount(inv, weights=hits, minlength=S)) / (counts @ np.bincount(inv, minlength=S))
    lo, hi = np.quantile(b, [0.025, 0.975])
    return {"n": len(hits), "n_scenes": S, "share": float(hits.mean()), "lo": float(lo), "hi": float(hi)}


def reading_b(b: dict) -> str:
    if b["n"] < MIN_N or b["n_scenes"] < MIN_SCENES:
        return "not read: too few windows or scenes"
    return ("the audible cue points at the way there, not at the source" if b["lo"] > 0.5 else
            "the audible cue points at the source" if b["hi"] < 0.5 else "at neither, as far as shown")


def ahead(eyes: np.ndarray, forward, frame: int, metres: float) -> float:
    seg = np.linalg.norm(np.diff(eyes[frame:], axis=0), axis=1)
    far = np.concatenate([[0.0], np.cumsum(seg)])
    i = min(int(np.searchsorted(far, metres)), len(far) - 1)
    if far[i] < 1e-6:
        return 0.0
    return float(S2.source_direction(eyes[frame], forward, eyes[frame + i])["lateral_deg"])


def sided(x: float, least: float) -> int:
    return 0 if abs(x) < least else (1 if x > 0 else -1)


def read_b(units: list) -> dict:
    cue = [u for u in units if u["cue"]]
    out = {"windows": len(units), **{f"cue_{k}": sum(v(u) for u in units) / len(units) for k, v in (
        ("none", lambda u: u["cue"] == 0), ("source_side", lambda u: u["cue"] == u["source"]),
        ("other_side", lambda u: u["cue"] == -u["source"]))},
        "source_side_among_cues": boot_share([u["cue"] == u["source"] for u in cue], [u["scene"] for u in cue])}
    ways = [f"ahead_{m:g}" for m in AHEAD_M] + [f"turn_{h}" for h, _ in TURNS]
    for w in ways:
        has = [u for u in cue if u[w]]
        opp = [u for u in has if u[w] == -u["source"]]
        out[w] = {"way_side_among_cues": boot_share([u["cue"] == u[w] for u in has], [u["scene"] for u in has]),
                  "opposite_sides_cue_on_the_way": boot_share([u["cue"] == u[w] for u in opp], [u["scene"] for u in opp])}
        for e in (True, False):
            o = [u for u in opp if u["enclosed"] == e]
            out[w][f"opposite_{'enclosed' if e else 'not_enclosed'}"] = boot_share([u["cue"] == u[w] for u in o], [u["scene"] for u in o])
        out[w]["source_and_way_on_the_same_side"] = (
            sum(u[w] == u["source"] for u in units if u[w]) / max(1, sum(bool(u[w]) for u in units)))
        for f in ("t1", "ild_ipd"):
            o = [u for u in units if u[w] == -u["source"] and u.get(f)]
            out[w][f"opposite_probe_{f}_on_the_way"] = boot_share([np.mean([s == u[w] for s in u[f]]) for u in o], [u["scene"] for u in o])
    out["reading"] = reading_b(out["ahead_2"]["opposite_sides_cue_on_the_way"])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="why windows are near-silent and what the audible cue points at")
    ap.add_argument("--results", required=True)
    ap.add_argument("--scenes", nargs="+", required=True)
    ap.add_argument("--materials", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--local-out", default=None, help="per-window names and units, holds ids")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    run = Path(a.results) / "stopd-v1"
    gain = float(json.loads((run / "gain.json").read_text(encoding="utf-8"))["gain_db"])
    rows = {(r["episode_id"], r["k"]): r for r in N.read_jsonl(run / "windows" / "main" / "windows.jsonl") if r["draw"] == "main"}
    for r in rows.values():
        r["group"] = group_of(r["level_dbfs"] + gain)
    by_ep = {}
    for (e, k), r in rows.items():
        by_ep.setdefault(e, []).append(r)
    occ = [r for r in rows.values() if not r["los"]]
    out = {"what": "PLAN amendment 2026-12-25, near-silent windows, items A and B", "windows": len(rows),
           "out_of_sight": dict(Counter(r["group"] for r in occ)),
           "A1": {"quiet_by_enclosed": {str(v): {"n": len(m := [r for r in occ if r["enclosed"] == v]),
                                                 "quiet": sum(r["group"] == "quiet" for r in m) / max(1, len(m))} for v in (True, False)},
                  "quiet_by_distance_m": {f"{lo}-{hi}": {"n": len(m := [r for r in occ if lo <= r["distance_m"] < hi]),
                                                         "quiet": sum(r["group"] == "quiet" for r in m) / max(1, len(m))}
                                          for lo, hi in ((0, 2), (2, 4), (4, 8), (8, 99))},
                  "episodes": dict(Counter("all" if q == len(o) else "none" if q == 0 else "part" for q, o in (
                      (sum(r["group"] == "quiet" for r in v if not r["los"]), [r for r in v if not r["los"]]) for v in by_ep.values()) if o))}}
    poses = {e: json.loads((run / "export" / "poses" / f"{e}.json").read_text(encoding="utf-8")) for e in by_ep}
    where, jobs = {}, {}
    for d in a.scenes:
        for p in Path(d).iterdir():
            if (p / "structure.json").exists() and (p / "labels.json").exists():
                where.setdefault(p.name, p)
    for e, v in by_ep.items():
        sc = v[0]["scene"]
        if sc not in where:
            continue
        rec = json.loads((run / "paths" / "main" / "episodes" / e / "episode.json").read_text(encoding="utf-8"))
        jobs.setdefault(sc, []).append({"episode_id": e, "eyes": [f["gs_eye"] for f in poses[e]["frames"]], "source": rec["source_gs"],
                                        "target": poses[e]["target_ins_id"], "n_faces": rec["mesh_report"]["n_faces"],
                                        "containers": [str(x) for x in rec["source_inside_other_boxes"]],
                                        "frames": [r["frame"] for r in v]})
    with get_context("spawn").Pool(a.workers) as pool:
        got = [r for v in pool.imap_unordered(scene_job, [(str(where[s]), a.materials, v) for s, v in sorted(jobs.items())]) for r in v]
    bad = [r for r in got if not r["faces_match"]]
    good = {r["episode_id"]: r for r in got if r["faces_match"]}
    names = {c: {(e, r["k"]): good[e]["names"][c][r["frame"]] for e in good for r in by_ep[e]} for c in map(str, CELLS)}
    pick = {"line_of_sight": lambda r: r["los"], "quiet": lambda r: not r["los"] and r["group"] == "quiet",
            "between": lambda r: not r["los"] and r["group"] == "between", "audible": lambda r: not r["los"] and r["group"] == "audible"}
    table = {c: {g: shares([n for k, n in names[c].items() if f(rows[k])]) for g, f in pick.items()} for c in names}
    first = Counter()
    for k, n in names["0.05"].items():
        if n == "walk_cut" and pick["quiet"](rows[k]):
            x = next((c for c in good[k[0]]["crossings"] if c["frame"] >= rows[k]["frame"]), None)
            first["no surface crossed" if x is None else f"{x['kind']}: {x['label']}" + (
                f" (opening within 1 m: {', '.join(x['opening_within_1_m']) or 'none'})" if x["kind"] == "wall" else "")] += 1
    out["A2"] = {"scenes_in_stopd": len({r["scene"] for r in rows.values()}), "scenes_with_files": len(jobs),
                 "episodes_read": len(good), "episodes_whose_mesh_differs_from_the_render": len(bad), "shares": table,
                 "quiet_enclosed": shares([n for k, n in names["0.05"].items() if pick["quiet"](rows[k]) and rows[k]["enclosed"]]),
                 "quiet_not_enclosed": shares([n for k, n in names["0.05"].items() if pick["quiet"](rows[k]) and not rows[k]["enclosed"]]),
                 "episodes_with_a_crossing": sum(bool(r["crossings"]) for r in good.values())}
    per_scene = {r["scene"]: r for r in got}.values()
    out["beyond_the_amendment"] = {
        "openings": sum(r["openings"] for r in per_scene), "openings_filled_by_a_door_box": sum(r["openings_filled"] for r in per_scene),
        "scenes_with_a_filled_opening": sum(r["openings_filled"] > 0 for r in per_scene),
        "shares_after_repair": {x: {g: shares([good[k[0]]["repairs"][x][rows[k]["frame"]] for k in names["0.05"] if f(rows[k])])
                                    for g, f in pick.items()} for x in REPAIRS}}
    out["A3"] = reading_a(table)
    out["A4_first_crossing_of_quiet_walk_cut_windows"] = dict(first.most_common(25))
    probe = {}
    for r in N.read_jsonl(run / "predictions.jsonl"):
        f = r["key"].split("/")[0]
        if r["key"] == f"{f}/newest/b/occluded/all/two_ear" and f in ("t1", "ild_ipd"):
            probe[f, r["episode_id"], r["k"]] = [1 if x > 0 else -1 for x in r["pred_azimuth_deg"]]
    units = []
    for e, v in by_ep.items():
        eyes = np.array([f["gs_eye"] for f in poses[e]["frames"]], dtype=float)
        ext = TT.collector_ext(poses[e])
        for r in v:
            if r["los"] or r["group"] != "audible" or abs(r["lateral_deg"]) < MIN_LAT:
                continue
            u = {"episode_id": e, "k": r["k"], "scene": r["scene"], "enclosed": r["enclosed"], "cue": int(r["cue_side"]), "source": int(r["true_side"])}
            fwd = poses[e]["frames"][r["frame"]]["gs_forward"]
            for m in AHEAD_M:
                u[f"ahead_{m:g}"] = sided(ahead(eyes, fwd, r["frame"], m), MIN_LAT)
            act = np.degrees(TT.nav_actions(ext, r["k"])[:, 2].astype(float))
            for h, least in TURNS:
                u[f"turn_{h}"] = sided(float(act[:h].sum()), least)
            for f in ("t1", "ild_ipd"):
                u[f] = probe.get((f, e, r["k"]))
            units.append(u)
    out["B"] = read_b(units)
    d2 = [r for r in N.read_jsonl(run / "windows" / "draw2" / "windows.jsonl")]
    both = [(rows[r["episode_id"], r["k"]], r) for r in d2 if (r["episode_id"], r["k"]) in rows]
    both = [(x, y) for x, y in both if not x["los"] and x["group"] == "audible" and abs(x["lateral_deg"]) >= MIN_LAT]
    sides = [(x, y) for x, y in both if x["cue_side"] and y["cue_side"]]
    out["B"]["two_draws"] = {"windows": len(both), "cue_in_both": len(sides), "episodes": len({x["episode_id"] for x, _ in sides}),
                             "same_side": sum(x["cue_side"] == y["cue_side"] for x, y in sides) / max(1, len(sides))}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    if a.local_out:
        Path(a.local_out).write_text(json.dumps({"names": {f"{e}|{k}": n for (e, k), n in names["0.05"].items()}, "units": units}) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
