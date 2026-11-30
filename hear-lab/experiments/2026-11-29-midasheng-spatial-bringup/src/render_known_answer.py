#!/usr/bin/env python3
"""Render the known-answer clips (PLAN.md Part 2): a telephone ring from one source in line of sight, clearly left or
clearly right of a listener that stays in place, in InteriorGS train_seen rooms, with RLR and the MIT KEMAR head.

Runs on the rented Linux x64 machine (the RLR library ships Linux binaries only), in the Step 2 audio environment
(../../2026-11-26-step2-audio-check/src/requirements-step2.txt), before run_model.py. Reuses hear-lab/src (RLR binding,
geometry, poses, box helpers) and the Step 2 library (step2lib, render_audio's preflight and source loader); nothing of
Step 2 is copied. Design, numbers and pass bars: ../PLAN.md; every parameter: ../config.yaml.

Per scene (the first distinct scenes of Step 2's frozen order):
  1. the floor plan and boxes as a triangle mesh in the InteriorGS frame (no box left out: there is no target object);
  2. candidate listener positions on a grid inside the rooms, away from walls and boxes; for each candidate, in a seeded
     order, a seeded heading and the 6 source positions (2.0 m, azimuth +-30, 60, 90), each tested for: inside the same
     room, clear of the walls and of every box, and in line of sight (RLR any-hit ray after a simulate, as Step 2);
     the first positions_per_scene candidates that pass all 6 are kept (at least min_position_separation_m apart);
  3. per kept position and azimuth: a fresh context, the listener and the source, one simulate, the two-ear impulse
     response, the interaural-time-difference check (not barred), the clip: the looped ring through that one response
     as if it had played for ever (step2lib.step_block), two-ear and one-channel (mean of the two ears).
If a scene cannot give its positions it is skipped with its reason and the next distinct scene of the frozen order is
tried (PLAN amendment 2026-11-29, scene walk), at most part2.scene_walk_max scenes; if fewer than scenes_n scenes give
their positions the run stops (exit 4).

Outputs under --out: clips/<clip_id>_{two_ear,one_channel}.wav (local only), local/clips_geometry.jsonl (positions, local only),
clips.csv, preflight.json, render_config.json (committed; scene ids, azimuths and cue checks, no coordinates or box-derived counts; those are in local/scene_info.json).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
STEP2_SRC = Path(os.environ.get("STEP2_SRC") or EXP.parent / "2026-11-26-step2-audio-check" / "src")
SHARED = Path(os.environ.get("HEAR_LAB_SRC") or EXP.parents[1] / "src")
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(STEP2_SRC))
sys.path.insert(2, str(SHARED))

import midasheng_lib as ml  # noqa: E402
import step2lib as s2  # noqa: E402
import render_audio as ra  # noqa: E402  (Step 2: preflight, load_source)

CLIPS_CSV_FIELDS = ["clip_id", "scene", "position_index", "azimuth_deg", "true_side", "distance_m", "duration_s",
                    "los", "itd_ms", "ild_db", "cue_side", "itd_sign_matches", "ir_samples", "simulate_s",
                    "rms_dbfs_two_ear", "peak_abs_two_ear", "start_offset_samples"]


def _lib(rlr_root: Path):
    return ra._lib(rlr_root)           # looked up at call time so a test can replace it


def committed_scene_info(infos) -> list:
    """What render_config.json (committed) keeps per scene: id, positions picked, error, wall time. The room, box,
    candidate and mesh counts are floor-plan and box derived and go to local/scene_info.json only."""
    return [{k: i[k] for k in ("scene", "n_positions_picked", "error", "wall_s") if k in i} for i in infos]


def clip_id(scene: str, position_index: int, azimuth_deg: float) -> str:
    return f"{scene}_p{position_index}_az{int(round(azimuth_deg)):+d}"


def scene_inputs(scene_dir: Path):
    """Room polygons (xy), the boxes' corner arrays, and the target-free mesh inputs of one scene."""
    import c3lib
    import geometry

    structure, labels = geometry.load_scene_files(scene_dir)
    rooms = []
    for r in structure.get("rooms", []):
        poly = np.asarray(r["profile"], dtype=np.float64)[:, :2]
        rooms.append(poly)
    boxes = []
    for e in labels:
        if "bounding_box" not in e or str(e.get("label", "")).strip().lower() in geometry.STRUCTURAL_LABELS:
            continue
        c = c3lib.box_corners(e)
        if c is not None:
            boxes.append(c)
    return rooms, Boxes(boxes)


class Boxes:
    """The scene's labels.json boxes (8-corner arrays). clear(point, margin) is True when the point is outside every box
    inflated by margin (c3lib.points_in_box, margin along each box edge). An axis-aligned prefilter (the box's bounding box
    grown by 1.5 x margin, which holds the oriented box inflated by margin since sqrt(2) < 1.5) keeps it fast."""

    def __init__(self, corner_list):
        self.items = list(corner_list)
        self.lo = np.array([c.min(axis=0) for c in self.items], dtype=np.float64).reshape(-1, 3)
        self.hi = np.array([c.max(axis=0) for c in self.items], dtype=np.float64).reshape(-1, 3)

    def __len__(self):
        return len(self.items)

    def clear(self, point, margin: float) -> bool:
        import c3lib
        p = np.asarray(point, dtype=np.float64)
        if len(self.items) == 0:
            return True
        m = 1.5 * float(margin)
        near = np.nonzero(np.all((p >= self.lo - m) & (p <= self.hi + m), axis=1))[0]
        for i in near:
            try:
                if bool(c3lib.points_in_box(p[None, :], self.items[i], margin=margin)[0]):
                    return False
            except Exception:                                   # a box with an unusual corner layout: its axis-aligned box
                if bool(np.all(p >= self.lo[i] - margin) and np.all(p <= self.hi[i] + margin)):
                    return False
        return True


def render_scene(scene: str, scene_index: int, cfg: dict, args, source: np.ndarray, out: Path) -> dict:
    import geometry
    import poses
    import rlr_binding as rlr
    from scipy.io import wavfile

    p2, dc, rc = cfg["part2"], cfg["direction_check"], cfg["rlr"]
    sr = int(rc["sample_rate_hz"])
    scene_dir = Path(args.scenes_root) / scene
    t_scene = time.perf_counter()
    rooms, boxes = scene_inputs(scene_dir)
    mat = Path(args.rlr_root) / "RLRAudioPropagationPkg/data/mp3d_material_config.json"
    mesh = geometry.build_scene_mesh(scene_dir, mat, lambda q: np.asarray(q, dtype=np.float64), exclude_ins_ids=[])
    azs = ml.azimuth_list(p2["abs_azimuths_deg"])
    rng = np.random.default_rng([int(cfg["seed"]), scene_index])
    cand, cand_room = [], []
    for ri, poly in enumerate(rooms):
        g = ml.grid_in_room(poly, float(p2["grid_spacing_m"]), float(p2["wall_clearance_m"]))
        for xy in g:
            if boxes.clear([xy[0], xy[1], p2["listener_height_m"]], float(p2["box_clearance_m"])):
                cand.append(xy)
                cand_room.append(ri)
    cand = np.asarray(cand, dtype=np.float64).reshape(-1, 2)
    room_of = {tuple(np.round(c, 6)): r for c, r in zip(cand, cand_room)}
    if len(cand) == 0:                  # geometry only: no grid point clears the walls and boxes; the walk skips it (PLAN amendment 2026-11-29)
        info = {"scene": scene, "n_rooms": len(rooms), "n_boxes": len(boxes), "n_candidates": 0, "n_candidates_tested": 0,
                "n_positions_picked": 0, "error": "no candidate listener position"}
        return {"info": info, "rows": [], "geometry": []}

    # one screening context: a simulate is needed before rays are traced (RLR header), the rays then test every candidate
    lib = _lib(Path(args.rlr_root))
    ctx = rlr.RLRContext(lib, dict(rc["overrides"]), log=lambda *x: None)
    ctx.add_mesh_object(mesh.vertices, mesh.faces, None)
    z = float(p2["listener_height_m"])
    si = ctx.add_source([cand[0][0], cand[0][1], z])
    li = ctx.add_listener("binaural", [cand[0][0], cand[0][1] + 1.0, z], poses.listener_quat_wxyz(0.0, ctx.config_used))
    ctx.set_listener_hrtf(li, args.hrtf)
    ctx.simulate()

    def accept(xy):
        ri = room_of[tuple(np.round(xy, 6))]
        eye = np.array([xy[0], xy[1], z])
        h = ml.choose_heading(rng, azs, float(p2["min_axis_offset_deg"]))
        if h is None:
            return None
        srcs = []
        for a in azs:
            s = ml.source_position(eye, h, a, float(p2["distance_m"]), float(p2["source_height_m"]))
            if not bool(ml.point_in_polygon(s[None, :2], rooms[ri])[0]):
                return None
            if float(ml.distance_to_polygon_edges(s[None, :2], rooms[ri])[0]) < float(p2["wall_clearance_m"]):
                return None
            if not boxes.clear(s, float(p2["box_clearance_m"])):
                return None
            if ctx.segment_blocked(eye, s, float(dc["los_end_margin_m"])):
                return None
            srcs.append(s)
        return {"heading_deg": h, "room_index": ri, "sources": srcs}

    picked, n_tested = ml.select_positions(cand, rng, int(p2["positions_per_scene"]), float(p2["min_position_separation_m"]),
                                           accept, int(p2["max_candidate_tests_per_scene"]))
    ctx.close()
    info = {"scene": scene, "n_rooms": len(rooms), "n_boxes": len(boxes), "n_candidates": int(len(cand)),
            "n_candidates_tested": n_tested, "n_positions_picked": len(picked), "mesh_faces": int(len(mesh.faces))}
    if len(picked) < int(p2["positions_per_scene"]):
        info["error"] = f"only {len(picked)} of {p2['positions_per_scene']} positions found"
        return {"info": info, "rows": [], "geometry": []}

    rows, geom = [], []
    n_samples = int(round(float(p2["clip_duration_s"]) * sr))
    for pi, (xy, res) in enumerate(picked):
        eye = np.array([xy[0], xy[1], z])
        h = res["heading_deg"]
        fwd = np.array([math.cos(math.radians(h)), math.sin(math.radians(h)), 0.0])
        for a, s in zip(azs, res["sources"]):
            cid = clip_id(scene, pi, a)
            t0 = time.perf_counter()
            ctx = rlr.RLRContext(lib, dict(rc["overrides"]), log=lambda *x: None)
            ctx.add_mesh_object(mesh.vertices, mesh.faces, None)
            sidx = ctx.add_source(s)
            lidx = ctx.add_listener("binaural", eye, poses.listener_quat_from_forward(fwd, ctx.config_used))
            ctx.set_listener_hrtf(lidx, args.hrtf)
            sim_s = ctx.simulate()
            ir = ctx.get_ir(lidx, sidx)
            los = not ctx.segment_blocked(eye, s, float(dc["los_end_margin_m"]))
            ctx.close()
            if not np.isfinite(ir).all() or float(np.abs(ir).max()) <= 0.0:
                raise RuntimeError(f"{cid}: all-zero or non-finite impulse response")
            d = s2.source_direction(eye, fwd, s)
            if ml.true_side(a) != ("left" if d["true_side"] == s2.LEFT else "right"):
                raise RuntimeError(f"{cid}: azimuth {a} and the geometric side disagree")
            e = s2.estimate_itd(ir, sr, dc["onset_rel"], dc["window_pre_ms"], dc["window_post_ms"], dc["max_lag_ms"])
            offset = int(np.random.default_rng([int(cfg["seed"]), 1000 + scene_index, len(rows)]).integers(len(source)))
            two = s2.step_block(source, ir, offset, n_samples)
            mono = s2.downmix(two)
            (out / "clips").mkdir(parents=True, exist_ok=True)
            wavfile.write(str(out / "clips" / f"{cid}_two_ear.wav"), sr, two.T.astype(np.float32))
            wavfile.write(str(out / "clips" / f"{cid}_one_channel.wav"), sr, mono.astype(np.float32))
            rows.append({"clip_id": cid, "scene": scene, "position_index": pi, "azimuth_deg": a,
                         "true_side": ml.true_side(a), "distance_m": float(p2["distance_m"]),
                         "duration_s": n_samples / sr, "los": bool(los), "itd_ms": e["itd_ms"], "ild_db": e["ild_db"],
                         "cue_side": {s2.LEFT: "left", s2.RIGHT: "right", s2.NONE: "none"}[e["cue_side"]],
                         "itd_sign_matches": e["cue_side"] == d["true_side"], "ir_samples": int(ir.shape[1]),
                         "simulate_s": sim_s, "rms_dbfs_two_ear": s2.rms_dbfs(two),
                         "peak_abs_two_ear": float(np.abs(two).max()), "start_offset_samples": offset})
            geom.append({"clip_id": cid, "eye": eye.tolist(), "source": np.asarray(s).tolist(), "heading_deg": h,
                         "room_index": res["room_index"], "lateral_deg": d["lateral_deg"], "azimuth_deg_measured": d["azimuth_deg"],
                         "elevation_deg": d["elevation_deg"], "render_wall_s": time.perf_counter() - t0})
    info["wall_s"] = time.perf_counter() - t_scene
    return {"info": info, "rows": rows, "geometry": geom}


def main(argv=None) -> int:
    import yaml

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=EXP / "config.yaml")
    ap.add_argument("--scenes-root", type=Path, required=True)
    ap.add_argument("--rlr-root", type=Path, required=True)
    ap.add_argument("--hrtf", type=Path, required=True)
    ap.add_argument("--sound", type=Path, required=True, help="the telephone.wav of Step 2")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--preflight-only", action="store_true")
    a = ap.parse_args(argv)

    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    pend = ml.gate_problems(cfg)
    if pend:
        print(f"REFUSED: config values not confirmed: {pend}", file=sys.stderr)
        return 2
    if a.out.exists():
        ap.error(f"--out {a.out} exists; results are never overwritten")
    order_file = (a.config.parent / cfg["step2"]["order_file"]).resolve()
    order_txt = order_file.read_text(encoding="utf-8")
    if s2.sha256_text(order_txt) != cfg["step2"]["order_sha256"]:
        print("REFUSED: Step 2 episode order sha256 differs from the config", file=sys.stderr)
        return 2
    lib_path = a.rlr_root / "RLRAudioPropagationPkg/libs/linux/x64/libRLRAudioPropagation.so"
    hashes = {"library": s2.sha256_file(lib_path), "hrtf": s2.sha256_file(a.hrtf), "sound_wav": s2.sha256_file(a.sound)}
    want = {"library": cfg["pins"]["rlr_library_sha256"], "hrtf": cfg["rlr"]["hrtf"]["sha256"], "sound_wav": cfg["sound"]["wav_sha256"]}
    bad = {k: (hashes[k], want[k]) for k in hashes if hashes[k] != want[k]}
    if bad:
        print(f"REFUSED: sha256 mismatch {bad}", file=sys.stderr)
        return 2
    import rlr_binding as rlr
    if rlr.struct_sizes() != rlr.EXPECTED_SIZES:
        print(f"REFUSED: ctypes struct sizes {rlr.struct_sizes()}", file=sys.stderr)
        return 2
    a.out.mkdir(parents=True)
    sr = int(cfg["rlr"]["sample_rate_hz"])
    source, src_info = ra.load_source(a.sound, sr, float(cfg["sound"]["loudness"]["target_dbfs"]))

    t_pf = time.perf_counter()
    pf = ra.preflight(cfg, a.rlr_root, a.hrtf)
    pf["wall_s"] = time.perf_counter() - t_pf
    (a.out / "preflight.json").write_text(json.dumps(pf, indent=2, default=float), encoding="utf-8")
    for c in pf["cases"]:
        itd = "none" if c["itd_ms"] is None else f"{c['itd_ms']:+.3f} ms"
        print(f"[preflight] heading {c['heading_deg']:>3} source {c['source']:5s}: itd {itd}, {'PASS' if c['pass'] else 'FAIL'}", flush=True)
    if not pf["pass"]:
        print("[preflight] FAIL: the side sign is wrong in free field; no clip rendered. Stop and tell the lead.", file=sys.stderr)
        return 3
    if a.preflight_only:
        print("[preflight] PASS (preflight only)")
        return 0

    ids = [x for x in order_txt.split() if x]
    tried = ml.first_distinct_scenes(ids, int(cfg["part2"]["scene_walk_max"]))
    rows, infos = [], []
    (a.out / "local").mkdir()
    t_all = time.perf_counter()

    def try_scene(scene, i):
        res = render_scene(scene, i, cfg, a, source, a.out)
        infos.append(res["info"])
        rows.extend(res["rows"])
        with open(a.out / "local" / "clips_geometry.jsonl", "a", encoding="utf-8") as fh:
            for g in res["geometry"]:
                fh.write(json.dumps(g, default=float) + "\n")
        print(f"[scene] {scene} (order index {i}): {res['info']}", flush=True)
        return ("error" not in res["info"], res["info"], res["info"].get("error"))

    walk = ml.walk_scenes(tried, int(cfg["part2"]["scenes_n"]), try_scene)
    scenes, failed = walk["kept"], [s["scene"] for s in walk["skipped"]]
    for s in walk["skipped"]:
        print(f"[skip] {s['scene']} (order index {s['order_index']}): {s['reason']}", flush=True)
    # floor-plan and box-derived counts (rooms, boxes, candidates, mesh faces) stay local (hear-lab/data/README.md)
    (a.out / "local" / "scene_info.json").write_text(json.dumps(infos, indent=2, default=float), encoding="utf-8")
    with open(a.out / "clips.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CLIPS_CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    import scipy
    (a.out / "render_config.json").write_text(json.dumps({
        "argv": sys.argv, "config": cfg, "config_sha256": s2.sha256_file(a.config), "scenes": scenes,
        "scenes_tried_in_order": [i["scene"] for i in infos], "skipped_scenes": walk["skipped"],
        "scene_info": committed_scene_info(infos),
        "failed_scenes": failed, "n_clips": len(rows), "hashes": hashes, "source": src_info,
        "python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__, "platform": platform.platform(),
        "repo_commit": os.environ.get("REPO_COMMIT", "not set"), "wall_s": time.perf_counter() - t_all,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=2, default=float), encoding="utf-8")
    n_ok = sum(1 for r in rows if r["itd_sign_matches"])
    print(f"[done] {len(rows)} clips; interaural cue sign matches the true side on {n_ok} (not barred)", flush=True)
    print(f"[walk] kept {scenes}; skipped {failed}", flush=True)
    if not walk["complete"]:
        print(f"[stop] only {len(scenes)} of {cfg['part2']['scenes_n']} scenes gave their positions within the first "
              f"{len(tried)} of the frozen order. Tell the lead; nothing is substituted.", file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
