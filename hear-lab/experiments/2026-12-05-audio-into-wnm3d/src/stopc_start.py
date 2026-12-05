#!/usr/bin/env python3
"""Stop C, addition asked by the planning lead (2026-12-05, after stop B's amendment, PR #162): for the 510
training-pool episodes and the 300 development episodes of stop B, two counts per set: the source point (the
target box's centre, Step 2's source) inside another object's box ("enclosed"), and acoustic line of sight from the
listener at the start pose to the source (Step 2's ray test). Counts only, no bar; S3-9 stays undecided.

Reused, not rewritten:
- the world-to-splat (GS) frame map of GN-Bench itself: load_occupancy_metadata, derive_affine_transform and
  transform_from_world_to_GS, taken from the pinned GN_Bench_simulator.py source with ast by route A's
  frame_check_local.load_sim_functions (the module imports torch and gsplat; these four functions need numpy only);
  the raster points as frame_check_local builds them from the parquet's path_raster_* columns;
- the start pose as route A check 3 (start_world_x/y, start_facing_heading_degrees, ears at 1.3 m, forward = the
  heading's unit vector in world, mapped to GS by mapping pos and pos + forward);
- the source, the mesh (target box left out), the enclosed test and the line-of-sight ray as Step 2's
  render_audio.render_episode does them (c3lib.box_corners, geometry.build_scene_mesh, geometry.boxes_containing,
  RLR context with Step 2's overrides, one simulate, rlr_binding.segment_blocked with Step 2's end margin). With
  S3-9's mesh rule the line of sight is tested again for enclosed episodes, the containing boxes left out too.
Checked on the machine against stop C's own pose export (frame 0 of the same episodes) and its indirect_on render
(step 0 line of sight) where the episodes overlap.

Subcommands:
  lists    (Mac)      the two episode lists from route A check 3's tables, Step 2's order and stop B's
                      dev_set_ids.txt; refuses unless stop B's counts are reproduced (config start_check.expected)
  compute  (machine)  per-episode records (local only) and counts (committed)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
EXPERIMENTS = EXP.parent
S2_SRC = EXPERIMENTS / "2026-11-26-step2-audio-check" / "src"
C3_SRC = EXPERIMENTS / "2026-11-20-route-a-checks" / "src" / "check3"
SHARED = EXPERIMENTS.parent / "src"
for _p in (str(HERE), str(S2_SRC), str(SHARED), str(C3_SRC)):
    if _p not in sys.path:
        sys.path.append(_p)

import stopc_paths as sp  # noqa: E402

HEIGHT_M = 1.3


def episode_id(scene: str, tid) -> str:
    return f"{scene}_{tid}"


def eligible(row: dict, mirrored: set, max_goal_box_m: float) -> bool:
    """S3-10 (i) and (ii) as stop B's stopb_lib.eligible: status ok, scene not possibly mirrored, goal point within
    max_goal_box_m of the target's box (inclusive)."""
    return row["status"] == "ok" and row["scene"] not in mirrored and float(row["goal_to_box_horiz_m"]) <= max_goal_box_m


def build_lists(order, train_rows, test_rows, mirrored, dev_ids, max_goal_box_m) -> list:
    """Pool: Step 2's order filtered by S3-10; dev: stop B's list as given (each id checked eligible and not visible)."""
    tr = {episode_id(r["scene"], r["trajectory_id"]): r for r in train_rows}
    te = {episode_id(r["scene"], r["trajectory_id"]): r for r in test_rows}
    out = []
    for eid in order:
        r = tr[eid]
        if eligible(r, mirrored, max_goal_box_m):
            out.append({"set": "pool", "split": "InteriorGS_train_seen", "episode_id": eid, "scene": r["scene"],
                        "trajectory_id": r["trajectory_id"], "target_ins_id": str(r["label_ins_id"]),
                        "visible_start": r["visible_primary"] == "1"})
    for eid in dev_ids:
        r = te[eid]
        if not eligible(r, mirrored, max_goal_box_m) or r["visible_primary"] != "0":
            raise SystemExit(f"STOP: development id {eid} is not eligible by S3-10 and S3-12")
        out.append({"set": "dev", "split": "InteriorGS_test_unseen", "episode_id": eid, "scene": r["scene"],
                    "trajectory_id": r["trajectory_id"], "target_ins_id": str(r["label_ins_id"]),
                    "visible_start": False})
    return out


def matches_expected(counts: dict, expected: dict) -> bool:
    """Every value written in config start_check.expected (stop B's counts) equals ours; other keys are reported only."""
    return all(counts.get(s, {}).get(k) == v for s, d in expected.items() for k, v in d.items())


def list_counts(items) -> dict:
    out = {}
    for s in ("pool", "dev"):
        sub = [x for x in items if x["set"] == s]
        out[s] = {"n": len(sub), "n_visible_start": sum(x["visible_start"] for x in sub),
                  "n_scenes": len({x["scene"] for x in sub})}
    return out


def start_counts(records) -> dict:
    """Counts per set, and split by the visible-start flag; nothing per episode."""
    out = {}
    for s in ("pool", "dev"):
        sub = [r for r in records if r["set"] == s]
        d = {"n": len(sub), "n_enclosed": sum(r["enclosed"] for r in sub),
             "n_los_start": sum(r["los_start"] for r in sub),
             "n_los_start_mesh_rule": sum(r["los_start_mesh_rule"] for r in sub), "crosstab": {}}
        for enc in (True, False):
            for los in (True, False):
                for vis in (True, False):
                    k = (f"{'enclosed' if enc else 'not_enclosed'}|{'los' if los else 'no_los'}_at_start|"
                         f"{'visible' if vis else 'not_visible'}_start")
                    d["crosstab"][k] = sum(r["enclosed"] == enc and r["los_start"] == los and r["visible_start"] == vis
                                           for r in sub)
        out[s] = d
    return out


def compare_with_export(records, poses_dir: Path, render_dir: Path | None) -> dict:
    """Where an episode is also in stop C's pose export: its frame-0 eye against our start eye (metres), the forward
    directions (degrees), and Step 2's step-0 line of sight of the indirect_on render against ours."""
    n, max_eye, max_ang, los_same, los_diff = 0, 0.0, 0.0, 0, 0
    for r in records:
        p = Path(poses_dir) / "poses" / f"{r['episode_id']}.json"
        if not p.exists():
            continue
        f0 = json.loads(p.read_text(encoding="utf-8"))["frames"][0]
        e = [float(x) for x in f0["gs_eye"]]
        n += 1
        max_eye = max(max_eye, math.dist(e, r["eye_gs"]))
        a, b = f0["gs_forward"], r["forward_gs"]
        ang = math.degrees(abs(math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1])))
        max_ang = max(max_ang, ang)
        if render_dir is not None:
            st = Path(render_dir) / "episodes" / r["episode_id"] / "steps.jsonl"
            if st.exists():
                s0 = json.loads(st.read_text(encoding="utf-8").splitlines()[0])
                if bool(s0["los"]) == bool(r["los_start"]):
                    los_same += 1
                else:
                    los_diff += 1
    return {"n_compared": n, "max_eye_diff_m": max_eye, "max_forward_diff_deg": max_ang,
            "n_los_same_as_render_step0": los_same, "n_los_differs_from_render_step0": los_diff}


# ----------------------------------------------------------------------------- machine side
_SIM = {}


def _sim_functions(src: str) -> dict:
    if src not in _SIM:
        import frame_check_local as fcl
        _SIM[src] = fcl.load_sim_functions(Path(src))
    return _SIM[src]


def _los(job, scene_dir, mat, exclude, eye, fwd, src) -> bool:
    import geometry
    import numpy as np
    import poses
    import rlr_binding as rlr
    import render_audio as ra
    mesh = geometry.build_scene_mesh(scene_dir, mat, lambda q: np.asarray(q, dtype=np.float64), exclude_ins_ids=exclude)
    ctx = rlr.RLRContext(ra._lib(Path(job["rlr_root"])), dict(job["overrides"]), log=lambda *x: None)
    try:
        ctx.add_mesh_object(mesh.vertices, mesh.faces, None)
        si = ctx.add_source(src)
        li = ctx.add_listener("binaural", eye, poses.listener_quat_from_forward(fwd, ctx.config_used))
        ctx.set_listener_hrtf(li, job["hrtf"])
        ctx.simulate()                     # the header asks for a simulate before ray queries (rlr_binding.segment_blocked)
        _ = si
        return not ctx.segment_blocked(eye, src, float(job["los_end_margin_m"]))
    finally:
        ctx.close()


def start_job(job: dict) -> dict:
    import c3lib
    import geometry
    import numpy as np
    f = _sim_functions(job["sim_src"])
    scene_dir = Path(job["scenes_root"]) / job["scene"]
    meta = f["load_occupancy_metadata"](scene_dir)
    pts = [np.array([x, y], dtype=np.float32) for x, y in zip(job["raster_world_x"], job["raster_world_y"])]
    pix = [(int(x), int(y)) for x, y in zip(job["raster_pixel_x"], job["raster_pixel_y"])]
    aff = f["derive_affine_transform"](pts, pix, meta)
    h = math.radians(float(job["start_heading_deg"]))
    pos = np.array([job["start_world_x"], job["start_world_y"], HEIGHT_M], dtype=np.float32)
    fw = np.array([math.cos(h), math.sin(h), 0.0], dtype=np.float32)
    eye = np.asarray(f["transform_from_world_to_GS"](pos, aff, meta), dtype=np.float64)
    fwd = np.asarray(f["transform_from_world_to_GS"](pos + fw, aff, meta), dtype=np.float64) - eye
    if abs(eye[2] - HEIGHT_M) > 1e-4:
        raise RuntimeError(f"{job['episode_id']}: ear height {eye[2]}")
    _structure, labels = geometry.load_scene_files(scene_dir)
    entries = [e for e in labels if str(e.get("ins_id")) == job["target_ins_id"]]
    corners = c3lib.box_corners(entries[0]) if entries else None
    if corners is None:
        raise RuntimeError(f"{job['episode_id']}: target box not found")
    src = corners.mean(axis=0)
    inside = [str(x) for x in geometry.boxes_containing(src, labels, [job["target_ins_id"]])]
    mat = Path(job["rlr_root"]) / "RLRAudioPropagationPkg/data/mp3d_material_config.json"
    los = _los(job, scene_dir, mat, [job["target_ins_id"]], eye, fwd, src)
    los_mr = los if not inside else _los(job, scene_dir, mat, [job["target_ins_id"]] + inside, eye, fwd, src)
    return {"set": job["set"], "episode_id": job["episode_id"], "visible_start": job["visible_start"],
            "eye_gs": eye.tolist(), "forward_gs": fwd.tolist(), "enclosed": bool(inside),
            "n_containing_boxes": len(inside), "los_start": bool(los), "los_start_mesh_rule": bool(los_mr)}


def cmd_lists(a, cfg) -> int:
    import step2lib as s2
    sc = cfg["start_check"]
    c3 = Path(a.check3_dir)
    files = {"train_csv": c3 / "check3_InteriorGS_train_seen.csv", "test_csv": c3 / "check3_InteriorGS_test_unseen.csv",
             "scenes_jsonl": c3 / "scenes.jsonl", "dev_ids": Path(a.dev_ids)}
    bad = {k: s2.sha256_file(p) for k, p in files.items() if s2.sha256_file(p) != sc["inputs_sha256"][k]}
    if bad:
        raise SystemExit(f"REFUSED: input sha256 differs from config start_check.inputs_sha256: {bad}")
    _s2cfg, order = sp.load_step2(cfg)
    rd = lambda p: list(csv.DictReader(open(p, newline="", encoding="utf-8")))  # noqa: E731
    mirrored = s2.mirrored_scenes(files["scenes_jsonl"].read_text(encoding="utf-8").splitlines())
    dev = [x for x in files["dev_ids"].read_text(encoding="utf-8").split() if x]
    items = build_lists(order, rd(files["train_csv"]), rd(files["test_csv"]), mirrored, dev, float(sc["max_goal_box_m"]))
    counts = list_counts(items)
    if not matches_expected(counts, sc["expected"]):
        raise SystemExit(f"STOP: lists differ from stop B's counts: {counts} against {sc['expected']}")
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists; not overwritten")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(x) + "\n" for x in items), encoding="utf-8")
    if a.scenes_out:
        for split in ("InteriorGS_train_seen", "InteriorGS_test_unseen"):
            sc_list = sorted({x["scene"] for x in items if x["split"] == split})
            Path(f"{a.scenes_out}-{split}.txt").write_text("".join(f"{s}\n" for s in sc_list), encoding="utf-8")
    print(f"[lists] {counts} -> {out}")
    return 0


def cmd_compute(a, cfg) -> int:
    import pyarrow.parquet as pq
    import step2lib as s2
    import yaml
    bad_thr = {k: os.environ.get(k) for k in sp.THREAD_VARS if os.environ.get(k) != "1"}
    if bad_thr:
        print(f"REFUSED: thread caps must be 1: {bad_thr}", file=sys.stderr)
        return 2
    s2cfg, _order = sp.load_step2(cfg)
    items = [json.loads(l) for l in Path(a.lists).read_text(encoding="utf-8").splitlines() if l.strip()]
    if not matches_expected(list_counts(items), cfg["start_check"]["expected"]):
        raise SystemExit("REFUSED: the list file does not hold stop B's counts")
    hashes = {"hrtf": s2.sha256_file(a.hrtf),
              "library": s2.sha256_file(a.rlr_root / "RLRAudioPropagationPkg/libs/linux/x64/libRLRAudioPropagation.so")}
    if hashes != {"hrtf": s2cfg["rlr"]["hrtf"]["sha256"], "library": s2cfg["pins"]["rlr_library_sha256"]}:
        print(f"REFUSED: sha256 mismatch {hashes}", file=sys.stderr)
        return 2
    cols = ["scene", "trajectory_id", "label_ins_id", "start_world_x", "start_world_y", "start_facing_heading_degrees",
            "path_raster_world_x", "path_raster_world_y", "path_raster_pixel_x", "path_raster_pixel_y"]
    rows = {}
    for split, p in (("InteriorGS_train_seen", a.train_parquet), ("InteriorGS_test_unseen", a.test_parquet)):
        df = pq.read_table(str(p), columns=cols).to_pandas()
        for r in df.itertuples(index=False):
            rows[(split, episode_id(r.scene, r.trajectory_id))] = r
    jobs = []
    for it in items:
        r = rows.get((it["split"], it["episode_id"]))
        if r is None:
            raise SystemExit(f"STOP: {it['episode_id']} not in the {it['split']} parquet")
        if str(r.label_ins_id) != it["target_ins_id"]:
            raise SystemExit(f"STOP: {it['episode_id']}: target id differs between check 3 and the parquet")
        jobs.append({**it, "start_world_x": float(r.start_world_x), "start_world_y": float(r.start_world_y),
                     "start_heading_deg": float(r.start_facing_heading_degrees),
                     "raster_world_x": [float(x) for x in r.path_raster_world_x],
                     "raster_world_y": [float(x) for x in r.path_raster_world_y],
                     "raster_pixel_x": [int(x) for x in r.path_raster_pixel_x],
                     "raster_pixel_y": [int(x) for x in r.path_raster_pixel_y],
                     "sim_src": str(a.sim_src), "scenes_root": str(a.scenes_root), "rlr_root": str(a.rlr_root),
                     "hrtf": str(a.hrtf), "overrides": dict(s2cfg["rlr"]["overrides"]),
                     "los_end_margin_m": float(s2cfg["direction_check"]["los_end_margin_m"])})
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"--out {out} exists; not overwritten")
    out.mkdir(parents=True)
    t0 = time.perf_counter()
    recs, failed = [], {}
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=get_context("spawn")) as ex:
        futs = {ex.submit(start_job, j): j["episode_id"] for j in jobs}
        for f in as_completed(futs):
            try:
                recs.append(f.result())
            except Exception as exc:  # noqa: BLE001 - listed, never hidden
                failed[futs[f]] = repr(exc)
    wall = time.perf_counter() - t0
    recs.sort(key=lambda r: (r["set"], r["episode_id"]))
    (out / "start_records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    summary = {"counts": start_counts(recs), "n_failed": len(failed), "failed": failed, "wall_s": wall,
               "workers": a.workers, "repo_commit": os.environ.get("REPO_COMMIT", "not set"),
               "config_sha256": __import__("hashlib").sha256(Path(a.config or sp.EXP / "config-stopc.yaml").read_bytes()).hexdigest(),
               "check_against_stop_c_export": compare_with_export(recs, a.poses_dir, a.render_dir) if a.poses_dir else None,
               "note": "counts only; enclosed = target box centre inside another labels.json box (Step 2's test); "
                       "los = Step 2's ray test at the start pose, target box left out; los_mesh_rule = the same with "
                       "S3-9's containing boxes left out too (S3-9 undecided)"}
    (out / "start_counts.json").write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"[start] {json.dumps(summary['counts'])}; failed {len(failed)}; {wall:.0f} s")
    print(f"[start] check against the export: {summary['check_against_stop_c_export']}")
    return 0 if not failed else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("lists")
    p.add_argument("--check3-dir", type=Path, required=True)
    p.add_argument("--dev-ids", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scenes-out", default=None, help="prefix: writes <prefix>-<split>.txt scene lists")
    p = sub.add_parser("compute")
    p.add_argument("--lists", type=Path, required=True)
    p.add_argument("--train-parquet", type=Path, required=True)
    p.add_argument("--test-parquet", type=Path, required=True)
    p.add_argument("--sim-src", type=Path, required=True, help="GN-Bench-Tools .../GN_Bench_simulator.py at the pin")
    p.add_argument("--scenes-root", type=Path, required=True)
    p.add_argument("--rlr-root", type=Path, required=True)
    p.add_argument("--hrtf", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--poses-dir", type=Path, default=None, help="stop C's export folder, for the frame check")
    p.add_argument("--render-dir", type=Path, default=None, help="stop C's paths/indirect_on, for the step-0 check")
    a = ap.parse_args(argv)
    cfg = sp.load_cfg(a.config)
    return {"lists": cmd_lists, "compute": cmd_compute}[a.cmd](a, cfg)


if __name__ == "__main__":
    sys.exit(main())
