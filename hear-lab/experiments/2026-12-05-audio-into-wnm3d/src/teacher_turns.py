#!/usr/bin/env python3
"""Teacher-turn and pair check (PLAN amendment 2026-12-20): does the A* teacher turn toward the sound, does the model's
first turn follow it, and do pose-matched pairs with the source on opposite sides exist in train-fs1's training data.

The teacher's labels are WNM-3D's own (TeleHuman/WNM-3D at 7fe2d5f93a8dc4e2a5a2ec6fe174746928ecdcbb), re-implemented:
  resample_path, path_headings, build_camera_extrinsics: scripts/data/convert_interiorgs_to_lerobot.py lines 276-337
  compute_navigation_actions, local_nav_points, smooth_valid_nav_points, smooth_nav_xy, points_to_frame_xyt:
  gammanav/vln/data/dataset/lerobot_sharded.py lines 577-703 (nav_smooth_window 7, nav_smooth_passes 2), with
  nav_action_scale left at 1 (the saved ref_actions are unscaled; the sign of a turn does not depend on it).

  python teacher_turns.py --results RESULTS_DIR --out OUT_JSON [--gn-matrix DIR]
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

import evalfs1_read as ER

MIN_LAT = 20.0
BLOCK = 8
HORIZON = 32
STRIDE = 3
SECONDARY_TURN = 15.0
B_SECONDARY_TURN = 5.0
TOO_FEW_N = 100
TOO_FEW_SCENES = 30
PAIR_MAIN = (0.3, 15.0)
PAIR_LOOSE = (0.5, 30.0)
PAIR_TURN = 10.0
FEW_SAMPLES = 100
FEW_SCENES = 10
VALIDATE_MIN_NET = 5.0
VALIDATE_SHARE = 0.99
SIGN_MIN_DIST = 1.0
CONDS = ER.CONDS
K7 = np.array([1, 3, 6, 7, 6, 3, 1], dtype=np.float32)
CAM_TO_NAV = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)


def resample_path(path_xy, count: int) -> np.ndarray:
    points = np.asarray(path_xy, dtype=np.float64).reshape(-1, 2)
    if len(points) > 1:
        keep = np.concatenate([[True], np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-9])
        points = points[keep]
    if len(points) == 1:
        return np.repeat(points, count, axis=0)
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    targets = np.linspace(0.0, float(cum[-1]), count)
    return np.column_stack([np.interp(targets, cum, points[:, 0]), np.interp(targets, cum, points[:, 1])])


def path_headings(path_xy, start_heading_degrees: float) -> np.ndarray:
    count = len(path_xy)
    headings = np.full(count, math.radians(start_heading_degrees), dtype=np.float64)
    if count <= 1:
        return headings
    deltas = np.diff(path_xy, axis=0)
    last = headings[0]
    for i, d in enumerate(deltas, start=1):
        if float(np.linalg.norm(d)) > 1e-9:
            last = math.atan2(float(d[1]), float(d[0]))
        headings[i] = last
    headings[0] = math.radians(start_heading_degrees)
    return np.unwrap(headings)


def build_extrinsics(path_xy, start_heading_degrees: float, camera_height: float = 1.0) -> np.ndarray:
    hs = path_headings(path_xy, start_heading_degrees)
    ext = np.repeat(np.eye(4, dtype=np.float32)[None], len(path_xy), axis=0)
    for i, ((x, y), h) in enumerate(zip(path_xy, hs)):
        f = np.array([math.cos(float(h)), math.sin(float(h)), 0.0], dtype=np.float32)
        lat = np.array([-f[1], f[0], 0.0], dtype=np.float32)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        ext[i, :3, :3] = np.column_stack([lat, up, f])
        ext[i, :3, 3] = [float(x), float(y), camera_height]
    return ext


def smooth_nav_xy(points, window: int = 7, passes: int = 2) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    n = points.shape[0]
    if n <= 2 or window <= 1 or passes <= 0:
        return points
    kernel = K7 / K7.sum()

    def once(p):
        d = p[1:, :2] - p[:-1, :2]
        pl = window // 2
        pr = window - 1 - pl
        dx = np.convolve(np.pad(d[:, 0], (pl, pr), mode="edge"), kernel, mode="valid")
        dy = np.convolve(np.pad(d[:, 1], (pl, pr), mode="edge"), kernel, mode="valid")
        o = p.copy()
        o[0, :2] = p[0, :2]
        for i in range(1, n):
            o[i, 0] = o[i - 1, 0] + dx[i - 1]
            o[i, 1] = o[i - 1, 1] + dy[i - 1]
        o[:, 2] = p[:, 2]
        return o

    out = points.copy()
    for _ in range(passes):
        out = once(out)
    return out


def points_to_frame_xyt(lp) -> np.ndarray:
    xyt = np.zeros((lp.shape[0], 3), dtype=np.float32)
    xyt[:, :2] = lp[:, :2]
    if lp.shape[0] < 2:
        return xyt
    deltas = lp[1:, :2] - lp[:-1, :2]
    init = deltas[0].astype(np.float32)
    if np.linalg.norm(init) < 1e-6:
        init = np.array([1.0, 0.0], dtype=np.float32)
    theta = np.zeros(lp.shape[0], dtype=np.float32)
    last = 0.0
    for i, d in enumerate(deltas):
        if np.linalg.norm(d) < 1e-6:
            theta[i] = last
            continue
        cross = float(init[0] * d[1] - init[1] * d[0])
        last = float(np.arctan2(cross, float(np.dot(init, d))))
        theta[i] = last
    theta[-1] = last
    xyt[:, 2] = theta
    return xyt


def nav_actions(ext, t: int, horizon: int = HORIZON) -> np.ndarray:
    length = len(ext)
    idx = np.arange(t, t + horizon)
    raw = np.concatenate([idx, [idx[-1] + 1]])
    valid = int(((raw >= 0) & (raw < length)).sum())
    pi = np.clip(raw, 0, max(length - 1, 0)).astype(np.int64)
    base = ext[int(pi[0])]
    r0 = base[:3, :3].astype(np.float32)
    t0 = base[:3, 3].astype(np.float32)
    tw = ext[pi, :3, 3].astype(np.float32)
    lp = (CAM_TO_NAV @ (r0.T @ (tw - t0).T)).T.astype(np.float32)
    if valid <= 0 or valid >= lp.shape[0]:
        lp = smooth_nav_xy(lp)
    else:
        o = lp.copy()
        s = smooth_nav_xy(o[:valid])
        o[:valid] = s
        o[valid:] = s[-1]
        lp = o
    xyt = points_to_frame_xyt(lp)
    a = xyt[1:] - xyt[:-1]
    a[:, 2] = (a[:, 2] + np.pi) % (2 * np.pi) - np.pi
    return a


def block_turn(ext, t: int) -> dict:
    a = nav_actions(ext, t)[:BLOCK].astype(np.float64)
    disp = a[:, :2].sum(axis=0)
    return {"turn_deg": math.degrees(float(a[:, 2].sum())),
            "move_bearing_deg": math.degrees(math.atan2(float(disp[1]), float(disp[0])))}


def toward(value: float, lateral: float) -> int:
    return 1 if (value != 0 and math.copysign(1, value) == math.copysign(1, lateral)) else 0


def sgn(x: float) -> int:
    return 0 if x == 0 else (1 if x > 0 else -1)


def collector_ext(pose: dict) -> np.ndarray:
    fr = pose["frames"]
    pos = np.array([f["world_position"][:2] for f in fr], dtype=np.float64)
    return build_extrinsics(pos[np.arange(0, len(pos), STRIDE)], float(fr[0]["world_yaw_deg"]))


def n_samples(n_frames: int) -> int:
    return max(0, (n_frames - 1) // STRIDE - BLOCK + 1)


def share_block(vals, scenes) -> dict:
    if not vals:
        return {"n": 0, "n_scenes": 0, "toward": 0, "share": None, "interval": None}
    b = ER.scene_boot(vals, scenes)
    return {"n": len(vals), "n_scenes": b["n_scenes"], "toward": int(sum(vals)), "share": b["mean"],
            "interval": {"lo": b["lo"], "hi": b["hi"]}}


def share_sentence(blk) -> str | None:
    if not blk or blk.get("interval") is None:
        return None
    lo, hi = blk["interval"]["lo"], blk["interval"]["hi"]
    if lo > 0.5:
        return "the teacher turns toward the sound's side more often than not"
    if hi < 0.5:
        return "the teacher turns away more often than toward"
    return "the teacher's turn is not tied to the sound's side"


def too_few(blk) -> bool:
    return blk["n"] < TOO_FEW_N or blk["n_scenes"] < TOO_FEW_SCENES


def sign_check(per_ep) -> dict:
    xs, ys = [], []
    for steps, yaw in per_ep:
        for i in range(min(len(steps), len(yaw)) - 1):
            if steps[i]["distance_m"] < SIGN_MIN_DIST or steps[i + 1]["distance_m"] < SIGN_MIN_DIST:
                continue
            xs.append(ER.wrap180(yaw[i + 1] - yaw[i]))
            ys.append(ER.wrap180(steps[i + 1]["lateral_deg"] - steps[i]["lateral_deg"]))
    x = np.asarray(xs)
    y = np.asarray(ys)
    slope = float((x @ y) / (x @ x)) if len(x) and float(x @ x) > 0 else float("nan")
    return {"n_steps": int(len(x)), "slope": slope, "toward_is_same_sign": bool(slope < 0)}


def load_training(results: Path, ids):
    eps = {}
    for e in ids:
        pose = json.loads((results / "stopd-v1" / "export" / "poses" / f"{e}.json").read_text(encoding="utf-8"))
        steps = ER.jsonl(results / "stopd-v1" / "paths" / "main" / "episodes" / e / "steps.jsonl")
        steps = sorted(steps, key=lambda r: int(r["step"]))
        if [int(r["step"]) for r in steps] != list(range(len(steps))):
            raise SystemExit(f"{e}: stop D steps not contiguous")
        if len(steps) != len(pose["frames"]):
            raise SystemExit(f"{e}: {len(steps)} steps against {len(pose['frames'])} pose frames")
        eps[e] = {"pose": pose, "steps": steps, "ext": collector_ext(pose)}
    return eps


def training_samples(eps) -> list:
    out = []
    for e, d in eps.items():
        fr = d["pose"]["frames"]
        for t in range(n_samples(len(fr))):
            s = d["steps"][STRIDE * t]
            bt = block_turn(d["ext"], t)
            f = fr[STRIDE * t]
            out.append({"episode": e, "scene": ER.scene_of(e), "t": t, "lateral": float(s["lateral_deg"]),
                        "los": bool(s["los"]), "turn": bt["turn_deg"], "bearing": bt["move_bearing_deg"],
                        "xy": (float(f["world_position"][0]), float(f["world_position"][1])),
                        "yaw": float(f["world_yaw_deg"])})
    return out


def validate_saved(results: Path, ext_of) -> dict:
    rows = ER.jsonl(results / "train-fs1" / "actions" / "actions.jsonl")
    uniq = {}
    for r in rows:
        uniq.setdefault((r["episode"], int(r["step"])), r)
    errs, agree, big, big_agree = [], 0, 0, 0
    for (e, t), r in uniq.items():
        ext = ext_of(e)
        a = nav_actions(ext, t)[:BLOCK].astype(np.float64)
        ref = np.asarray(r["ref_actions"], dtype=np.float64)
        errs.append(np.abs(a - ref).max(axis=0))
        mine, theirs = float(a[:, 2].sum()), float(ref[:, 2].sum())
        same = sgn(mine) == sgn(theirs)
        agree += same
        if abs(math.degrees(theirs)) >= VALIDATE_MIN_NET:
            big += 1
            big_agree += same
    e = np.asarray(errs)
    return {"n": len(uniq), "median_abs_err": {"dx": float(np.median(e[:, 0])), "dy": float(np.median(e[:, 1])),
                                              "dyaw_rad": float(np.median(e[:, 2]))},
            "sign_agree": agree, "sign_agree_share": agree / len(uniq),
            "n_at_least_5deg": big, "sign_agree_at_least_5deg": big_agree,
            "share_at_least_5deg": (big_agree / big) if big else None,
            "passes": bool(big and big_agree / big >= VALIDATE_SHARE)}


def count_pairs(samples, tol_m: float, tol_deg: float) -> dict:
    by_scene = defaultdict(list)
    for i, s in enumerate(samples):
        by_scene[s["scene"]].append(i)
    res = {k: {"pairs": 0, "samples": set(), "episodes": set(), "scenes": set()} for k in ("P1", "P2", "P3")}
    res["pose_matched"] = {"pairs": 0, "samples": set(), "episodes": set(), "scenes": set()}
    for sc, idx in by_scene.items():
        if len(idx) < 2:
            continue
        xy = np.array([samples[i]["xy"] for i in idx])
        yaw = np.array([samples[i]["yaw"] for i in idx])
        ep = np.array([samples[i]["episode"] for i in idx])
        d = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)
        dy = np.abs((yaw[:, None] - yaw[None, :] + 180.0) % 360.0 - 180.0)
        m = (d <= tol_m) & (dy <= tol_deg) & (ep[:, None] != ep[None, :])
        a_idx, b_idx = np.nonzero(np.triu(m, 1))
        for a, b in zip(a_idx, b_idx):
            ia, ib = idx[a], idx[b]
            sa, sb = samples[ia], samples[ib]
            levels = ["pose_matched"]
            p1 = (abs(sa["lateral"]) >= MIN_LAT and abs(sb["lateral"]) >= MIN_LAT
                  and sgn(sa["lateral"]) == -sgn(sb["lateral"]))
            p2 = p1 and abs(sa["turn"]) >= PAIR_TURN and abs(sb["turn"]) >= PAIR_TURN and sgn(sa["turn"]) == -sgn(sb["turn"])
            p3 = p2 and toward(sa["turn"], sa["lateral"]) == 1 and toward(sb["turn"], sb["lateral"]) == 1
            if p1:
                levels.append("P1")
            if p2:
                levels.append("P2")
            if p3:
                levels.append("P3")
            for k in levels:
                r = res[k]
                r["pairs"] += 1
                r["samples"].update((ia, ib))
                r["episodes"].update((sa["episode"], sb["episode"]))
                r["scenes"].add(sc)
    return {k: {"pairs": v["pairs"], "samples": len(v["samples"]), "episodes": len(v["episodes"]),
                "scenes": len(v["scenes"])} for k, v in res.items()}


def pair_sentence(p3) -> str:
    if p3["pairs"] == 0:
        return "no usable pairs exist"
    if p3["samples"] < FEW_SAMPLES or p3["scenes"] < FEW_SCENES:
        return "few usable pairs exist"
    return "usable pairs exist in number"


def model_first_blocks(run: Path):
    ids, D = ER.load(run)
    geo, first = {}, {c: {} for c in CONDS}
    for e in ids:
        r0 = D["intact"]["render0"][e]
        geo[e] = {"lateral": float(r0["lateral_deg"]), "los": bool(r0["los"]),
                  "azimuth": float(r0["azimuth_deg"]), "distance": float(r0["distance_m"])}
        for c in CONDS:
            fr = D[c]["frames"][e]
            last = max(fr)
            yaw = [math.degrees(math.atan2(fr[i]["forward"][1], fr[i]["forward"][0])) for i in range(last + 1)]
            end = min(D[c]["q1"].get(e, last), last)
            first[c][e] = ER.net_yaw(yaw, 0, end)
    return ids, geo, first


def gn_matrix_rows(path: Path) -> dict:
    import pyarrow.parquet as pq

    cols = ["scene", "trajectory_id", "path_raster_world_x", "path_raster_world_y", "start_facing_heading_degrees"]
    rows = {}
    for r in pq.read_table(path, columns=cols).to_pylist():
        k = f"{r['scene']}_{r['trajectory_id']}"
        if k in rows:
            rows[k] = None
        else:
            rows[k] = r
    return rows


def raster_length(row) -> float:
    p = np.column_stack([np.asarray(row["path_raster_world_x"], float), np.asarray(row["path_raster_world_y"], float)])
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0


def parquet_ext(row, spacing: float):
    p = np.column_stack([np.asarray(row["path_raster_world_x"], float), np.asarray(row["path_raster_world_y"], float)])
    n = int(round(raster_length(row) / spacing)) + 1
    full = resample_path(p, n)
    return build_extrinsics(full[np.arange(0, n, STRIDE)], float(row["start_facing_heading_degrees"])), n


def source_local(azimuth_deg: float, distance_m: float) -> np.ndarray:
    a = math.radians(azimuth_deg)
    return np.array([distance_m * math.cos(a), distance_m * math.sin(a)])


def lateral_along(ext, src_local) -> list:
    r0 = ext[0, :3, :3]
    f0 = r0[:, 2]
    h0 = math.atan2(float(f0[1]), float(f0[0]))
    c, s = math.cos(h0), math.sin(h0)
    src = ext[0, :2, 3] + np.array([c * src_local[0] - s * src_local[1], s * src_local[0] + c * src_local[1]])
    out = []
    for k in range(len(ext)):
        f = ext[k, :3, 2]
        h = math.atan2(float(f[1]), float(f[0]))
        v = src - ext[k, :2, 3]
        az = ER.wrap180(math.degrees(math.atan2(float(v[1]), float(v[0])) - h))
        out.append(math.degrees(math.asin(max(-1.0, min(1.0, math.sin(math.radians(az)))))))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gn-matrix", type=Path, default=None)
    a = ap.parse_args(argv)
    R = a.results
    train_ids = [x.strip() for x in open(R / "train-split-v2-h20" / "train_ids.txt", encoding="utf-8") if x.strip()]
    eps = load_training(R, train_ids)
    sc = sign_check([(d["steps"], [f["world_yaw_deg"] for f in d["pose"]["frames"]]) for d in eps.values()])
    flip = 1 if sc["toward_is_same_sign"] else -1
    ext_cache = {}

    def coll_ext(e):
        if e not in ext_cache:
            ext_cache[e] = eps[e]["ext"] if e in eps else collector_ext(json.loads(
                (R / "stopd-v1" / "export" / "poses" / f"{e}.json").read_text(encoding="utf-8")))
        return ext_cache[e]

    val = validate_saved(R, coll_ext)
    samples = training_samples(eps)
    for s in samples:
        s["turn"] *= flip

    first = [s for s in samples if s["t"] == 0 and abs(s["lateral"]) >= MIN_LAT]
    a2 = share_block([toward(s["turn"], s["lateral"]) for s in first], [s["scene"] for s in first])
    a2["sentence"] = share_sentence(a2)
    a2["first_move_bearing_toward"] = share_block([toward(s["bearing"], s["lateral"]) for s in first],
                                                  [s["scene"] for s in first])
    a2["n_ids"] = len(train_ids)
    vis = {r["episode_id"]: bool(r["visible_start"]) for r in ER.jsonl(R / "stopd-v1" / "paths" / "main" / "episode_records.jsonl")}
    a2["by_visible_start_reported_only"] = {
        name: share_block([toward(s["turn"], s["lateral"]) for s in first if vis.get(s["episode"]) is keep],
                          [s["scene"] for s in first if vis.get(s["episode"]) is keep])
        for name, keep in (("visible", True), ("not_visible", False))}

    a3 = {}
    for name, keep in (("los", True), ("no_los", False)):
        el = [s for s in samples if s["los"] == keep and abs(s["lateral"]) >= MIN_LAT]
        prim = share_block([toward(s["turn"], s["lateral"]) for s in el], [s["scene"] for s in el])
        prim["too_few"] = too_few(prim) if prim["n"] else True
        prim["sentence"] = None if prim["too_few"] else share_sentence(prim)
        big = [s for s in el if abs(s["turn"]) >= SECONDARY_TURN]
        sec = share_block([toward(s["turn"], s["lateral"]) for s in big], [s["scene"] for s in big])
        sec["too_few"] = too_few(sec) if sec["n"] else True
        sec["sentence"] = None if sec["too_few"] else share_sentence(sec)
        sec["share_turning_15"] = (len(big) / len(el)) if el else None
        a3[name] = {"primary": prim, "secondary": sec}
    a3["n_samples"] = len(samples)
    a3["n_eligible"] = sum(1 for s in samples if abs(s["lateral"]) >= MIN_LAT)

    pairs = {"main": count_pairs(samples, *PAIR_MAIN), "loose": count_pairs(samples, *PAIR_LOOSE)}
    pairs["tolerances"] = {"main": PAIR_MAIN, "loose": PAIR_LOOSE, "turn_deg": PAIR_TURN}
    pairs["sentence"] = pair_sentence(pairs["main"]["P3"])

    res = {"settings": {"min_lateral_deg": MIN_LAT, "block": BLOCK, "stride": STRIDE, "seed": ER.SEED,
                        "resamples": ER.RESAMPLES, "wnm3d_commit": "7fe2d5f93a8dc4e2a5a2ec6fe174746928ecdcbb"},
           "sign_check": sc, "validation_saved_labels_collector": val,
           "a2_training_first_block": a2, "a3_training_every_sample": a3, "c_pairs": pairs}

    run = R / "eval-fs1-r2"
    ids, geo, mfirst = model_first_blocks(run)
    elig = [e for e in ids if abs(geo[e]["lateral"]) >= MIN_LAT]
    res["model_first_block"] = {c: share_block([toward(mfirst[c][e], geo[e]["lateral"]) for e in elig],
                                               [ER.scene_of(e) for e in elig]) for c in CONDS}
    if a.gn_matrix is None:
        res["eval_ids"] = {"answered": False,
                           "why": "the reference paths of the evaluation ids (GN-Matrix InteriorGS_test_unseen) are not on the Mac"}
    else:
        res["eval_ids"] = eval_part(a.gn_matrix, eps, R, ids, geo, mfirst, elig, flip)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return 0


def eval_part(gm: Path, eps, R: Path, ids, geo, mfirst, elig, flip) -> dict:
    tr = gn_matrix_rows(gm / "InteriorGS_train_seen.parquet")
    te = gn_matrix_rows(gm / "InteriorGS_test_unseen.parquet")
    kept = sorted(p.stem for p in (R / "stopd-v1" / "export" / "poses").glob("*.json"))
    ratios = []
    for e in kept:
        row = tr.get(e)
        if row is None:
            continue
        n = len(json.loads((R / "stopd-v1" / "export" / "poses" / f"{e}.json").read_text(encoding="utf-8"))["frames"])
        if n > 1:
            ratios.append(raster_length(row) / (n - 1))
    spacing = float(np.median(ratios))
    pext = {}

    def par_ext(e):
        if e not in pext:
            pext[e] = parquet_ext(tr[e], spacing)[0]
        return pext[e]

    val = validate_saved(R, par_ext)
    out = {"answered": True, "spacing_m": spacing, "n_spacing_ids": len(ratios),
           "validation_saved_labels_parquet": val}
    src_checks, src_agree = 0, 0
    for e, d in eps.items():
        if tr.get(e) is None:
            continue
        s0 = d["steps"][0]
        lat = lateral_along(par_ext(e), source_local(float(s0["azimuth_deg"]), float(s0["distance_m"])))
        for t, l in enumerate(lat):
            k = STRIDE * t
            if k >= len(d["steps"]):
                break
            sl = float(d["steps"][k]["lateral_deg"])
            if abs(sl) >= MIN_LAT:
                src_checks += 1
                src_agree += int(sgn(l) == sgn(sl))
    out["source_placement_check"] = {"n": src_checks, "agree": src_agree,
                                     "share": (src_agree / src_checks) if src_checks else None,
                                     "passes": bool(src_checks and src_agree / src_checks >= VALIDATE_SHARE)}
    if not val["passes"]:
        out["read"] = False
        out["why"] = "teacher not validated"
        return out
    out["read"] = True
    missing = [e for e in ids if te.get(e) is None]
    out["ids_without_parquet_row"] = len(missing)
    teach = {}
    for e in ids:
        if te.get(e) is None:
            continue
        ext, n = parquet_ext(te[e], spacing)
        bt = block_turn(ext, 0)
        teach[e] = {"turn": bt["turn_deg"] * flip, "bearing": bt["move_bearing_deg"], "ext": ext}
    el = [e for e in elig if e in teach]
    a1 = {"teacher": share_block([toward(teach[e]["turn"], geo[e]["lateral"]) for e in el], [ER.scene_of(e) for e in el])}
    a1["teacher"]["sentence"] = share_sentence(a1["teacher"])
    a1["teacher_first_move_bearing_toward"] = share_block(
        [toward(teach[e]["bearing"], geo[e]["lateral"]) for e in el], [ER.scene_of(e) for e in el])
    for c in CONDS:
        diffs = [toward(teach[e]["turn"], geo[e]["lateral"]) - toward(mfirst[c][e], geo[e]["lateral"]) for e in el]
        b = ER.scene_boot(diffs, [ER.scene_of(e) for e in el])
        if b["lo"] > 0:
            sent = "the teacher's first turn goes toward the sound's side more often than the model's"
        elif b["hi"] < 0:
            sent = "the teacher's first turn goes toward the sound's side less often than the model's"
        else:
            sent = "the teacher's first turn goes toward the sound's side about as often as the model's"
        a1[f"teacher_minus_{c}"] = dict(b, sentence=sent)
    los_el = [e for e in el if geo[e]["los"]]
    a1["los_at_start"] = share_block([toward(teach[e]["turn"], geo[e]["lateral"]) for e in los_el],
                                     [ER.scene_of(e) for e in los_el])
    out["a1_first_block"] = a1

    b_out = {}
    for label, sub in (("all", [e for e in ids if e in teach]), ("eligible", el)):
        for sec, ss in (("primary", sub), ("teacher_turn_at_least_5", [e for e in sub if abs(teach[e]["turn"]) >= B_SECONDARY_TURN])):
            blk = {}
            for c in CONDS:
                ag = [int(sgn(mfirst[c][e]) == sgn(teach[e]["turn"])) for e in ss]
                bs = share_block(ag, [ER.scene_of(e) for e in ss])
                pm = float(np.mean([mfirst[c][e] > 0 for e in ss])) if ss else None
                pt = float(np.mean([teach[e]["turn"] > 0 for e in ss])) if ss else None
                chance = (pm * pt + (1 - pm) * (1 - pt)) if ss else None
                bs["chance"] = chance
                bs["model_left"] = pm
                bs["teacher_left"] = pt
                bs["sentence"] = (None if not ss else ("the model's first turn follows the teacher's more than chance"
                                  if bs["interval"]["lo"] > chance else "not shown to follow the teacher's beyond chance"))
                blk[c] = bs
            b_out[f"{label}_{sec}"] = blk
    out["b_agreement"] = b_out

    steps = []
    for e in ids:
        if e not in teach:
            continue
        ext = teach[e]["ext"]
        lat = lateral_along(ext, source_local(geo[e]["azimuth"], geo[e]["distance"]))
        for t in range(max(0, len(ext) - BLOCK)):
            if abs(lat[t]) >= MIN_LAT:
                steps.append((toward(block_turn(ext, t)["turn_deg"] * flip, lat[t]), ER.scene_of(e)))
    a4 = share_block([v for v, _ in steps], [s for _, s in steps])
    a4["read"] = out["source_placement_check"]["passes"]
    a4["sentence"] = share_sentence(a4) if a4["read"] else None
    out["a4_every_reference_step"] = a4
    return out


if __name__ == "__main__":
    raise SystemExit(main())
