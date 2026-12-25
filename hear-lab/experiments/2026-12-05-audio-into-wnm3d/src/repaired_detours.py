#!/usr/bin/env python3
"""Beside the probe on the repaired sound: detour groups, first 10 ms, starts (PLAN.md amendment "2026-12-25: a probe on the repaired sound", items 8 and 9).

  repaired_detours.py windows --results <results> --probe <results/repaired-probe-v1> --out detours.json
  repaired_detours.py starts  --results <results> --check3 <check3_InteriorGS_test_unseen.csv> --test-ids <file> --out starts.json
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
sys.path[:0] = [str(HERE), str(EXP.parents[1] / "src"), str(EXP.parent / "2026-11-26-step2-audio-check" / "src"),
                str(EXP.parent / "2026-12-03-encoder-check" / "src")]

import stopd_lib as lib  # noqa: E402

GROUPS = ("under 1.5", "1.5 to 2", "over 2")
SEED, RESAMPLES, SR = 20261206, 10000, 44100
CHECK = "mesh-check-v1"
WINDOW_S, FPS = 10.08, 10.0


def load(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def group(ratio: float) -> str:
    return GROUPS[0] if ratio < 1.5 else GROUPS[1] if ratio <= 2 else GROUPS[2]


def detour(eyes, source) -> float:
    e, s = np.asarray(eyes, dtype=float)[:, :2], np.asarray(source, dtype=float)[:2]
    left = np.linalg.norm(np.diff(e, axis=0), axis=1).sum() + np.linalg.norm(s - e[-1])
    return float(left / np.linalg.norm(s - e[0]))


def share(x, scenes):
    x = np.asarray(x, dtype=float)
    if not len(x):
        return {"n": 0}
    u, inv = np.unique(scenes, return_inverse=True)
    c, n = np.bincount(inv, weights=x), np.bincount(inv)
    w = np.random.default_rng(SEED).multinomial(len(u), np.full(len(u), 1 / len(u)), size=RESAMPLES)
    lo, hi = np.quantile((w @ c) / (w @ n), [0.025, 0.975])
    return {"n": len(x), "scenes": len(u), "mean": float(x.mean()), "lo": float(lo), "hi": float(hi)}


def ring(clip, onset: int, end: int) -> dict:
    """The arrival after one dry onset (a 10 dB rise over the 50 ms before it, within 150 ms) and the louder ear of its first 10 ms and first second."""
    ms = SR // 1000
    a = onset - 50 * ms
    e = np.square(clip[:, a:onset + 150 * ms].astype(np.float64)).sum(0)
    f = e[: len(e) // ms * ms].reshape(-1, ms).sum(1)
    up = np.flatnonzero(f[50:] > 10 * max(f[:50].max(), 1e-30))
    if not len(up):
        return {}
    s = onset + int(up[0]) * ms
    p = [np.square(clip[:, s:min(s + n, end)].astype(np.float64)).sum(1) for n in (10 * ms, SR)]
    return {k: float(10 * np.log10((v[0] + 1e-30) / (v[1] + 1e-30))) for k, v in zip(("first_10_ms", "second"), p)}


def first_onset(begin: int, start_offset: int, step_samples: int, length: int) -> int:
    """Clip sample of the first dry onset: the saved clips begin with stop D's pre-roll, which shifts the source."""
    return (begin - lib.preroll_offset(start_offset, lib.preroll_steps(WINDOW_S, FPS), step_samples)) % length


def cmd_windows(a) -> int:
    run, inp = a.results / CHECK, a.results / "mesh-check-inputs"
    dry = np.abs(np.load(run / "windows" / "repaired-r500-d1" / "source.npy")).ravel()
    begin = int(np.flatnonzero(dry > 0.01 * dry.max())[0])
    frames = {p.stem: json.loads(p.read_text(encoding="utf-8"))["frames"] for p in (inp / "poses" / "poses").glob("*.json")}
    out = {"what": "detour groups beside the probe, no bar", "dry_onset_s": begin / SR, "dry_length_s": len(dry) / SR}
    for rays in (500, 5000):
        name = f"repaired-r{rays}-d1"
        rows, z = load(run / "windows" / name / "windows.jsonl"), np.load(a.probe / f"pred-r{rays}.npz")
        local = {e: json.loads((run / "paths" / name / "episodes" / e / "episode.json").read_text(encoding="utf-8")) for e in {r["episode_id"] for r in rows}}
        clips = {}
        G, new, rings = [], [], []
        for r in rows:
            e, end = r["episode_id"], int(r["window_end_sample"])
            if e not in clips:
                clips = {e: np.load(run / "windows" / name / "clips" / f"{e}.npy")}
            G.append(group(detour([f["gs_eye"] for f in frames[e][r["frame"]:]], local[e]["source_gs"])))
            p = np.square(clips[e][:, max(end - SR, 0):end].astype(np.float64)).sum(1)
            new.append(float(10 * np.log10((p[0] + 1e-30) / (p[1] + 1e-30))))
            first = first_onset(begin, int(local[e]["start_offset_samples"]), int(local[e]["step_samples"]), len(dry))
            k = (end - SR - 150 * SR // 1000 - first) // len(dry)
            rings.append(ring(clips[e], first + k * len(dry), end) if k >= 0 and first + k * len(dry) >= 50 * SR // 1000 else {})
        G, new = np.array(G), np.array(new)
        scene = np.array([r["scene"] for r in rows])
        cue = np.array([r["cue_side"] for r in rows])
        first = np.array([r["k"] == 0 for r in rows])
        early, whole = (np.array([x.get(k, np.nan) for x in rings]) for k in ("first_10_ms", "second"))
        az = np.array([r["azimuth_deg"] for r in rows], dtype=float)
        res = {}
        for target, angle, mask, key in (("source", az, z["tested"], "side"), ("way", z["way"], z["hidden"] & z["audible"] & (np.abs(z["way_lat"]) >= 20), "way")):
            t = lib.side_of(angle)
            for g in ("all",) + GROUPS:
                for part, extra in (("windows", np.ones(len(rows), bool)), ("first windows", first)):
                    m = mask & extra & ((G == g) if g != "all" else True)
                    both = lib.lr_block(angle[m], z[f"{key}__both__newest"][:, m], scene[m], RESAMPLES, 0.95, SEED)
                    ok = m & np.isfinite(early)
                    res[f"{target}/{g}/{part}"] = {
                        "windows": int(m.sum()), "scenes": len(set(scene[m])), "probe": both.get("balanced"),
                        "louder_ear": share(np.sign(new[m]) == t[m], scene[m]),
                        "time_cue_where_there_is_one": share(cue[m & (cue != 0)] == t[m & (cue != 0)], scene[m & (cue != 0)]),
                        "onset_found": int(ok.sum()), "first_10_ms": share(np.sign(early[ok]) == t[ok], scene[ok]),
                        "same_ring_full_second": share(np.sign(whole[ok]) == t[ok], scene[ok])}
        m = np.array([bool(r["los"]) and abs(r["lateral_deg"]) >= 20 for r in rows]) & np.isfinite(early)
        res["in sight, known answer"] = {"first_10_ms": share(np.sign(early[m]) == lib.side_of(az[m]), scene[m]),
                                         "same_ring_full_second": share(np.sign(whole[m]) == lib.side_of(az[m]), scene[m])}
        out[f"r{rays}"] = res
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return 0


# ----------------------------------------------------------------------------- starts
def blocked(tri, a, b, margin_m: float = 0.01) -> bool:
    """rlr_binding.segment_blocked's question on the same triangles, without the engine."""
    d = b - a
    m = margin_m / np.linalg.norm(d)
    e1, e2, s = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], a - tri[:, 0]
    h, q = np.cross(d, e2), np.cross(s, e1)
    det = (e1 * h).sum(1)
    ok = np.abs(det) > 1e-14
    f = np.where(ok, 1 / np.where(ok, det, 1), 0)
    u, v, t = f * (s * h).sum(1), f * (q @ d), f * (e2 * q).sum(1)
    return bool(np.any(ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= m) & (t <= 1 - m)))


def sight_job(job) -> list:
    import geometry
    scene_dir, materials, items = job
    structure, labels = geometry.load_scene_files(scene_dir)
    out = []
    for x in items:
        src = np.array(x["source"])
        for mesh, excl in (("old", [x["target"]]), ("repaired", geometry.repaired_excludes(structure, labels, x["target"], src))):
            m = geometry.build_scene_mesh(scene_dir, materials, lambda q: np.asarray(q, dtype=np.float64), exclude_ins_ids=excl)
            tri = m.vertices[m.faces.astype(int)]
            out += [((mesh, k), not blocked(tri, np.array(eye), src)) for k, eye in x["eyes"]]
    return out


def in_frame(points, eye, forward) -> np.ndarray:
    """Inside the driving camera's picture: 480 x 360, 70 degrees high."""
    f = np.asarray(forward, dtype=float) / np.linalg.norm(forward)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    d = points - np.asarray(eye, dtype=float)
    z, up = d @ f, np.tan(np.radians(35))
    return (z > 0.05) & (np.abs(d @ r) <= up * 480 / 360 * z) & (np.abs(d @ np.cross(r, f)) <= up * z)


def box_surface(corners) -> np.ndarray:
    c, g = np.asarray(corners, dtype=float), np.linspace(0, 1, 15)
    low = c[np.argsort(c[:, 2])[:4], :2]
    q = low[np.argsort(np.arctan2(*(low - low.mean(0)).T[::-1]))]
    z0, z1 = c[:, 2].min(), c[:, 2].max()
    return np.array([[*(q[0] + u * (q[1] - q[0]) + v * (q[3] - q[0])), z0 + w * (z1 - z0)]
                     for u in g for v in g for w in g if min(u, v, w) == 0 or max(u, v, w) == 1])


def cmd_starts(a) -> int:
    import geometry
    import mesh_check as M
    import step2lib as s2
    check, inp, res = a.results / CHECK, a.results / "mesh-check-inputs", a.results
    mat = res / "evalfs1-scenecheck/rlr/RLRAudioPropagationPkg/data/mp3d_material_config.json"
    truth, at, jobs = {}, defaultdict(list), defaultdict(list)
    for mesh in ("old", "repaired"):
        for r in load(check / "windows" / f"{mesh}-r500-d1" / "windows.jsonl"):
            if r["k"] % 4 == 0:
                truth[mesh, (r["episode_id"], r["frame"])] = r["los"]
                at[r["episode_id"]].append(r["frame"])
    for e, fr in at.items():
        p = json.loads((inp / "poses" / "poses" / f"{e}.json").read_text(encoding="utf-8"))
        src = json.loads((check / "paths" / "repaired-r500-d1" / "episodes" / e / "episode.json").read_text(encoding="utf-8"))["source_gs"]
        jobs[inp / "scenes" / e.rsplit("_", 1)[0]].append({"source": src, "target": str(p["target_ins_id"]),
                                                           "eyes": [((e, f), p["frames"][f]["gs_eye"]) for f in sorted(set(fr))]})
    run = res / "eval-fs1-r2/intact/runs/T"
    f0, r0 = ({r["episode_id"]: r for r in load(run / n) if r["frame"] == 0} for n in ("stope_client_frames.jsonl", "stope_render_frames.jsonl"))
    where = M.scene_dirs([str(res / "evalfs1-scenecheck" / d) for d in ("scenes", "train-scenes")])
    dev, box = defaultdict(list), {}
    for e, f in f0.items():
        best = []
        for x in geometry.load_scene_files(where[e.rsplit("_", 1)[0]])[1]:
            if "bounding_box" in x:
                c = geometry.box_corners(x)
                d = s2.source_direction(np.array(f["eye"]), np.array(f["forward"]), c.mean(0))
                best.append((sum(abs(d[k] - r0[e][k]) for k in ("distance_m", "azimuth_deg", "lateral_deg")), str(x["ins_id"]), c))
        gap, target, box[e] = min(best, key=lambda t: t[0])
        if gap > 1e-3:
            raise SystemExit("a start's source box was not found")
        dev[where[e.rsplit("_", 1)[0]]].append({"source": box[e].mean(0).tolist(), "target": target, "eyes": [(e, f["eye"])]})
    with get_context("spawn").Pool(a.workers) as pool:
        seen, sight = (dict(x for g in pool.map(sight_job, [(d, mat, v) for d, v in j.items()], chunksize=1) for x in g) for j in (jobs, dev))
    rows = {f"{r['scene']}_{r['trajectory_id']}": r for r in csv.DictReader(a.check3.open(encoding="utf-8"))}
    walk = lambda e: float(rows[e]["path_length_m"]) + float(rows[e]["goal_to_box_horiz_m"])
    ratio = {e: walk(e) / float(np.linalg.norm(box[e].mean(0)[:2] - np.array(f0[e]["eye"])[:2])) for e in f0}
    test = a.test_ids.read_text(encoding="utf-8").split()
    rough = {e: walk(e) / float(rows[e]["cam_to_box_centre_m"]) for e in list(f0) + test}

    def count(ids):
        ids = list(ids)
        return {"starts": len(ids), "scenes": len({e.rsplit("_", 1)[0] for e in ids})}

    def by_group(ids, how):
        ids = list(ids)
        return {"all": count(ids), **{g: count(e for e in ids if group(how[e]) == g) for g in GROUPS}}

    out_of_frame = [e for e in f0 if not in_frame(box_surface(box[e]), f0[e]["eye"], f0[e]["forward"]).any()]
    lateral = [e for e in f0 if abs(r0[e]["lateral_deg"]) >= 20]
    free = [e for e in f0 if sight["repaired", e]]
    out = {"what": "starts by view, acoustic line of sight and detour ratio",
           "known_answer_sight_as_the_engine_had_it": {m: [sum(seen[k] == v for k, v in truth.items() if k[0] == m), sum(k[0] == m for k in truth)] for m in ("old", "repaired")},
           "known_answer_old_mesh_on_the_development_starts": [sum(sight["old", e] == r0[e]["los"] for e in f0), len(f0)],
           "development": {"in_acoustic_sight": {m: count(e for e in f0 if sight[m, e]) for m in ("old", "repaired")},
                           "source_out_of_the_picture": count(out_of_frame),
                           "out_of_the_picture_in_acoustic_sight_repaired": count(e for e in out_of_frame if e in free),
                           "the_same_and_20_deg_to_a_side": count(e for e in out_of_frame if e in free and e in lateral),
                           "out_of_acoustic_sight_and_20_deg_repaired": by_group((e for e in lateral if e not in free), ratio),
                           "all_starts": by_group(f0, ratio), "all_starts_rough_ratio": by_group(f0, rough),
                           "same_group_by_both_ratios": [sum(group(ratio[e]) == group(rough[e]) for e in f0), len(f0)]},
           "test_no_scene_files_on_the_mac": {"all_starts_rough_ratio": by_group(test, rough),
                                              "source_not_visible": by_group((e for e in test if rows[e]["visible_primary"] == "0"), rough),
                                              "source_out_of_the_picture_acoustic_sight_unknown": by_group((e for e in test if rows[e]["n_in_image"] == "0"), rough)}}
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("windows", "starts"):
        s = sub.add_parser(c)
        s.add_argument("--results", required=True, type=Path)
        s.add_argument("--out", required=True, type=Path)
        s.add_argument("--probe", type=Path)
        s.add_argument("--check3", type=Path)
        s.add_argument("--test-ids", type=Path)
        s.add_argument("--workers", type=int, default=3)
    a = ap.parse_args(argv)
    return {"windows": cmd_windows, "starts": cmd_starts}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
