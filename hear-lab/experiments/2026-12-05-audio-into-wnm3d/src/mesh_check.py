#!/usr/bin/env python3
"""The check render of the repaired acoustic mesh (PLAN amendment "2026-12-25: the acoustic mesh repaired, and a check
render"; values: ../config-mesh-check.yaml; how to run: ../RUN-mesh-check.md). Ours.

  mesh_check.py air    --results RESULTS --scenes DIR [DIR ...] --materials JSON --out OUT.json [--local-out L.json]
  mesh_check.py inputs --results RESULTS --scenes DIR [DIR ...] --out-dir INPUTS        on the Mac, before renting
  mesh_check.py render --inputs INPUTS --run RUN --mesh M --rays R --draw D --rlr-root R --hrtf H --sound W --workers N
  mesh_check.py read   --inputs INPUTS --run RUN                                        writes RUN/read.json, no ids

air: whether the repaired mesh leaves a way through the air from the start and the end of each reference path to the
source. Rendering reuses stop C's cmd_render, stop D's episode_clip and the noise test's lift and ray settings.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXP.parent.parent / "src"))

import stopd_audio as D  # noqa: E402
import stopd_lib as lib  # noqa: E402

AIR_CELL_M = 0.05
SCENE_FILES = ("structure.json", "labels.json")


def load_cfg() -> dict:
    import yaml
    return yaml.safe_load((EXP / "config-mesh-check.yaml").read_text(encoding="utf-8"))


def name_of(mesh: str, rays: int, draw: int) -> str:
    return f"{mesh}-r{rays}-d{draw}"


def scene_dirs(roots) -> dict:
    out = {}
    for d in roots:
        for p in sorted(Path(d).iterdir()):
            if all((p / f).exists() for f in SCENE_FILES):
                out.setdefault(p.name, p)
    return out


# ----------------------------------------------------------------------------- the way through the air
def air_job(job) -> dict:
    import geometry
    import near_silent_why as W
    scene_dir, materials, episodes = job
    structure, labels = geometry.load_scene_files(Path(scene_dir))
    mesh = geometry.build_scene_mesh(Path(scene_dir), Path(materials), lambda q: np.asarray(q, dtype=np.float64))
    V, F = mesh.vertices, mesh.faces.astype(int)
    grid = W.Grid(V.min(0), V.max(0), AIR_CELL_M)
    solid = [grid.flat(W.surface_points(V[F[p.face_start:p.face_end]], AIR_CELL_M / 4)) if p.face_end > p.face_start
             else np.empty(0, int) for p in mesh.parts]
    rows = []
    for ep in episodes:
        src = np.asarray(ep["source"], dtype=float)
        out = set(geometry.repaired_excludes(structure, labels, ep["target"], src))
        regions = grid.regions(np.unique(np.concatenate(
            [solid[i] for i, p in enumerate(mesh.parts) if not (p.kind == "box" and str(p.ident) in out)])))
        s = grid.place(regions, src)
        a, z = (grid.place(regions, np.asarray(ep["eyes"][i], dtype=float)) for i in (0, -1))
        rows.append({"episode_id": ep["episode_id"], "boxes_out": len(out) - 1, "from_start": bool(s and s == a),
                     "from_end": bool(s and s == z)})
    return {"scene": Path(scene_dir).name, "linings": len(geometry.opening_linings(structure, labels)), "episodes": rows}


def cmd_air(a, cfg) -> int:
    run = Path(a.results) / "stopd-v1"
    where, jobs = scene_dirs(a.scenes), {}
    for r in D.read_jsonl(run / "paths" / "main" / "episode_records.jsonl"):
        e, sc = r["episode_id"], D.scene_of(r["episode_id"])
        if sc in where:
            p = json.loads((run / "export" / "poses" / f"{e}.json").read_text(encoding="utf-8"))
            local = json.loads((run / "paths" / "main" / "episodes" / e / "episode.json").read_text(encoding="utf-8"))
            jobs.setdefault(sc, []).append({"episode_id": e, "eyes": [f["gs_eye"] for f in p["frames"]],
                                            "source": local["source_gs"], "target": p["target_ins_id"]})
    with get_context("spawn").Pool(a.workers) as pool:
        got = pool.map(air_job, [(str(where[s]), a.materials, v) for s, v in sorted(jobs.items())], chunksize=1)
    rows = [r for g in got for r in g["episodes"]]
    out = {"what": "a way through the air to the source in the repaired mesh, on stop D's reference paths",
           "cell_m": AIR_CELL_M, "scenes": len(got), "scenes_with_a_lining": sum(g["linings"] > 0 for g in got),
           "linings": sum(g["linings"] for g in got), "episodes": len(rows),
           "episodes_with_other_boxes_out": sum(r["boxes_out"] > 0 for r in rows),
           "from_start": sum(r["from_start"] for r in rows), "from_end": sum(r["from_end"] for r in rows),
           "from_both": sum(r["from_start"] and r["from_end"] for r in rows)}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    if a.local_out:
        Path(a.local_out).write_text(json.dumps(rows) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


# ----------------------------------------------------------------------------- inputs
def cmd_inputs(a, cfg) -> int:
    run, out = Path(a.results) / "stopd-v1", Path(a.out_dir)
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    where = scene_dirs(a.scenes)
    done = {r["episode_id"] for r in D.read_jsonl(run / "paths" / "main" / "episode_records.jsonl")}
    ids = [e for e in D.order_ids(cfg) if e in done and D.scene_of(e) in where][: int(cfg["episodes"]["first_n"])]
    if len(ids) < int(cfg["episodes"]["first_n"]):
        raise SystemExit(f"only {len(ids)} episodes have files")
    (out / "poses" / "poses").mkdir(parents=True)
    for e in ids:
        shutil.copyfile(run / "export" / "poses" / f"{e}.json", out / "poses" / "poses" / f"{e}.json")
    for s in sorted({D.scene_of(e) for e in ids}):
        (out / "scenes" / s).mkdir(parents=True)
        for f in SCENE_FILES:
            shutil.copyfile(where[s] / f, out / "scenes" / s / f)
    (out / "ids.txt").write_text("".join(f"{e}\n" for e in ids), encoding="utf-8")
    keep = set(ids)
    known = [{k: r[k] for k in ("episode_id", "k", "level_dbfs", "los", "cue_side")}
             for r in D.read_jsonl(run / "windows" / "main" / "windows.jsonl") if r["draw"] == "main" and r["episode_id"] in keep]
    (out / "stopd_windows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in known), encoding="utf-8")
    gain = float(json.loads((run / "gain.json").read_text(encoding="utf-8"))["gain_db"])
    D.write_json(out / "inputs.json", {"episodes": len(ids), "scenes": len({D.scene_of(e) for e in ids}), "windows": len(known),
                                       "gain_db": gain})
    print((out / "inputs.json").read_text(encoding="utf-8"))
    return 0


# ----------------------------------------------------------------------------- render
def clip_job(job: dict) -> dict:
    res = D.episode_clip(job)
    path = Path(job["out_dir"]) / f"{job['episode_id']}.npy"
    clip, sec = np.load(path), int(job["sr"])
    for r in res["rows"]:
        r["ear_db"] = ear_difference_db(clip[:, int(r["window_end_sample"]) - sec:int(r["window_end_sample"])])
        r["newest_dbfs"] = lib.rms_both_dbfs(clip[:, int(r["window_end_sample"]) - sec:int(r["window_end_sample"])])
    if not job["keep"]:
        path.unlink()
    return res


def ear_difference_db(second: np.ndarray) -> float:
    """Left over right, so that its sign is Step 2's true_side (+1 = left)."""
    p = np.maximum(np.mean(np.asarray(second, dtype=np.float64) ** 2, axis=1), 1e-300)
    return float(10.0 * np.log10(p[0] / p[1]))


def cmd_render(a, cfg) -> int:
    import stopc_noise as nz
    import stopc_paths as sp
    import render_audio as ra
    import yaml
    c = cfg["conditions"]
    if a.mesh not in c["meshes"] or a.rays not in c["rays"] or a.draw not in c["draws"]:
        raise SystemExit("not one of the conditions of config-mesh-check.yaml")
    name, lift_m = name_of(a.mesh, a.rays, a.draw), float(c["draws"][a.draw]) / 1000.0
    out, wdir = Path(a.run) / "paths" / name, Path(a.run) / "windows" / name
    ids = (Path(a.inputs) / "ids.txt").read_text(encoding="utf-8").split()
    ids_file, poses = nz.prepare_paths(out, ids, False, Path(a.inputs) / "poses", lift_m)
    orig, seen = sp.variant_cfg, {}

    def variant_cfg(s2cfg, variant):
        v = orig(s2cfg, variant)
        base = int(v["rlr"]["overrides"]["indirectRayCount"])
        if a.rays % base:
            raise SystemExit(f"{a.rays} rays is not a multiple of {base}")
        v = nz.noisy_step2_cfg(v, a.rays // base, lift_m)
        seen["rays"] = int(v["rlr"]["overrides"]["indirectRayCount"])
        return v

    sp.variant_cfg = variant_cfg
    ns = argparse.Namespace(variant=a.mesh, ids_file=ids_file, poses_dir=poses, scenes_root=Path(a.inputs) / "scenes",
                            rlr_root=a.rlr_root, hrtf=a.hrtf, sound=a.sound, workers=a.workers, out=out)
    try:
        rc = sp.cmd_render(ns, cfg)
    finally:
        sp.variant_cfg = orig
    if rc:
        return rc
    used = json.loads((out / "run_config.json").read_text(encoding="utf-8"))["rlr_config_used"]
    if seen.get("rays") != a.rays or int(used["indirectRayCount"]) != a.rays:
        raise SystemExit("STOP: the library was not given the ray count of this condition")
    s2cfg = yaml.safe_load((EXP / cfg["step2"]["config"]).read_text(encoding="utf-8"))
    sr = int(s2cfg["rlr"]["sample_rate_hz"])
    source, _ = ra.load_source(Path(a.sound), sr, float(s2cfg["sound"]["loudness"]["target_dbfs"]))
    (wdir / "clips").mkdir(parents=True)
    np.save(wdir / "source.npy", source)
    jobs = [{"episode_id": e, "render_dir": str(out), "audio": cfg["audio"], "sr": sr, "draw": name,
             "source_npy": str(wdir / "source.npy"), "crossfade": int(round(float(s2cfg["clips"]["crossfade_s"]) * sr)),
             "clips_gain_db": float(s2cfg["clips"]["gain_db"]), "out_dir": str(wdir / "clips"),
             "keep": [a.mesh, a.rays, a.draw] in c["keep_clips"]} for e in ids]
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=get_context("spawn")) as ex:
        res = list(ex.map(clip_job, jobs))
    with open(wdir / "windows.jsonl", "w", encoding="utf-8") as fh:
        for r in res:
            for x in r["rows"]:
                fh.write(json.dumps(x, default=float) + "\n")
    print(f"[mesh check] {name}: {sum(len(r['rows']) for r in res)} windows")
    return 0


# ----------------------------------------------------------------------------- reading
def boot(values, scenes, cfg) -> dict:
    v = np.asarray(values, dtype=float)
    if not len(v):
        return {"n": 0, "n_scenes": 0, "mean": None, "lo": None, "hi": None}
    uniq, inv = np.unique(np.asarray(scenes), return_inverse=True)
    S, b = len(uniq), cfg["reading"]["boot"]
    counts = np.random.default_rng(b["seed"]).multinomial(S, np.full(S, 1.0 / S), size=b["resamples"]).astype(float)
    m = (counts @ np.bincount(inv, weights=v, minlength=S)) / (counts @ np.bincount(inv, minlength=S))
    lo, hi = np.quantile(m, [(1 - b["level"]) / 2, (1 + b["level"]) / 2])
    return {"n": len(v), "n_scenes": S, "mean": float(v.mean()), "lo": float(lo), "hi": float(hi)}


def above_noise(T: dict, level: dict, newest: dict, base: dict, scene: dict, groups: dict, cfg: dict) -> dict:
    """Beside the bars: how much of the sound a microphone noise would cover, and the side on what it would not."""
    rd, out = cfg["reading"], {}
    for m in cfg["conditions"]["meshes"]:
        for r in cfg["conditions"]["rays"]:
            a, b = name_of(m, r, 1), name_of(m, r, 2)
            for g, keys in groups.items():
                use = [k for k in keys if abs(base[k]["lateral_deg"]) >= rd["min_lateral_deg"] and min(level[a][k], level[b][k], newest[a][k], newest[b][k]) > rd["noise_dbfs"]]
                at = [scene[k] for k in use]
                out.setdefault(f"{m}-r{r}", {})[g] = {
                    "share_below_dbfs": {f"{rd['noise_dbfs'] + x:.1f}": float(np.mean([level[a][k] < rd["noise_dbfs"] + x for k in keys]))
                                         if keys else None for x in rd["noise_beside_db"]},
                    "louder_ear_same_in_both_draws": boot([(T[a][k]["ear_db"] > 0) == (T[b][k]["ear_db"] > 0) for k in use], at, cfg),
                    "time_cue_on_the_true_side": boot([T[a][k]["cue_side"] == base[k]["true_side"] for k in use], at, cfg)}
    return out


def read(T: dict, known: list, gain: float, cfg: dict) -> dict:
    """T: condition name -> {(episode, k): row}. Line of sight: in the old mesh. Out of sight: in neither mesh (500 rays, draw 1)."""
    rd, bars = cfg["reading"], cfg["reading"]["bars"]
    base = T[name_of("old", 500, 1)]
    keys = sorted(base)
    if any(set(t) != set(keys) for t in T.values()) or {(r["episode_id"], r["k"]) for r in known} != set(keys):
        raise SystemExit("the conditions do not hold the same windows")
    scene = {k: base[k]["scene"] for k in keys}
    new = T[name_of("repaired", 500, 1)]
    occ, los = [k for k in keys if not base[k]["los"] and not new[k]["los"]], [k for k in keys if base[k]["los"]]
    level = {c: {k: t[k]["level_dbfs"] + gain for k in keys} for c, t in T.items()}
    newest = {c: {k: t[k]["newest_dbfs"] + gain for k in keys} for c, t in T.items()}
    side = lambda k: abs(base[k]["lateral_deg"]) >= rd["min_lateral_deg"]
    pair = lambda m, r: (name_of(m, r, 1), name_of(m, r, 2))
    quiet = {c: boot([level[c][k] < rd["quiet_below_dbfs"] for k in occ], [scene[k] for k in occ], cfg) for c in T}
    right = {c: boot([t[k]["cue_side"] == base[k]["true_side"] for k in los if side(k)], [scene[k] for k in los if side(k)], cfg)
             for c, t in T.items()}
    agree, per = {}, {}
    for m in cfg["conditions"]["meshes"]:
        for r in cfg["conditions"]["rays"]:
            a, b = pair(m, r)
            use = [k for k in occ if side(k) and min(level[a][k], level[b][k], newest[a][k], newest[b][k]) > rd["audible_above_dbfs"]]
            per[m, r] = {k: float((T[a][k]["ear_db"] > 0) == (T[b][k]["ear_db"] > 0)) for k in use}
            cue = [k for k in use if T[a][k]["cue_side"] and T[b][k]["cue_side"]]
            agree[f"{m}-r{r}"] = {
                "louder_ear": boot(list(per[m, r].values()), [scene[k] for k in per[m, r]], cfg),
                "time_cue_where_both_have_one": boot([T[a][k]["cue_side"] == T[b][k]["cue_side"] for k in cue], [scene[k] for k in cue], cfg),
                "louder_ear_on_the_source_side": boot([np.sign(T[a][k]["ear_db"]) == base[k]["true_side"] for k in use], [scene[k] for k in use], cfg),
                "median_ear_difference_between_draws_db": float(np.median([abs(T[a][k]["ear_db"] - T[b][k]["ear_db"]) for k in use])) if use else None}
    both = sorted(set(per["repaired", 500]) & set(per["repaired", 5000]))
    more = boot([per["repaired", 5000][k] - per["repaired", 500][k] for k in both], [scene[k] for k in both], cfg)
    old_known = {(r["episode_id"], r["k"]): r for r in known}
    was = float(np.mean([old_known[k]["level_dbfs"] + gain < rd["quiet_below_dbfs"] for k in occ]))
    was_right = float(np.mean([old_known[k]["cue_side"] == base[k]["true_side"] for k in los if side(k)]))
    c0 = name_of("old", 500, 1)
    out = {"windows": len(keys), "out_of_sight": len(occ), "scenes": len(set(scene.values())), "gain_db": gain,
           "came_into_sight": sum(new[k]["los"] and not base[k]["los"] for k in keys),
           "known_answer": {"stop_d_quiet_share": was, "here": quiet[c0]["mean"], "stop_d_line_of_sight_side": was_right,
                            "line_of_sight_side": right[c0]["mean"],
                            "same_line_of_sight": all(old_known[k]["los"] == base[k]["los"] for k in keys),
                            "largest_level_gap_db": float(max(abs(old_known[k]["level_dbfs"] - base[k]["level_dbfs"]) for k in los)) if los else None},
           "between_quiet_and_audible": {c: float(np.mean([rd["quiet_below_dbfs"] <= level[c][k] <= rd["audible_above_dbfs"] for k in occ])) for c in T},
           "quiet_out_of_sight": quiet, "line_of_sight_side_right": right, "two_draws": agree, "rays_5000_minus_500": more,
           "beside_noise": above_noise(T, level, newest, base, scene, {"line_of_sight": los, "out_of_sight": occ}, cfg)}
    ka = out["known_answer"]
    ka["passes"] = bool(ka["same_line_of_sight"] and abs(ka["here"] - was) <= bars["known_quiet_share_tol"] and abs(right[c0]["mean"] - was_right) <= bars["known_los_side_tol"])
    if not ka["passes"]:
        out["reading"] = "not read: the old mesh does not reproduce stop D"
        return out
    rays = 5000 if more["mean"] is not None and more["mean"] >= bars["rays_gain_min"] and more["lo"] > 0 else 500
    n = name_of("repaired", rays, 1)
    mesh_ok = quiet[n]["mean"] <= bars["repaired_quiet_max"]
    los_ok = right[name_of("old", rays, 1)]["mean"] - right[n]["mean"] <= bars["los_drop_max"]
    a = agree[f"repaired-r{rays}"]["louder_ear"]["mean"]
    out["choice"] = {"rays": rays, "mesh": "repaired" if mesh_ok and los_ok else "undecided", "quiet_ok": mesh_ok, "line_of_sight_ok": los_ok,
                     "side_repeats": bool(a is not None and a >= bars["draws_agree_min"])}
    out["reading"] = "; ".join([
        f"the repaired mesh is used, at {rays} rays" if mesh_ok and los_ok else
        "the repair is not enough: too many windows stay near-silent" if not mesh_ok else "the repair harms the line-of-sight side",
        "the side out of sight repeats between draws" if out["choice"]["side_repeats"] else
        "the side out of sight does not repeat between draws: no claim may rest on it"])
    return out


def cmd_read(a, cfg) -> int:
    run, T, wall = Path(a.run), {}, {}
    for m in cfg["conditions"]["meshes"]:
        for r in cfg["conditions"]["rays"]:
            for d in cfg["conditions"]["draws"]:
                n = name_of(m, r, d)
                T[n] = {(x["episode_id"], x["k"]): x for x in D.read_jsonl(run / "windows" / n / "windows.jsonl")}
                rec = D.read_jsonl(run / "paths" / n / "episode_records.jsonl")
                wall[n] = {"simulate_s_per_step": sum(x["timing_s"]["simulate_total"] for x in rec) / sum(x["n_steps"] for x in rec),
                           "core_s_per_window": sum(x["timing_s"]["episode_total"] for x in rec) / len(T[n])}
    inputs = json.loads((Path(a.inputs) / "inputs.json").read_text(encoding="utf-8"))
    out = read(T, D.read_jsonl(Path(a.inputs) / "stopd_windows.jsonl"), float(inputs["gain_db"]), cfg)
    out["time"] = wall
    out["written_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    D.write_json(run / "read.json", out)
    print(json.dumps(out, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("air")
    p.add_argument("--materials", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--local-out", default=None)
    p.add_argument("--workers", type=int, default=4)
    q = sub.add_parser("inputs")
    q.add_argument("--out-dir", required=True)
    for x in (p, q):
        x.add_argument("--results", required=True)
        x.add_argument("--scenes", nargs="+", required=True)
    p = sub.add_parser("render")
    p.add_argument("--mesh", required=True)
    p.add_argument("--rays", type=int, required=True)
    p.add_argument("--draw", type=int, required=True)
    p.add_argument("--rlr-root", type=Path, required=True)
    p.add_argument("--hrtf", type=Path, required=True)
    p.add_argument("--sound", type=Path, required=True)
    p.add_argument("--workers", type=int, required=True)
    q = sub.add_parser("read")
    for x in (p, q):
        x.add_argument("--inputs", required=True)
        x.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    return {"air": cmd_air, "inputs": cmd_inputs, "render": cmd_render, "read": cmd_read}[a.cmd](a, load_cfg())


if __name__ == "__main__":
    sys.exit(main())
