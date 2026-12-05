#!/usr/bin/env python3
"""Stop C follow-up: the render noise test (PLAN note "2026-12-05: stop C follow-up, render noise test"; arms A and B).
Renders stop C's inputs again under one changed condition at a time; nothing else differs from stop C's renders.

  stopc_noise.py inputs --ids-cap IDS_CAP --poses-from EXPORT/poses --out-dir INPUTS     # on the Mac, before renting
  stopc_noise.py paths --poses-dir D --scenes-root S --rlr-root R --hrtf H --sound W --workers N \
      [--reverse] [--ray-mult 1|4|16] [--lift-mm 0|1] --out RUN/paths/<condition>
  stopc_noise.py r1 --place-dir P --scenes-root S --clips-root C --rlr-root R --hrtf H --workers N \
      [--reverse] [--ray-mult 1|4|16] [--lift-mm 0|1] --run RUN/r1/<condition>

The path episodes and the number of R1 files come from config-noise.yaml (--noise-config): Step 2's 12 batch episodes
and the first 10 picked R1 files.

Conditions (RUN-noise.md): the worker count (--workers; 0 is not allowed: every render runs in spawned processes as stop
C's did); the order the jobs are handed out (--reverse); RLR's indirectRayCount times 1, 4 or 16 (--ray-mult;
indirectRayDepth and every other setting unchanged); the listener 1 mm higher at every step and file (--lift-mm 1; only
used when one host gives identical draws whatever else is changed). Paths: stop C's indirect_on settings and code
(stopc_paths.cmd_render, render_audio.render_episode, one RLR context per episode, temporal coherence on). R1: stop C's
indirect_on settings and still_scenes.render_scene (one RLR context per source position).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import stopc_paths as sp  # noqa: E402  (puts Step 2's src on sys.path)
import stopc_r1  # noqa: E402  (puts the encoder check's and the scene generator's src on sys.path)
import still_scenes as ss  # noqa: E402

RAY_MULTS = (1, 4, 16)
LIFTS_MM = (0.0, 1.0)
NOISE_CFG = sp.EXP / "config-noise.yaml"


def load_noise_cfg(path: Path | None = None) -> dict:
    """config-noise.yaml, checked: a non-empty list of distinct path episode ids, first_n_of_ids_cap equal to its length,
    and a positive R1 file count."""
    import yaml
    c = yaml.safe_load(Path(path or NOISE_CFG).read_text(encoding="utf-8"))
    ids = [str(x) for x in c["path_episodes"]["ids"]]
    if not ids or len(set(ids)) != len(ids):
        raise SystemExit("config-noise.yaml: path_episodes.ids must be a non-empty list of distinct ids")
    if int(c["path_episodes"]["first_n_of_ids_cap"]) != len(ids):
        raise SystemExit("config-noise.yaml: first_n_of_ids_cap must equal the number of ids")
    if int(c["r1"]["n"]) < 1:
        raise SystemExit("config-noise.yaml: r1.n must be at least 1")
    c["path_episodes"]["ids"] = ids
    return c


def scene_of(eid: str) -> str:
    """The InteriorGS scene of an episode id (the id without its last _<n> part)."""
    return eid.rsplit("_", 1)[0]


def write_inputs(ncfg: dict, ids_cap: Path, poses_from: Path, out_dir: Path) -> dict:
    """On the Mac before renting: checks the config's ids are the first n of Step 2's order, writes ids.txt and
    scenes.txt (scenes in first-seen order) and copies the episodes' pose files from stop C's export into out_dir/poses/.
    Never overwrites."""
    import shutil
    ids = ncfg["path_episodes"]["ids"]
    cap = [x for x in Path(ids_cap).read_text(encoding="utf-8").split() if x]
    if cap[: len(ids)] != ids:
        raise SystemExit(f"config-noise.yaml ids are not the first {len(ids)} of {ids_cap}")
    out_dir = Path(out_dir)
    (out_dir / "poses").mkdir(parents=True, exist_ok=True)
    scenes = list(dict.fromkeys(scene_of(x) for x in ids))
    for name, rows in (("ids.txt", ids), ("scenes.txt", scenes)):
        if (out_dir / name).exists():
            raise SystemExit(f"{out_dir / name} exists; never overwritten")
        (out_dir / name).write_text("".join(f"{x}\n" for x in rows), encoding="utf-8")
    for x in ids:
        src, dst = Path(poses_from) / f"{x}.json", out_dir / "poses" / f"{x}.json"
        if dst.exists():
            raise SystemExit(f"{dst} exists; never overwritten")
        shutil.copyfile(src, dst)
    return {"n_ids": len(ids), "n_scenes": len(scenes), "out_dir": str(out_dir)}


def prepare_paths(out: Path, ids: list, reverse: bool, poses_dir: Path, lift_m: float) -> tuple:
    """Creates out's parent folder, writes <out>.ids.txt in the render order and, with a lift, <out>.lifted-poses/;
    returns (ids_file, poses_dir to render from). Refuses an existing out."""
    out = Path(out)
    if out.exists():
        raise SystemExit(f"--out {out} exists; results are never overwritten")
    out.parent.mkdir(parents=True, exist_ok=True)
    ids = ordered(ids, reverse)
    ids_file = Path(str(out) + ".ids.txt")
    ids_file.write_text("".join(f"{x}\n" for x in ids), encoding="utf-8")
    if not lift_m:
        return ids_file, Path(poses_dir)
    lifted = Path(str(out) + ".lifted-poses")
    (lifted / "poses").mkdir(parents=True)
    for eid in ids:
        p = json.loads((Path(poses_dir) / "poses" / f"{eid}.json").read_text(encoding="utf-8"))
        (lifted / "poses" / f"{eid}.json").write_text(json.dumps(lifted_poses(p, lift_m)), encoding="utf-8")
    return ids_file, lifted


# ----------------------------------------------------------------------------- pure parts (tested on the Mac)
def check_condition(ray_mult: int, lift_mm: float, workers: int) -> None:
    if int(ray_mult) not in RAY_MULTS:
        raise SystemExit(f"--ray-mult must be one of {RAY_MULTS}")
    if float(lift_mm) not in LIFTS_MM:
        raise SystemExit(f"--lift-mm must be one of {LIFTS_MM}")
    if int(workers) < 1:
        raise SystemExit("--workers must be at least 1 (spawned processes, as stop C)")


def noisy_overrides(overrides: dict, ray_mult: int) -> dict:
    """RLR overrides with indirectRayCount multiplied (SoundSpaces 2.0's 500 times 1, 4 or 16); nothing else changes."""
    out = dict(overrides)
    if "indirectRayCount" not in out:
        raise ValueError("indirectRayCount is not set in the overrides (stop C sets 500)")
    out["indirectRayCount"] = int(out["indirectRayCount"]) * int(ray_mult)
    return out


def lifted_poses(p: dict, lift_m: float) -> dict:
    """A pose export file with the listener lift_m higher at every frame (GS frame, z up; render_audio checks the ear
    height against config poses.listener_height_m_expected, which noisy_step2_cfg lifts by the same amount)."""
    q = copy.deepcopy(p)
    q["listener_height_m"] = float(p["listener_height_m"]) + lift_m
    for fr in q["frames"]:
        e = list(fr["gs_eye"])
        e[2] = float(e[2]) + lift_m
        fr["gs_eye"] = e
    return q


def noisy_step2_cfg(vcfg: dict, ray_mult: int, lift_m: float) -> dict:
    out = copy.deepcopy(vcfg)
    out["rlr"]["overrides"] = noisy_overrides(out["rlr"]["overrides"], ray_mult)
    out["poses"]["listener_height_m_expected"] = float(out["poses"]["listener_height_m_expected"]) + lift_m
    return out


def ordered(items: list, reverse: bool) -> list:
    return list(reversed(items)) if reverse else list(items)


def condition_record(a) -> dict:
    return {"workers": int(a.workers), "reverse": bool(a.reverse), "ray_mult": int(a.ray_mult),
            "lift_mm": float(a.lift_mm), "argv": sys.argv, "repo_commit": os.environ.get("REPO_COMMIT", "not set"),
            "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


# ----------------------------------------------------------------------------- paths (Linux, RLR)
def cmd_paths(a, cfg) -> int:
    check_condition(a.ray_mult, a.lift_mm, a.workers)
    lift_m = float(a.lift_mm) / 1000.0
    ids = load_noise_cfg(a.noise_config)["path_episodes"]["ids"]
    ids_file, poses_dir = prepare_paths(a.out, ids, a.reverse, a.poses_dir, lift_m)
    orig = sp.variant_cfg
    seen = {}

    def variant_cfg(s2cfg, variant):           # the one place stop C's render reads its settings from
        v = orig(s2cfg, variant)
        seen["base_rays"] = int(v["rlr"]["overrides"]["indirectRayCount"])
        return noisy_step2_cfg(v, a.ray_mult, lift_m)

    sp.variant_cfg = variant_cfg
    ns = argparse.Namespace(variant="indirect_on", ids_file=ids_file, poses_dir=poses_dir, scenes_root=a.scenes_root,
                            rlr_root=a.rlr_root, hrtf=a.hrtf, sound=a.sound, workers=a.workers, out=a.out)
    rc = sp.cmd_render(ns, cfg)
    if a.out.exists():
        (a.out / "noise_condition.json").write_text(json.dumps(condition_record(a), indent=1) + "\n", encoding="utf-8")
        used = json.loads((a.out / "run_config.json").read_text(encoding="utf-8"))["rlr_config_used"]
        if "base_rays" not in seen:
            print("STOP: stop C's render never read its settings through variant_cfg", file=sys.stderr)
            return 2
        want = seen["base_rays"] * int(a.ray_mult)
        if int(used["indirectRayCount"]) != want:
            print(f"STOP: the library was given indirectRayCount {used['indirectRayCount']}, not {want}", file=sys.stderr)
            return 2
    return rc


# ----------------------------------------------------------------------------- R1 (Linux, RLR)
class LiftedResponder(ss.RlrResponder):
    """still_scenes' responder with the listener lift_m higher (z up, rlr_tracks' frame); lift 0 is the responder as
    stop C used it. Module level so that spawned workers can unpickle it."""

    def __init__(self, *args, lift_m: float = 0.0, **kw):
        super().__init__(*args, **kw)
        self.lift_m = float(lift_m)

    def lifted_eye(self, eye):
        import numpy as np
        e = np.asarray(eye, float).copy()
        e[2] += self.lift_m
        return e

    def __call__(self, room, eye, fwd, position):
        return super().__call__(room, self.lifted_eye(eye), fwd, position)


def cmd_r1(a, cfg) -> int:
    import shutil
    from collections import Counter
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    import common
    import rlr_binding as rlr
    import rlr_tracks
    import step2lib as s2

    check_condition(a.ray_mult, a.lift_mm, a.workers)
    bad_thr = {k: os.environ.get(k) for k in sp.THREAD_VARS if os.environ.get(k) != "1"}
    if bad_thr:
        print(f"REFUSED: thread caps must be 1 in every render worker: {bad_thr}", file=sys.stderr)
        return 2
    r = cfg["r1"]
    if s2.sha256_file(sp.EXP / r["encoder_check_config"]) != r["encoder_check_config_sha256"]:
        raise SystemExit("REFUSED: the encoder check's config.yaml differs from config r1.encoder_check_config_sha256")
    ecfg = common.load_config(sp.EXP / r["encoder_check_config"])
    gcfg = ss.generator_config(ecfg)
    ov = noisy_overrides(stopc_r1.variant_overrides(gcfg["rlr"]["overrides"], r["variants"]["indirect_on"]), a.ray_mult)
    uids = stopc_r1.pick(cfg)[: int(load_noise_cfg(a.noise_config)["r1"]["n"])]
    run = Path(a.run)
    if run.exists():
        raise SystemExit(f"{run} exists; results are never overwritten")
    run.mkdir(parents=True)
    shutil.copyfile(Path(a.place_dir) / "scenes.jsonl", run / "scenes.jsonl")
    shutil.copyfile(Path(a.place_dir) / "placements.jsonl", run / "placements.jsonl")
    if s2.sha256_file(run / "scenes.jsonl") != r["scenes_jsonl_sha256"]:
        raise SystemExit("REFUSED: the uploaded scenes.jsonl differs from the committed one")
    scenes, placements = ss.check_placements(run / "scenes.jsonl", run / "placements.jsonl")
    hashes = {"library": s2.sha256_file(rlr_tracks.library_path(a.rlr_root)), "hrtf": s2.sha256_file(a.hrtf)}
    want = {"library": gcfg["pins"]["rlr_library_sha256"], "hrtf": gcfg["rlr"]["hrtf"]["sha256"]}
    if hashes != want:
        raise SystemExit(f"REFUSED: sha256 mismatch {hashes} against {want}")
    if rlr.struct_sizes() != rlr.EXPECTED_SIZES:
        raise SystemExit(f"REFUSED: ctypes struct sizes {rlr.struct_sizes()}")
    with rlr.RLRContext(rlr_tracks.lib(a.rlr_root), ov, log=lambda *x: None) as ctx:
        used = ctx.config_used
    base = int(stopc_r1.variant_overrides(gcfg["rlr"]["overrides"], r["variants"]["indirect_on"])["indirectRayCount"])
    if not bool(used["indirect"]) or int(used["indirectRayCount"]) != base * int(a.ray_mult):
        raise SystemExit(f"REFUSED: the library is given indirect {used['indirect']}, rays {used['indirectRayCount']}")
    pf = rlr_tracks.preflight(a.rlr_root, ov, a.hrtf, gcfg["rlr"]["preflight"], gcfg["rlr"]["direction_check"],
                              float(gcfg["rlr"]["sample_rate_hz"]))      # as stop C's R1 render, at this ray count
    (run / "preflight.json").write_text(json.dumps(pf, indent=2, default=float), encoding="utf-8")
    (run / "run_config.json").write_text(json.dumps({
        "argv": sys.argv, "variant": "indirect_on", "rlr_overrides": ov, "rlr_config_used": used, "uids": uids,
        "hashes": hashes, "workers": a.workers, "noise_condition": condition_record(a),
        "repo_commit": os.environ.get("REPO_COMMIT", "not set"),
        "thread_env": {k: os.environ.get(k) for k in sp.THREAD_VARS}}, indent=2, default=float), encoding="utf-8")
    (run / "noise_condition.json").write_text(json.dumps(condition_record(a), indent=1) + "\n", encoding="utf-8")
    if not pf["pass"]:
        print("[preflight] FAIL: nothing rendered", file=sys.stderr)
        return 3
    passing, _e, _x, _i = ss.load_clips(ecfg, gcfg, Path(a.clips_root))
    clips = {c.clip_id: c.signal for c in passing}
    resp = LiftedResponder(a.rlr_root, ov, a.hrtf, a.scenes_root, ss.material_config_path(gcfg, a.rlr_root, None),
                                gcfg["placement"]["los_end_margin_m"], lift_m=float(a.lift_mm) / 1000.0)
    settings = ss.render_settings(gcfg, ecfg)
    by_uid = {s["uid"]: s for s in scenes}
    want_scenes = [by_uid[u] for u in uids]
    want_scenes.sort(key=lambda s: (s["room"], s["uid"]))          # still_scenes.render_run's order ...
    want_scenes = ordered(want_scenes, a.reverse)                  # ... or its reverse
    jobs = [{"scene": s, "placement": placements[s["uid"]], "settings": settings, "out": str(run), "responder": resp,
             "clips": {x["clip_id"]: clips[x["clip_id"]] for x in s["sources"]}} for s in want_scenes]
    counts = Counter()
    t0 = time.perf_counter()
    with open(run / "render.jsonl", "a", encoding="utf-8") as fh, \
            ProcessPoolExecutor(max_workers=int(a.workers), mp_context=get_context("spawn")) as ex:
        futs = {ex.submit(ss.render_scene, j): j["scene"]["uid"] for j in jobs}
        for f in as_completed(futs):
            try:
                rec = f.result()
            except Exception as exc:  # noqa: BLE001  recorded
                rec = {"uid": futs[f], "status": "error", "problems": [repr(exc)]}
            counts[rec["status"]] += 1
            fh.write(json.dumps(rec, default=float) + "\n")
    res = {"attempted": len(jobs), **counts, "wall_s": time.perf_counter() - t0, "workers": int(a.workers),
           "order": [j["scene"]["uid"] for j in jobs]}
    with open(run / "render_runs.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(res) + "\n")
    print(f"[noise r1] {run.name}: {dict(counts)} in {res['wall_s']:.1f} s with {a.workers} workers")
    return 0 if counts.get("rendered", 0) == len(jobs) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--noise-config", type=Path, default=None, help="default: config-noise.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inputs")
    p.add_argument("--ids-cap", type=Path, required=True)
    p.add_argument("--poses-from", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    for name in ("paths", "r1"):
        p = sub.add_parser(name)
        p.add_argument("--workers", type=int, required=True)
        p.add_argument("--reverse", action="store_true")
        p.add_argument("--ray-mult", type=int, default=1)
        p.add_argument("--lift-mm", type=float, default=0.0)
        p.add_argument("--rlr-root", type=Path, required=True)
        p.add_argument("--hrtf", type=Path, required=True)
        p.add_argument("--scenes-root", type=Path, required=True)
        if name == "paths":
            p.add_argument("--poses-dir", type=Path, required=True)
            p.add_argument("--sound", type=Path, required=True)
            p.add_argument("--out", type=Path, required=True)
        else:
            p.add_argument("--place-dir", type=Path, required=True)
            p.add_argument("--clips-root", type=Path, required=True)
            p.add_argument("--run", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "inputs":
        print(f"[noise inputs] {write_inputs(load_noise_cfg(a.noise_config), a.ids_cap, a.poses_from, a.out_dir)}")
        return 0
    cfg = sp.load_cfg(a.config)
    return {"paths": cmd_paths, "r1": cmd_r1}[a.cmd](a, cfg)


if __name__ == "__main__":
    sys.exit(main())
