#!/usr/bin/env python3
"""Stop D, the audio and features part: the host check, the renders, the pre-rolled clips and windows, the gain and the
features (T1 and the two hand-crafted references), on the rented machine (PLAN.md section 6 "Stop D" and the amendment
"2026-12-05: stop D design"). Values: ../config-stopd.yaml. How to run: ../RUN-stopd.md. The reading: stopd_analyze.py.

  stopd_audio.py init-run RUN                                          the run folder's .gitignore (allow list)
  stopd_audio.py inputs --poses-from P --out-dir I                     Mac, before renting: id and scene lists, poses
  stopd_audio.py poses-check --run RUN --exported E --uploaded U       machine, after an export beyond stop C's 200 poses
  stopd_audio.py hostcheck --run RUN <render args>                     the first render step (amendment item 3)
  stopd_audio.py render --run RUN --draw main|draw2 <render args>      Step 2's render of the first_n ids, or the 12 lifted
  stopd_audio.py clips --run RUN --draw main|draw2 --sound W --workers N   pre-rolled clips, windows table, clip check
  stopd_audio.py gain --run RUN                                        S3-6 from the main draw's windows, then frozen
  stopd_audio.py features --run RUN --draw D --what e1|ref [...]       T1 or the references, binned (S3-5)
  <render args> = --poses-dir D --scenes-root S --rlr-root R --hrtf H --sound W --workers N

Reused, not copied: Step 2's render_audio.render_episode and load_source, step2lib.synthesize (through stop C's
stopc_paths.cmd_render, which adds the variant settings and the refusals); the noise test's lifted poses and settings
(stopc_noise.prepare_paths, noisy_step2_cfg); the encoder check's run_features.E1Runner (E1 at the pinned revision,
the T1 hook), features.make_input, ref_resample_16k and ref_frames. Ours: stopd_lib's windows, gain and bins (the same
rules as stop A's stopa_audio.py), the failure rule, the file layout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
EXPERIMENTS = EXP.parent
S2_SRC = EXPERIMENTS / "2026-11-26-step2-audio-check" / "src"
X_SRC = EXPERIMENTS / "2026-12-03-encoder-check" / "src"
for _p in (str(HERE),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import stopd_lib as lib  # noqa: E402

DRAWS = ("main", "draw2")

# The allow list of a stop D run folder (hear-lab STANDARDS "Results storage"); written by init-run as RUN/.gitignore.
RUN_GITIGNORE = """# Stop D run outputs (Step 3, config-stopd.yaml). Everything is ignored except the files listed below; folders are
# un-ignored so git can reach them. Written by src/stopd_audio.py init-run. Do not force-add anything.
*
!*/
!.gitignore
!manifest.sha256
!env/*.txt
!env/*.sha256
!host_check.json
!poses_check.json
!export/export_meta.json
!gain.json
!split.json
!summary.json
!render_failures_*.json
!paths/*/run_config.json
!paths/*/episode_records.jsonl
!paths/*/timing.json
!paths/*/preflight.json
!hostcheck/run_config.json
!hostcheck/episode_records.jsonl
!hostcheck/timing.json
!windows/*/clip_check.json
!windows/*/clips_meta.json
!features/*/*/features_meta.json
# NOT listed (local only): paths/*/episodes/ (per-step records, box-derived values), paths/*/clips/ and windows/*/clips/
# (rendered audio), windows/*/windows.jsonl (per-step values), features/*/*/*.npz (per-window features),
# predictions.jsonl, poses (export/poses/), logs.
"""


def load_cfg(path: Path | None = None) -> dict:
    import yaml
    p = Path(path) if path else EXP / "config-stopd.yaml"
    c = yaml.safe_load(p.read_text(encoding="utf-8"))
    c["_path"] = str(p)
    return c


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(p: Path, obj) -> None:
    p = Path(p)
    if p.exists():
        raise SystemExit(f"{p} exists; results are never overwritten")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, default=float) + "\n", encoding="utf-8")


def read_jsonl(p: Path) -> list:
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def scene_of(eid: str) -> str:
    return eid.rsplit("_", 1)[0]


def order_ids(cfg: dict) -> list:
    """Step 2's frozen order, checked against config-stopd.yaml (stopc_paths.load_step2's check, without Step 2's config)."""
    text = (EXP / cfg["step2"]["order_file"]).read_text(encoding="utf-8")
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != cfg["step2"]["order_sha256"]:
        raise SystemExit("REFUSED: Step 2 episode order sha256 differs from config-stopd.yaml")
    return [x for x in text.split() if x]


def draw_ids(cfg: dict, draw: str) -> list:
    order = order_ids(cfg)
    if draw == "main":
        return order[: int(cfg["episodes"]["first_n"])]
    if draw == "draw2":
        return order[: int(cfg["two_draw"]["ids_first_n"])]
    raise ValueError(draw)


# ----------------------------------------------------------------------------- init-run, inputs (Mac)
def cmd_init_run(a, cfg) -> int:
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    gi = run / ".gitignore"
    if gi.exists() and gi.read_text(encoding="utf-8") != RUN_GITIGNORE:
        raise SystemExit(f"{gi} exists and differs; not overwritten")
    gi.write_text(RUN_GITIGNORE, encoding="utf-8")
    print(f"[init-run] wrote {gi}")
    return 0


def cmd_inputs(a, cfg) -> int:
    """Mac, before renting: ids.txt (the first first_n ids), draw2_ids.txt (the first 12), hostcheck_ids.txt, scenes.txt
    (the scenes of the ids, first seen first), the pose files stop C's export holds (its first 200 ids) copied into
    OUT/poses/poses/, and export_n.txt: 0 when every id has a pose here, else first_n (the machine then exports the
    first first_n ids with Step 2's export_poses.py and checks the overlap against these files, poses-check)."""
    main, d2 = draw_ids(cfg, "main"), draw_ids(cfg, "draw2")
    if d2 != main[: len(d2)]:
        raise SystemExit("the two-draw ids are not the first ids of the main list")
    hc = cfg["host_check"]["episode"]
    if hc not in d2:
        raise SystemExit(f"the host-check episode {hc} is not among the two-draw ids")
    out = Path(a.out_dir)
    (out / "poses" / "poses").mkdir(parents=True, exist_ok=True)
    scenes = list(dict.fromkeys(scene_of(x) for x in main))
    for name, rows in (("ids.txt", main), ("draw2_ids.txt", d2), ("hostcheck_ids.txt", [hc]), ("scenes.txt", scenes)):
        p = out / name
        if p.exists():
            raise SystemExit(f"{p} exists; never overwritten")
        p.write_text("".join(f"{x}\n" for x in rows), encoding="utf-8")
    have = [x for x in main if (Path(a.poses_from) / f"{x}.json").exists()]
    if not set(d2) <= set(have):
        raise SystemExit("the two-draw episodes' poses are missing from --poses-from (the host check needs them)")
    for x in have:
        src, dst = Path(a.poses_from) / f"{x}.json", out / "poses" / "poses" / f"{x}.json"
        if dst.exists():
            raise SystemExit(f"{dst} exists; never overwritten")
        shutil.copyfile(src, dst)
    export_n = 0 if len(have) == len(main) else len(main)
    (out / "export_n.txt").write_text(f"{export_n}\n", encoding="utf-8")
    print(f"[inputs] {len(main)} ids, {len(d2)} two-draw ids, {len(scenes)} scenes, {len(have)} pose files -> {out}; "
          f"export on the machine: {export_n or 'none'}")
    return 0


POSE_FIELDS_IGNORED = ("render_s", "reset_s", "video")   # the export's own timings and its video's path on that machine


TRAVEL_ANGLES = {"frames": "heading_vs_travel_deg", "heading_gate": "max_angle_deg"}
TRAVEL_ANGLE_LIMIT_DEG = 1e-5


def travel_angle_gap(field: str, a, b) -> float:
    rows = [x if isinstance(x, list) else [x] for x in (a, b)]
    if type(a) is not type(b) or not all(isinstance(r, dict) for x in rows for r in x):
        return math.inf
    name = TRAVEL_ANGLES[field]
    rest = [[{k: v for k, v in r.items() if k != name} for r in x] for x in rows]
    if rest[0] != rest[1] or any((name in r) != (name in s) for r, s in zip(*rows)):
        return math.inf
    largest = 0.0
    for r, s in zip(*rows):
        x, y = r.get(name), s.get(name)
        if x == y:
            continue
        if not all(type(v) in (int, float) and math.isfinite(v) for v in (x, y)):
            return math.inf
        largest = max(largest, abs(x - y))
    return largest


def compare_pose_files(a: dict, b: dict, ignored=POSE_FIELDS_IGNORED) -> dict:
    """One exported pose file against stop C's: the key sets must be identical, and every field other than the ignored
    ones must be equal exactly, but for the angle between heading and travel (TRAVEL_ANGLES: per frame, and its largest
    in heading_gate), a diagnostic computed from the poses, which may differ by TRAVEL_ANGLE_LIMIT_DEG (side-data-v1,
    2026-12-27: at most 1.2e-6 degrees on another CPU, every pose equal). The ignored fields are the export's own
    seconds spent (render_s, reset_s) and its video's path (video), which differ on every machine (stopd-v1, 2026-12-06:
    all 200 overlapping files differed in these three fields and in nothing else)."""
    if set(a) != set(b):
        return {"ok": False, "key_sets_differ": sorted(set(a) ^ set(b)), "fields_differ": []}
    d = sorted(k for k in a if a[k] != b[k])
    gaps = {k: travel_angle_gap(k, a[k], b[k]) for k in d if k in TRAVEL_ANGLES}
    near = {k: g for k, g in gaps.items() if g <= TRAVEL_ANGLE_LIMIT_DEG}
    bad = [k for k in d if k not in ignored and k not in near]
    return {"ok": not bad, "key_sets_differ": [], "fields_differ": bad, "ignored_differ": [k for k in d if k in ignored], "travel_angle_gaps_deg": near}


def cmd_poses_check(a, cfg) -> int:
    """Machine, after the export (only when export_n > 0): every id of the main draw has an exported pose file, and every
    id with an uploaded pose (stop C's export, which the noise test rendered from and which reproduced Step 2's clips)
    has an exported one with the same key set and the same value in every field except render_s, reset_s and video, and
    but for the last digits of the angle between heading and travel (compare_pose_files; the first version compared whole files by sha256 and failed on those three fields only,
    stopd-v1). Exit 5 on any other difference (RUN-stopd.md stops the run: EXPORT_MISMATCH)."""
    from collections import Counter
    run = Path(a.run)
    ids = draw_ids(cfg, "main")
    exp, up = Path(a.exported) / "poses", Path(a.uploaded) / "poses"
    missing = [x for x in ids if not (exp / f"{x}.json").exists()]
    over = [x for x in ids if (up / f"{x}.json").exists() and (exp / f"{x}.json").exists()]
    differ, per_field = {}, Counter()
    for x in over:
        r = compare_pose_files(json.loads((exp / f"{x}.json").read_text(encoding="utf-8")),
                               json.loads((up / f"{x}.json").read_text(encoding="utf-8")))
        per_field.update(r["fields_differ"] + r.get("ignored_differ", []) + list(r.get("travel_angle_gaps_deg", {})))
        if not r["ok"]:
            differ[x] = {k: r[k] for k in ("key_sets_differ", "fields_differ")}
    res = {"check": "field_by_field", "n_ids": len(ids), "missing_exported": missing, "n_compared": len(over),
           "ignored_fields": list(POSE_FIELDS_IGNORED), "travel_angle_limit_deg": TRAVEL_ANGLE_LIMIT_DEG, "files_differing_per_field": dict(per_field), "differ": differ,
           "passed": not missing and not differ}
    write_json(run / "poses_check.json", res)
    print(f"[poses check] {len(ids)} ids; missing {len(missing)}; compared {len(over)} with stop C's export field by field "
          f"(ignored {', '.join(POSE_FIELDS_IGNORED)}), {len(differ)} differ")
    return 0 if res["passed"] else 5


# ----------------------------------------------------------------------------- renders (machine, step2audio)
def render_ns(a, ids_file: Path, out: Path, poses_dir: Path) -> argparse.Namespace:
    return argparse.Namespace(variant="indirect_on", ids_file=ids_file, poses_dir=poses_dir, scenes_root=a.scenes_root,
                              rlr_root=a.rlr_root, hrtf=a.hrtf, sound=a.sound, workers=a.workers, out=out)


def cmd_hostcheck(a, cfg) -> int:
    """Amendment item 3: render the reference episode with the run's settings and compare the sha256 of its
    _two_ear.wav with the reference. Exit 4 on a mismatch (RUN-stopd.md then stops the run and writes the marker)."""
    import stopc_paths as sp
    run = Path(a.run)
    eid = cfg["host_check"]["episode"]
    ids_file = run / "hostcheck_ids.txt"
    if ids_file.exists():
        raise SystemExit(f"{ids_file} exists; the host check runs once per run folder")
    ids_file.write_text(eid + "\n", encoding="utf-8")
    rc = sp.cmd_render(render_ns(a, ids_file, run / "hostcheck", Path(a.poses_dir)), cfg)
    wav = run / "hostcheck" / "clips" / f"{eid}_two_ear.wav"
    found = sha256_file(wav) if (rc == 0 and wav.exists()) else None
    res = lib.host_check(found, cfg["host_check"]["two_ear_sha256"])
    res.update({"episode": eid, "render_exit": rc, "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    if found is None:
        res["text"] = "the host-check render did not produce the clip (a failure, not a mismatch): the run stops"
    write_json(run / "host_check.json", res)
    print(f"[host check] {res['text']} (found {found}, reference {res['reference']})")
    if found is None:
        return 1
    return 0 if res["passed"] else 4


def _render_draw2(a, cfg, ids_file: Path, out: Path) -> int:
    """The noise test's second draw: the listener lift_mm higher at every step (stopc_noise.prepare_paths and
    noisy_step2_cfg, ray count unchanged), through stop C's cmd_render with this config (so the responses are kept)."""
    import stopc_noise as nz
    import stopc_paths as sp
    lift_m = float(cfg["two_draw"]["lift_mm"]) / 1000.0
    ids = [x for x in ids_file.read_text(encoding="utf-8").split() if x]
    ids_file2, poses_dir = nz.prepare_paths(out, ids, False, Path(a.poses_dir), lift_m)
    orig, seen = sp.variant_cfg, {}

    def variant_cfg(s2cfg, variant):
        v = orig(s2cfg, variant)
        seen["rays"] = int(v["rlr"]["overrides"]["indirectRayCount"])
        return nz.noisy_step2_cfg(v, 1, lift_m)

    sp.variant_cfg = variant_cfg
    try:
        rc = sp.cmd_render(render_ns(a, ids_file2, out, poses_dir), cfg)
    finally:
        sp.variant_cfg = orig
    if "rays" not in seen:
        raise SystemExit("STOP: stop C's render never read its settings through variant_cfg")
    if out.exists():
        (out / "draw_condition.json").write_text(json.dumps({"lift_mm": cfg["two_draw"]["lift_mm"], "ray_mult": 1,
                                                             "indirectRayCount": seen["rays"]}) + "\n", encoding="utf-8")
    return rc


def cmd_render(a, cfg) -> int:
    import stopc_paths as sp
    run = Path(a.run)
    if a.draw not in DRAWS:
        raise SystemExit(f"--draw must be one of {DRAWS}")
    if not (run / "host_check.json").exists() or not json.loads((run / "host_check.json").read_text())["passed"]:
        raise SystemExit("REFUSED: no passing host check in this run folder (amendment item 3)")
    ids = draw_ids(cfg, a.draw)
    ids_file = run / f"{a.draw}_ids.txt"
    if ids_file.exists():
        raise SystemExit(f"{ids_file} exists")
    ids_file.write_text("".join(f"{x}\n" for x in ids), encoding="utf-8")
    out = run / "paths" / a.draw
    if a.draw == "main":
        rc = sp.cmd_render(render_ns(a, ids_file, out, Path(a.poses_dir)), cfg)
    else:
        rc = _render_draw2(a, cfg, ids_file, out)
    if rc not in (0, 1):
        return rc
    failed = json.loads((out / "timing.json").read_text(encoding="utf-8"))["failed"]
    pol = lib.allowed_failures(failed, cfg["episodes"]["allowed_failure_text"])
    write_json(run / f"render_failures_{a.draw}.json", pol)
    print(f"[render {a.draw}] left out (ear clipping): {sorted(pol['left_out'])}; other failures: {sorted(pol['other'])}")
    return 0 if pol["ok"] else 1


# ----------------------------------------------------------------------------- pre-rolled clips and windows
def episode_clip(job: dict) -> dict:
    """One episode in a worker: the pre-rolled clip (Step 2's synthesize with the start pose's response before step 0),
    the window table rows (one per kept frame, with the step's record and the window's two-ear level before the gain),
    the check against Step 2's saved clip when it exists, then the responses deleted."""
    import numpy as np
    sys.path.insert(0, str(S2_SRC))
    import step2lib as s2
    eid, rdir, cfgA = job["episode_id"], Path(job["render_dir"]), job["audio"]
    edir = rdir / "episodes" / eid
    ep = json.loads((edir / "episode.json").read_text(encoding="utf-8"))
    steps = read_jsonl(edir / "steps.jsonl")
    padded = np.load(edir / "brirs.npy")
    lens = np.load(edir / "brir_lengths.npy")
    irs = [padded[i, :, : int(lens[i])].astype(np.float64) for i in range(len(lens))]
    if len(irs) != len(steps):
        raise RuntimeError(f"{eid}: {len(irs)} responses, {len(steps)} steps")
    sr, fps = int(job["sr"]), float(cfgA["video_fps"])
    N = int(ep["step_samples"])
    if N != int(round(sr / fps)):
        raise RuntimeError(f"{eid}: step of {N} samples, expected {sr / fps}")
    P = lib.preroll_steps(float(cfgA["window_s"]), fps)
    source = np.load(job["source_npy"])
    clip = s2.synthesize(source, lib.preroll_irs(irs, P), N, lib.preroll_offset(int(ep["start_offset_samples"]), P, N),
                         int(job["crossfade"]))
    check = None
    wav = rdir / "clips" / f"{eid}_two_ear.wav"
    if wav.exists():
        from scipy.io import wavfile
        _sr, saved = wavfile.read(str(wav))
        mine = (clip[:, P * N:] * 10.0 ** (float(job["clips_gain_db"]) / 20.0)).T.astype(np.float32)
        d = float(np.max(np.abs(mine.astype(np.float64) - saved.astype(np.float64)))) if mine.shape == saved.shape else None
        peak = float(np.max(np.abs(saved))) if saved.size else 0.0
        check = {"episode_id": eid, "shape_equal": mine.shape == saved.shape, "max_abs_diff": d, "peak": peak,
                 "bit_identical": bool(mine.shape == saved.shape and np.array_equal(mine, saved)),
                 "within_tol": bool(d is not None and d <= float(cfgA["clip_check_rel_tol"]) * max(peak, 1e-30))}
    n = lib.window_samples(float(cfgA["window_s"]), sr)
    kept = lib.kept_frames(len(steps), int(cfgA["source_frame_stride"]))
    enclosed = len(ep.get("source_inside_other_boxes") or []) > 0
    rows = []
    for k, fr in enumerate(kept):
        end = lib.window_end_sample(fr, P, N, cfgA["window_end"])
        w = lib.cut_window(clip, end, n)
        s = steps[fr]
        if int(s["step"]) != fr:
            raise RuntimeError(f"{eid}: steps.jsonl row {fr} is step {s['step']}")
        rows.append({"draw": job["draw"], "episode_id": eid, "scene": scene_of(eid), "k": k, "frame": fr,
                     "window_end_sample": end, "level_dbfs": lib.rms_both_dbfs(w), "enclosed": enclosed,
                     **{f: s[f] for f in ("los", "lateral_deg", "azimuth_deg", "true_side", "cue_side", "itd_ms",
                                          "distance_m")}})
    out = Path(job["out_dir"]) / f"{eid}.npy"
    np.save(out, clip.astype(np.float32))
    (edir / "brirs.npy").unlink()
    return {"episode_id": eid, "rows": rows, "check": check, "preroll_steps": P, "step_samples": N,
            "clip_samples": int(clip.shape[1]), "n_kept": len(kept)}


def cmd_clips(a, cfg) -> int:
    import numpy as np
    import yaml
    sys.path.insert(0, str(S2_SRC))
    import render_audio as ra
    run = Path(a.run)
    rdir = run / "paths" / a.draw
    wdir = run / "windows" / a.draw
    if wdir.exists():
        raise SystemExit(f"{wdir} exists; results are never overwritten")
    (wdir / "clips").mkdir(parents=True)
    s2cfg = yaml.safe_load((EXP / cfg["step2"]["config"]).read_text(encoding="utf-8"))
    sr = int(s2cfg["rlr"]["sample_rate_hz"])
    source, _ = ra.load_source(Path(a.sound), sr, float(s2cfg["sound"]["loudness"]["target_dbfs"]))
    np.save(wdir / "source.npy", source)
    ids = [r["episode_id"] for r in read_jsonl(rdir / "episode_records.jsonl")]
    jobs = [{"episode_id": e, "render_dir": str(rdir), "audio": cfg["audio"], "sr": sr, "draw": a.draw,
             "source_npy": str(wdir / "source.npy"), "crossfade": int(round(float(s2cfg["clips"]["crossfade_s"]) * sr)),
             "clips_gain_db": float(s2cfg["clips"]["gain_db"]), "out_dir": str(wdir / "clips")} for e in ids]
    t0 = time.perf_counter()
    res, failed = {}, {}
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=get_context("spawn")) as ex:
        futs = {ex.submit(episode_clip, j): j["episode_id"] for j in jobs}
        for f in as_completed(futs):
            try:
                res[futs[f]] = f.result()
            except Exception as exc:  # noqa: BLE001 - any failure fails the command
                failed[futs[f]] = repr(exc)
                print(f"[clips] {futs[f]}: FAILED {exc!r}", flush=True)
    with open(wdir / "windows.jsonl", "w", encoding="utf-8") as fh:
        for e in ids:
            for r in res.get(e, {}).get("rows", []):
                fh.write(json.dumps(r, default=float) + "\n")
    checks = [res[e]["check"] for e in ids if e in res and res[e]["check"] is not None]
    write_json(wdir / "clip_check.json", {"n_checked": len(checks), "all_within_tol": all(c["within_tol"] for c in checks),
                                          "n_bit_identical": sum(c["bit_identical"] for c in checks), "checks": checks})
    write_json(wdir / "clips_meta.json", {
        "draw": a.draw, "n_episodes": len(res), "failed": failed, "wall_s": time.perf_counter() - t0, "workers": a.workers,
        "n_windows": sum(r["n_kept"] for r in res.values()), "audio": cfg["audio"],
        "per_episode": {e: {k: res[e][k] for k in ("preroll_steps", "step_samples", "clip_samples", "n_kept")} for e in ids if e in res}})
    bad = [c["episode_id"] for c in checks if not c["within_tol"]]
    print(f"[clips {a.draw}] {len(res)} episodes, {sum(r['n_kept'] for r in res.values())} windows, "
          f"{len(checks)} checked against Step 2's clip ({len(checks) - len(bad)} within tolerance), {len(failed)} failed")
    return 0 if not failed and not bad else 1


def cmd_gain(a, cfg) -> int:
    run = Path(a.run)
    rows = read_jsonl(run / "windows" / "main" / "windows.jsonl")
    g = lib.fixed_gain_db([r["level_dbfs"] for r in rows], float(cfg["audio"]["gain"]["target_dbfs"]),
                          float(cfg["audio"]["gain"]["percentile"]))
    g.update({"from": "windows/main/windows.jsonl", "rule": "S3-6: 99th percentile of the windows' two-ear RMS at -20 dBFS",
              "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    write_json(run / "gain.json", g)
    print(f"[gain] {g['n_windows']} windows; 99th percentile {g['level_at_percentile_dbfs']:.2f} dBFS; gain {g['gain_db']:+.2f} dB (frozen)")
    return 0


# ----------------------------------------------------------------------------- features (machine, midasheng)
def heard(clip, episode_id: str, cfgA: dict):
    """The clip as the model hears it: with the episode's hiss where the audio settings name its level (ear_noise_dbfs), else as saved."""
    if cfgA.get("ear_noise_dbfs") is None:
        return clip
    import ear_noise
    return ear_noise.with_hiss(clip, episode_id, float(cfgA["ear_noise_dbfs"]))


def episode_windows(clip, rows, cfgA, sr):
    import numpy as np
    n = lib.window_samples(float(cfgA["window_s"]), sr)
    return [lib.cut_window(clip, int(r["window_end_sample"]), n).astype(np.float32) for r in rows]


def ref_episode(job: dict) -> dict:
    """The two references of one episode for every input, binned (one worker; thread caps 1)."""
    import numpy as np
    sys.path.insert(0, str(X_SRC))
    import features as F
    clip = heard(np.load(job["clip"]), job["episode_id"], job["audio"])
    wins = episode_windows(clip, job["rows"], job["audio"], job["sr"])
    g = 10.0 ** (job["gain_db"] / 20.0)
    r = job["ref"]
    fpb = int(round(float(job["ref_rate_hz"]) * float(job["audio"]["bin_s"])))
    out = {}
    for inp in job["inputs"]:
        acc = {"ild_ipd": [], "ild": []}
        for w in wins:
            x = F.make_input(w * g, inp)
            fr = F.ref_frames(F.ref_resample_16k(x, job["sr"], int(r["sample_rate_hz"])), int(r["n_fft"]), int(r["hop"]),
                              int(r["n_mels"]), int(r["sample_rate_hz"]))
            for t in acc:
                acc[t].append(lib.bin_frames(fr[t], int(job["audio"]["n_bins"]), fpb))
        for t in acc:
            out[f"{t}__{inp}"] = np.stack(acc[t]).astype(np.float32)
    np.savez(job["out"], **out)
    return {"episode_id": job["episode_id"], "n": len(wins), "frames_per_bin": fpb}


def cmd_features(a, cfg) -> int:
    import numpy as np
    run = Path(a.run)
    gain = json.loads((run / "gain.json").read_text(encoding="utf-8"))
    rows = read_jsonl(run / "windows" / a.draw / "windows.jsonl")
    by_ep = {}
    for r in rows:
        by_ep.setdefault(r["episode_id"], []).append(r)
    inputs = list(cfg["features"]["inputs"] if a.draw == "main" else cfg["two_draw"]["inputs"])
    odir = run / "features" / a.draw / a.what
    if odir.exists():
        raise SystemExit(f"{odir} exists; results are never overwritten")
    odir.mkdir(parents=True)
    sr = 44100
    cfgA = cfg["audio"]
    sys.path.insert(0, str(X_SRC))
    import yaml
    xcfg_p = EXP / cfg["features"]["encoder_check_config"]
    if sha256_file(xcfg_p) != cfg["features"]["encoder_check_config_sha256"]:
        raise SystemExit("REFUSED: the encoder check's config.yaml sha256 differs from config-stopd.yaml")
    xcfg = yaml.safe_load(xcfg_p.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    meta = {"draw": a.draw, "what": a.what, "inputs": inputs, "gain_db": gain["gain_db"], "n_episodes": len(by_ep),
            "n_windows": len(rows), "ear_noise_dbfs": cfgA.get("ear_noise_dbfs"), "argv": sys.argv, "repo_commit": os.environ.get("REPO_COMMIT", "not set")}
    if a.what == "ref":
        jobs = [{"episode_id": e, "clip": str(run / "windows" / a.draw / "clips" / f"{e}.npy"), "rows": rs, "audio": cfgA,
                 "sr": sr, "gain_db": float(gain["gain_db"]), "ref": xcfg["encoders"]["ref"], "inputs": inputs,
                 "ref_rate_hz": float(cfg["features"]["ref_rate_hz"]), "out": str(odir / f"{e}.npz")} for e, rs in by_ep.items()]
        failed = {}
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=get_context("spawn")) as ex:
            futs = {ex.submit(ref_episode, j): j["episode_id"] for j in jobs}
            for f in as_completed(futs):
                try:
                    f.result()
                except Exception as exc:  # noqa: BLE001
                    failed[futs[f]] = repr(exc)
                    print(f"[ref] {futs[f]}: FAILED {exc!r}", flush=True)
        meta.update({"failed": failed, "workers": a.workers, "ref": xcfg["encoders"]["ref"]})
    elif a.what == "e1":
        import torch
        import features as F
        import run_features as rf
        device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
        runner = rf.E1Runner(xcfg, Path(a.e1_model_dir), device)
        t_loaded = time.perf_counter()
        g = 10.0 ** (float(gain["gain_db"]) / 20.0)
        nb, bs, nt1 = int(cfgA["n_bins"]), int(cfg["features"]["e1_batch"]), int(cfgA["t1_frames"])
        fpb = int(round(nt1 / float(cfgA["window_s"]) * float(cfgA["bin_s"])))
        failed = {}
        with torch.inference_mode():
            for e, rs in by_ep.items():
                clip = heard(np.load(run / "windows" / a.draw / "clips" / f"{e}.npy"), e, cfgA)
                wins = episode_windows(clip, rs, cfgA, sr)
                out = {}
                for inp in inputs:
                    xs = [F.make_input(w * g, inp) for w in wins]
                    toks = []
                    for i in range(0, len(xs), bs):
                        for o in runner.run(xs[i: i + bs], sr):
                            if o["t1"].shape[0] != nt1:
                                raise RuntimeError(f"{e}: T1 has {o['t1'].shape[0]} frames, config says {nt1}")
                            toks.append(lib.bin_frames(o["t1"], nb, fpb))
                    out[f"t1__{inp}"] = np.stack(toks).astype(np.float32)
                np.savez(odir / f"{e}.npz", **out)
                print(f"[e1 {a.draw}] {e}: {len(wins)} windows x {len(inputs)} inputs", flush=True)
        meta.update({"failed": failed, "device": str(device), "e1": runner.meta(), "frames_per_bin": fpb,
                     "gpu": torch.cuda.get_device_name(0) if str(device).startswith("cuda") else None})
    else:
        raise SystemExit("--what must be e1 or ref")
    wall = time.perf_counter() - t0
    meta["timing_s"] = {"wall": wall, "per_window_input": wall / max(1, len(rows) * len(inputs))}
    if a.what == "e1":
        meta["timing_s"]["per_window_input_loaded"] = (time.perf_counter() - t_loaded) / max(1, len(rows) * len(inputs))
    write_json(odir / "features_meta.json", meta)
    print(f"[features {a.draw} {a.what}] {len(rows)} windows x {len(inputs)} inputs in {wall:.0f} s; failed {len(meta['failed'])}")
    return 0 if not meta["failed"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init-run")
    p.add_argument("run", type=Path)
    p = sub.add_parser("inputs")
    p.add_argument("--poses-from", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)

    def render_args(p):
        p.add_argument("--run", type=Path, required=True)
        for k in ("--poses-dir", "--scenes-root", "--rlr-root", "--hrtf", "--sound"):
            p.add_argument(k, type=Path, required=True)
        p.add_argument("--workers", type=int, required=True)

    p = sub.add_parser("poses-check")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--exported", type=Path, required=True)
    p.add_argument("--uploaded", type=Path, required=True)
    p = sub.add_parser("hostcheck")
    render_args(p)
    p = sub.add_parser("render")
    render_args(p)
    p.add_argument("--draw", required=True, choices=DRAWS)
    p = sub.add_parser("clips")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--draw", required=True, choices=DRAWS)
    p.add_argument("--sound", type=Path, required=True)
    p.add_argument("--workers", type=int, required=True)
    p = sub.add_parser("gain")
    p.add_argument("--run", type=Path, required=True)
    p = sub.add_parser("features")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--draw", required=True, choices=DRAWS)
    p.add_argument("--what", required=True, choices=("e1", "ref"))
    p.add_argument("--e1-model-dir", type=Path, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    cfg = load_cfg(a.config)
    return {"init-run": cmd_init_run, "inputs": cmd_inputs, "poses-check": cmd_poses_check, "hostcheck": cmd_hostcheck, "render": cmd_render,
            "clips": cmd_clips, "gain": cmd_gain, "features": cmd_features}[a.cmd](a, cfg)


if __name__ == "__main__":
    sys.exit(main())
