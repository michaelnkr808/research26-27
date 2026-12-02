#!/usr/bin/env python3
"""Scene generator: the three test scenarios and their controls (item 3 of the baseline evaluation plan). Design:
../PLAN.md. Parameters: ../config.yaml. Clips: ../clips.yaml. Runs on a rented Linux x64 machine (RLR ships Linux
binaries only); --place-only runs anywhere the scene files are (no RLR).

Per pair (one scenario, one scene, one listener pose; a hard variant and its control):
  1. place: the pair's paths and layout in the listener's frame (scenelib.design_pair), then seeded rejection sampling
     of the listener pose in the scene until every position is in free space and, at every step, in line of sight of
     the ears (numpy test on the same mesh the engine gets). A scene with no valid pose in max_tries is skipped and
     the next scene in scene_order.txt is used.
  2. clips: chosen per the scenario's rule from clips.yaml; a variant the clip list cannot satisfy is not rendered,
     and the reason is recorded. Nothing is synthesised.
  3. render (RLR): one context per track, one impulse response per position; the engine's own line of sight
     (RLRA_TraceRayAnyHit) recorded per position. A pair fails if a response is all zero or the engine sees an
     obstruction the numpy test did not.
  4. mix: each source's gated, looped clip through its per-step responses with Step 2's 0.05 s crossfade; sources
     summed; two-ear clip and one-channel clip (mean of left and right). Ground truth per scene.

Outputs under --out (results/<run>/ when copied back). Committed (allow list in results/.gitignore):
run_config.json, preflight.json, pairs.jsonl, scenes.jsonl, timing.json, ground_truth/*.json, tracks/*.json.
Local only (InteriorGS-derived): clips/, local/ (placements in scene coordinates, impulse responses), topdown/,
generate.log.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import scenelib as sl  # noqa: E402
import step2lib as s2  # noqa: E402  (path set by scenelib)

COMMITTED = ("run_config.json", "preflight.json", "pairs.jsonl", "scenes.jsonl", "timing.json")


# ----------------------------------------------------------------------------- config and inputs
def confirmed_date(v) -> bool:
    """True only for a real calendar date written YYYY-MM-DD (a string, or a date YAML already parsed)."""
    import datetime
    import re
    if isinstance(v, datetime.date) and not isinstance(v, datetime.datetime):
        return True
    if not isinstance(v, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
        return False
    try:
        datetime.date.fromisoformat(v)
    except ValueError:
        return False
    return True


def refusals(cfg: dict) -> list:
    """Reasons to refuse a run: any value still 'pending' (or 'pending_*'), or proposals_confirmed_by_lead not a real
    YYYY-MM-DD date (blank, a typo, a word, an impossible date all refuse)."""
    out = []
    if not confirmed_date(cfg.get("proposals_confirmed_by_lead")):
        out.append(f"proposals_confirmed_by_lead is {cfg.get('proposals_confirmed_by_lead')!r}, not a YYYY-MM-DD date "
                   "(the date of the lead's OK on the PROPOSED values)")

    def walk(d, prefix=""):
        for k, v in d.items():
            if isinstance(v, dict):
                walk(v, f"{prefix}{k}.")
            elif isinstance(v, str) and (v == "pending" or v.startswith("pending_")):
                out.append(f"{prefix}{k} is {v!r}")
    walk(cfg)
    return out


def load_clips(clip_list: Path, clips_root: Path, sr: int, target_dbfs: float, purpose: str) -> tuple:
    """The clip list with each file's sha256 checked, converted to mono at sr and RMS-normalised (Step 2's rule).
    Returns (clips, info, problems)."""
    import yaml
    from math import gcd
    from scipy.io import wavfile
    from scipy.signal import resample_poly

    entries = yaml.safe_load(clip_list.read_text(encoding="utf-8"))["clips"]
    clips, info, problems = [], [], []
    seen = set()
    for e in entries:
        for k in ("id", "class", "path", "sha256", "licence", "source", "use"):
            if not e.get(k):
                problems.append(f"clip {e.get('id')!r}: missing {k}")
        if e["id"] in seen:
            problems.append(f"clip {e['id']!r}: duplicate id")
        seen.add(e["id"])
        if e["use"] not in ("listening_only", "scored"):
            problems.append(f"clip {e['id']!r}: use must be listening_only or scored")
        if purpose == "scored" and e["use"] != "scored":
            problems.append(f"clip {e['id']!r} is {e['use']}; a scored run may not use it")
        p = clips_root / e["path"]
        if not p.is_file():
            problems.append(f"clip {e['id']!r}: file {e['path']} not found under --clips-root")
            continue
        h = sl.sha256_file(p)
        if h != e["sha256"]:
            problems.append(f"clip {e['id']!r}: sha256 {h} differs from the list")
            continue
        native_sr, data = wavfile.read(str(p))
        x = s2.to_float_mono(data)
        if native_sr != sr:
            g = gcd(int(native_sr), int(sr))
            x = resample_poly(x, sr // g, native_sr // g)
        x, gain = s2.normalise_rms(x, target_dbfs)
        lq = sl.longest_quiet_stretch_s(x, sr)
        clips.append(sl.Clip(e["id"], e["class"], e["licence"], e["use"], x, longest_quiet_s=lq))
        info.append({"id": e["id"], "class": e["class"], "licence": e["licence"], "use": e["use"], "sha256": h,
                     "native_rate_hz": int(native_sr), "samples": int(len(x)), "gain": gain,
                     "peak_abs": float(np.abs(x).max()),
                     "share_of_10ms_frames_below_minus40db": quiet_share(x, sr),
                     "longest_quiet_stretch_s": lq})
    return clips, info, problems


def quiet_share(x: np.ndarray, sr: int) -> float:
    """Share of 10 ms frames whose RMS is more than 40 dB below the loudest frame: the clip's own quiet parts, which
    are not gaps in the ground truth (a source 'sounds' while its gate is open)."""
    fr = max(1, int(0.01 * sr))
    n = len(x) // fr
    if n == 0:
        return 0.0
    e = np.sqrt(np.mean(np.asarray(x[: n * fr]).reshape(n, fr) ** 2, axis=1))
    return float(np.mean(e < e.max() * 10 ** (-40 / 20)))


def set_aside(out: Path, uid: str, attempt: int) -> list:
    """Per-scenario walk: every file a failed attempt of a pair left (track record, local placements and responses,
    top-down picture, and any clip or ground-truth file of its scenes) gets the attempt number, <pair>-try<N>, so the
    retry in the next scene overwrites nothing. Returns the new paths."""
    out = Path(out)
    paths = [out / "tracks" / f"{uid}.json", out / "local" / uid, out / "topdown" / f"{uid}.png"]
    for v in sl.VARIANTS:
        paths += [out / "clips" / f"{uid}-{v}_two_ear.wav", out / "clips" / f"{uid}-{v}_one_channel.wav",
                  out / "ground_truth" / f"{uid}-{v}.json"]
    moves = [(p, p.with_name(p.name.replace(uid, f"{uid}-try{attempt}", 1))) for p in paths if p.exists()]
    clash = [str(q) for _p, q in moves if q.exists()]
    if clash:                                   # checked for every target first: nothing is renamed on a clash
        raise FileExistsError(f"{clash} exist; results are never overwritten")
    for p, q in moves:
        p.rename(q)
    return [q for _p, q in moves]


# ----------------------------------------------------------------------------- scene walk
SCENE_WALKS = ("shared", "per_scenario")


class ScenarioWalk:
    """One scenario's own walk down the frozen order (batch.scene_walk: per_scenario, added 2026-12-01 for the scored
    run, PLAN amendment of that date).
    - Before placement, prepare(scenario, pair_index) draws the pair index's clips and checks audibility (both depend
      on seed, scenario and pair index only). If it fails, the index is recorded and skipped, the index advances and no
      scene is used up.
    - A prepared index is placed in the next scenes of the order; a scene with no pose is skipped (no index used).
    - A pair that fails the generator's own checks after placement or render (retry()) keeps its index and its clips
      and is placed again in the next scene.
    The walk stops at n_wanted good pairs or when the order ends (exhausted), or after max_indices pair indices."""

    def __init__(self, scenario: str, order, n_wanted: int, max_indices: int):
        self.scenario, self.order, self.n_wanted, self.max_indices = scenario, list(order), int(n_wanted), int(max_indices)
        self.cursor = self.next_index = self.good = 0
        self.pending, self.index_skips, self.retries = [], [], []
        self.exhausted, self.index_cap_hit, self.skipped_tail, self.unplaced = False, False, [], None

    def fill(self, prepare, try_place, on_pair, say=print) -> None:
        while self.good < self.n_wanted:
            if self.pending:
                pidx, prep = self.pending.pop(0)
            else:
                if self.next_index >= self.max_indices:
                    self.index_cap_hit = True
                    say(f"[place] {self.scenario}: {self.max_indices} pair indices used; stopping with {self.good} pairs")
                    return
                pidx = self.next_index
                self.next_index += 1
                prep = prepare(self.scenario, pidx)
                if not prep["ok"]:
                    self.index_skips.append({"pair_index": pidx, "reason": prep["reason"]})
                    say(f"[prepare] {self.scenario}-{pidx:02d}: skipped ({prep['reason']})")
                    continue
            skipped = []
            while True:
                if self.cursor >= len(self.order):
                    self.exhausted, self.skipped_tail, self.unplaced = True, skipped, pidx
                    say(f"[place] {self.scenario}: scene order exhausted with {self.good} of {self.n_wanted} pairs")
                    return
                scene_id = self.order[self.cursor]
                self.cursor += 1
                pr = try_place(self.scenario, pidx, scene_id)
                if pr["placement"] is not None:
                    break
                skipped.append({"scene_id": scene_id, "place_s": pr["place_s"], **({"reason": pr["skip_reason"]} if "skip_reason" in pr else {})})
                say(f"[place] {self.scenario}-{pidx:02d}: " + (pr.get("skip_reason") or "no valid listener pose") + f" in {scene_id}; next scene")
            on_pair(self.scenario, pidx, f"{self.scenario}-{pidx:02d}", scene_id, pr, skipped, prep)
            self.good += 1

    def retry(self, pidx: int, prep: dict, reason: str) -> None:
        self.good -= 1
        self.retries.append({"pair_index": pidx, "reason": reason})
        self.pending.append((pidx, prep))

    def summary(self) -> dict:
        return {"pairs_wanted": self.n_wanted, "pairs_good": self.good, "pair_indices_used": self.next_index,
                "index_skips": self.index_skips, "retries_in_next_scene": self.retries,
                "order_exhausted": self.exhausted, "index_cap_hit": self.index_cap_hit, "scenes_tried": self.cursor,
                "skipped_after_last_pair": self.skipped_tail, "unplaced_pair_index": self.unplaced}


def walk_pairs(cfg: dict, order, try_place, on_pair, say=print, prepare=None) -> dict:
    """Pairs take scenes from the frozen order; a scene where try_place finds no pose is skipped and the next is tried.
    batch.scene_walk (absent = "shared"):
      shared       the listening batch: one walk for all scenarios in the order (a), (b), (c), one scene per pair;
                   running out of scenes raises "scene order exhausted"; on_pair's return value is ignored.
      per_scenario added 2026-12-01 for the scored run: each scenario walks the order from its start on its own
                   (ScenarioWalk, with prepare(scenario, pair_index) -> {"ok", "reason", ...} before placement); a
                   scenario that runs out of scenes stops with what it has.
    try_place(scenario, pair_index, scene_id) -> dict with "placement" (None = no pose) and "place_s";
    on_pair(scenario, pair_index, pair_uid, scene_id, place_result, skipped[, prep]) is called for every placed pair,
    in order (prep only in the per_scenario walk).
    Returns {"mode", "scenarios": per-scenario summary, "walkers": the ScenarioWalk objects (per_scenario only)}."""
    mode = cfg["batch"].get("scene_walk", "shared")
    if mode not in SCENE_WALKS:
        raise ValueError(f"batch.scene_walk {mode!r}; one of {SCENE_WALKS}")
    n_wanted = int(cfg["batch"]["pairs_per_scenario"])
    if mode == "per_scenario":
        prepare = prepare or (lambda sc, i: {"ok": True})
        cap = int(cfg["batch"].get("max_pair_indices", 20 * n_wanted))
        walkers = {sc: ScenarioWalk(sc, order, n_wanted, cap) for sc in sl.SCENARIOS}
        for w in walkers.values():
            w.fill(prepare, try_place, on_pair, say)
        return {"mode": mode, "scenarios": {sc: w.summary() for sc, w in walkers.items()}, "walkers": walkers}
    cursor = 0
    for scenario in sl.SCENARIOS:
        for pidx in range(n_wanted):
            pair_uid = f"{scenario}-{pidx:02d}"
            skipped = []
            while True:
                if cursor >= len(order):
                    raise RuntimeError("scene order exhausted")
                scene_id = order[cursor]
                cursor += 1
                pr = try_place(scenario, pidx, scene_id)
                if pr["placement"] is not None:
                    break
                skipped.append({"scene_id": scene_id, "place_s": pr["place_s"], **({"reason": pr["skip_reason"]} if "skip_reason" in pr else {})})
                say(f"[place] {pair_uid}: " + (pr.get("skip_reason") or "no valid listener pose") + f" in {scene_id}; next scene")
            on_pair(scenario, pidx, pair_uid, scene_id, pr, skipped)
    return {"mode": mode, "scenarios": {}, "walkers": None}


# ----------------------------------------------------------------------------- one pair
def build_mesh(scene_dir: Path, material_config: Path):
    import geometry
    return geometry.build_scene_mesh(scene_dir, material_config, lambda q: np.asarray(q, dtype=np.float64), [])


def place(cfg: dict, scenario: str, pair_index: int, scene_dir: Path, material_config: Path) -> dict:
    import geometry
    t0 = time.perf_counter()
    tm, pl = cfg["timing"], cfg["placement"]
    design = sl.design_pair(scenario, cfg["scenarios"][scenario], tm["length_s"], tm["step_s"],
                            float(pl["source_height_above_ears_m"]), sl.pair_rng(cfg["seed"], scenario, pair_index, "design"))
    structure, labels = geometry.load_scene_files(scene_dir)
    # Scenes the shared mesh builder (hear-lab/src/geometry.py) cannot mesh host no placement: skipped and recorded
    # (PLAN amendment 2026-12-01, scored run). Only these two cases; any other error still raises.
    multi = [(i, len(w["location"])) for i, w in enumerate(structure.get("walls", [])) if len(w["location"]) != 2]
    if multi:
        return {"design": design, "placement": None, "place_s": time.perf_counter() - t0,
                "skip_reason": "mesh: walls with other than two end points (the mesh builder takes two): "
                               + ", ".join(f"wall {i} has {n}" for i, n in multi)}
    try:
        mesh = build_mesh(scene_dir, material_config)
    except ValueError as exc:   # a room outline the mesh builder cannot triangulate
        if "ear clipping failed" not in str(exc):
            raise
        return {"design": design, "placement": None, "place_s": time.perf_counter() - t0,
                "skip_reason": f"mesh: {exc}"}
    free = sl.FreeSpace(structure, labels, pl["clearance_m"])
    if pl["line_of_sight"] not in ("every_source_every_step", "not_required"):
        raise ValueError(pl["line_of_sight"])
    p = sl.place_pair(design, free, mesh.vertices, mesh.faces, cfg["listener"]["ear_height_m"],
                      pl["line_of_sight"] == "every_source_every_step", pl["min_source_distance_m"],
                      pl["los_end_margin_m"], int(pl["max_tries_per_scene"]),
                      sl.pair_rng(cfg["seed"], scenario, pair_index, "place"))
    return {"design": design, "placement": p, "mesh": mesh, "structure": structure, "labels": labels,
            "place_s": time.perf_counter() - t0}


def choose_clips(cfg: dict, scenario: str, pair_index: int, design: sl.PairDesign, clips) -> dict:
    """Per variant: clips or an error. a_gap and b_cross use the same clips in both variants (they differ in timing
    or paths only); c_same_class's control differs from its hard variant in the clips by design."""
    rng = sl.pair_rng(cfg["seed"], scenario, pair_index, "clips")
    nslots = len(design.variants["hard"])
    if scenario in ("a_gap", "b_cross"):
        r = sl.assign_clips(scenario, "hard", nslots, clips, cfg["clip_rules"], rng)
        return {"hard": r, "control": r}
    return {v: sl.assign_clips(scenario, v, nslots, clips, cfg["clip_rules"], rng) for v in sl.VARIANTS}


def pair_audibility(cfg: dict, scenario: str, pair_index: int, design: sl.PairDesign, cc: dict) -> dict:
    """The audibility rule (config audibility, added 2026-12-01 for the scored run): per variant and source the
    scenelib.source_audibility record of its emitted signal (same offsets as render_pair), and the reasons the pair
    fails: a source with less than audibility.min_nonquiet_per_interval_s of non-quiet frames in one of its intervals."""
    au = cfg["audibility"]
    sr, tm = int(cfg["rlr"]["sample_rate_hz"]), cfg["timing"]
    n_samples = int(round(sl.n_steps(tm["length_s"], tm["step_s"]) * float(tm["step_s"]) * sr))
    offset_u = sl.pair_rng(cfg["seed"], scenario, pair_index, "offset").random(len(design.variants["hard"]))
    out, fail = {}, []
    for variant in sl.VARIANTS:
        c = cc[variant]
        if "error" in c:
            continue
        recs = []
        for si, (sp, clip) in enumerate(zip(design.variants[variant], c["clips"])):
            off = int(math.floor(offset_u[si] * len(clip.signal)))
            dry = sl.dry_signal(clip.signal, sp.intervals, n_samples, sr, off, cfg["sound"]["edge_ramp_s"])
            r = sl.source_audibility(dry, clip.signal, sp.intervals, sr, au["windows_s"])
            recs.append(r)
            for (a, b), v in zip(sp.intervals, r["nonquiet_s_by_interval"]):
                if v < float(au["min_nonquiet_per_interval_s"]):
                    fail.append(f"{variant} {sp.source_id} ({clip.clip_id}): {v:.2f} s non-quiet in [{a}, {b})")
        out[variant] = recs
    return {"per_variant": out, "fail": fail}


def render_pair(job: dict) -> dict:
    """RLR tracks, mixtures, files. Returns the pair record and the scene records (committed parts only)."""
    import rlr_tracks
    from scipy.io import wavfile

    t_start = time.perf_counter()
    cfg, out = job["cfg"], Path(job["out"])
    scenario, pidx, pair_uid = job["scenario"], job["pair_index"], job["pair_uid"]
    sr = int(cfg["rlr"]["sample_rate_hz"])
    tm = cfg["timing"]
    N = sr * float(tm["step_s"])
    if abs(N - round(N)) > 1e-9:
        raise RuntimeError("step is not a whole number of samples")
    N, C = int(round(N)), int(round(float(tm["crossfade_s"]) * sr))
    nst = sl.n_steps(tm["length_s"], tm["step_s"])
    design, plc = job["design"], job["placement"]

    # tracks
    tracks, track_recs = {}, {}
    for name, tr in design.tracks.items():
        r = rlr_tracks.render_track(Path(job["rlr_root"]), cfg["rlr"]["overrides"], Path(job["hrtf"]),
                                    job["vertices"], job["faces"], plc.eye, plc.fwd, plc.positions[name],
                                    cfg["placement"]["los_end_margin_m"])
        tracks[name] = r
        track_recs[name] = {"moving": tr.moving, "n_positions": len(plc.positions[name]),
                            "los_numpy": plc.los[name].tolist(), "los_engine": r["los_engine"].tolist(),
                            "all_zero": r["all_zero"].tolist(), "ir_samples": [int(x.shape[1]) for x in r["irs"]],
                            "simulate_s": r["simulate_s"], "setup_s": r["setup_s"], "total_s": r["total_s"]}
    ldir = out / "local" / pair_uid
    ldir.mkdir(parents=True, exist_ok=True)
    for name, r in tracks.items():
        padded, lens = s2.pad_irs(r["irs"])
        np.save(ldir / f"irs_{name}.npy", padded)
        np.save(ldir / f"irs_{name}_lengths.npy", lens)
    (out / "tracks").mkdir(exist_ok=True)
    (out / "tracks" / f"{pair_uid}.json").write_text(json.dumps(track_recs, default=float), encoding="utf-8")

    problems = []
    for name, r in tracks.items():
        if r["all_zero"].any():
            problems.append(f"track {name}: all-zero response at positions {np.flatnonzero(r['all_zero'])[:10].tolist()}")
        if cfg["placement"]["line_of_sight"] == "every_source_every_step" and not r["los_engine"].all():
            problems.append(f"track {name}: engine line of sight blocked at positions "
                            f"{np.flatnonzero(~r['los_engine'])[:10].tolist()} (numpy test said clear)")
    los_engine = {n: r["los_engine"] for n, r in tracks.items()}

    scene_recs = []
    off_rng = sl.pair_rng(cfg["seed"], scenario, pidx, "offset")
    offset_u = off_rng.random(len(design.variants["hard"]))   # same per source in both variants
    for variant in sl.VARIANTS:
        uid = f"{pair_uid}-{variant}"
        cc = job["clips"][variant]
        rec = {"scene_uid": uid, "pair_uid": pair_uid, "scenario": scenario, "variant": variant,
               "scene_id": job["scene_id"]}
        if "error" in cc:
            scene_recs.append(dict(rec, status="not_rendered", reason=cc["error"]))
            continue
        if problems:
            scene_recs.append(dict(rec, status="failed", reason="; ".join(problems)))
            continue
        t0 = time.perf_counter()
        sources, clips = design.variants[variant], cc["clips"]
        n_samples = nst * N
        mix = np.zeros((2, n_samples))
        checks, offsets, extra = [], [], []
        for si, (sp, clip) in enumerate(zip(sources, clips)):
            off = int(math.floor(offset_u[si] * len(clip.signal)))
            offsets.append(off)
            dry = sl.dry_signal(clip.signal, sp.intervals, n_samples, sr, off, cfg["sound"]["edge_ramp_s"])
            irs = [tracks[sp.track_per_step[k]]["irs"][design.tracks[sp.track_per_step[k]].position_index(k)]
                   for k in range(nst)]
            y = sl.render_source(dry, irs, N, C)
            mix += y
            checks.append(sl.interval_check(dry, y, sp.intervals, sr, float(tm["length_s"])))
            if cfg.get("audibility"):
                extra.append({"audibility": sl.source_audibility(dry, clip.signal, sp.intervals, sr,
                                                                 cfg["audibility"]["windows_s"])})
        mono = s2.downmix(mix)
        (out / "clips").mkdir(exist_ok=True)
        wavfile.write(str(out / "clips" / f"{uid}_two_ear.wav"), sr, mix.T.astype(np.float32))
        wavfile.write(str(out / "clips" / f"{uid}_one_channel.wav"), sr, mono.astype(np.float32))
        gt = sl.ground_truth(uid, pair_uid, scenario, variant, job["scene_id"], sources, clips, plc, design,
                             tm["length_s"], tm["step_s"], los_engine, offsets,
                             per_source_extra=extra if cfg.get("audibility") else None)
        (out / "ground_truth").mkdir(exist_ok=True)
        (out / "ground_truth" / f"{uid}.json").write_text(json.dumps(gt, indent=1), encoding="utf-8")
        scene_recs.append(dict(rec, status="rendered", clip_ids=[c.clip_id for c in clips],
                               classes=[c.cls for c in clips], repeated_clip=bool(cc.get("repeated_clip")),
                               clip_duration_s=n_samples / sr, peak_abs=float(np.abs(mix).max()),
                               rms_dbfs=s2.rms_dbfs(mix), interval_checks=checks,
                               mix_s=time.perf_counter() - t0))
    local = {"pair_uid": pair_uid, "scene_id": job["scene_id"], "eye_gs": plc.eye.tolist(),
             "heading_deg": plc.heading_deg, "fwd_gs": plc.fwd.tolist(),
             "positions_gs": {n: p.tolist() for n, p in plc.positions.items()}}
    (ldir / "placement.json").write_text(json.dumps(local), encoding="utf-8")
    sim = [s for r in tracks.values() for s in r["simulate_s"]]
    timing = {"place_s": job["place_s"], "tracks_total_s": float(sum(r["total_s"] for r in tracks.values())),
              "tracks_setup_s": float(sum(r["setup_s"] for r in tracks.values())),
              "simulate_total_s": float(np.sum(sim)), "simulate_mean_s": float(np.mean(sim)),
              "simulate_max_s": float(np.max(sim)), "n_positions": len(sim),
              "mix_s": float(sum(r.get("mix_s", 0.0) for r in scene_recs)),
              "pair_total_s": time.perf_counter() - t_start + job["place_s"]}
    return {"pair_uid": pair_uid, "problems": problems, "timing_s": timing, "scenes": scene_recs}


# ----------------------------------------------------------------------------- top-down picture (local only)
def draw_topdown(path: Path, structure: dict, labels: list, plc: sl.Placement, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import geometry
    fig, ax = plt.subplots(figsize=(7, 7), dpi=110)
    for w in structure.get("walls", []):
        (x0, y0), (x1, y1) = w["location"][0][:2], w["location"][1][:2]
        ax.plot([x0, x1], [y0, y1], "k-", lw=2)
    for e in labels:
        if "bounding_box" in e and str(e.get("label", "")).strip().lower() not in geometry.STRUCTURAL_LABELS:
            c = geometry.box_corners(e)[:4, :2]
            ax.fill(c[:, 0], c[:, 1], color="0.8", ec="0.5", lw=0.5)
    ax.plot(*plc.eye[:2], "o", color="tab:blue", ms=8, label="listener")
    ax.arrow(plc.eye[0], plc.eye[1], 0.5 * plc.fwd[0], 0.5 * plc.fwd[1], width=0.03, color="tab:blue")
    for (n, p), col in zip(plc.positions.items(), ("tab:red", "tab:green", "tab:orange", "tab:purple")):
        ax.plot(p[:, 0], p[:, 1], "-" if len(p) > 1 else "*", color=col, ms=12, label=n)
        if len(p) > 1:
            ax.plot(p[0, 0], p[0, 1], "o", color=col, ms=5)
    lo = np.min(np.concatenate([plc.eye[None, :2]] + [p[:, :2] for p in plc.positions.values()]), axis=0) - 2
    hi = np.max(np.concatenate([plc.eye[None, :2]] + [p[:, :2] for p in plc.positions.values()]), axis=0) + 2
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal")
    ax.set_title(title, fontsize=9); ax.legend(fontsize=7, loc="lower right")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main(argv=None) -> int:
    import yaml

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=EXP / "config.yaml")
    ap.add_argument("--scenes-root", type=Path, required=True, help="InteriorGS folder holding <scene>/structure.json")
    ap.add_argument("--rlr-root", type=Path, required=True, help="rlr-audio-propagation clone (also holds the material config)")
    ap.add_argument("--hrtf", type=Path, default=None)
    ap.add_argument("--clips-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--place-only", action="store_true", help="placements and clip choice only, no RLR, no audio")
    ap.add_argument("--preflight-only", action="store_true")
    a = ap.parse_args(argv)

    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    bad = refusals(cfg)
    if bad:
        print("REFUSED: " + "; ".join(bad), file=sys.stderr)
        return 2
    if a.out.exists():
        ap.error(f"--out {a.out} exists; results are never overwritten")
    order_txt = (EXP / cfg["scenes"]["order_file"]).read_text(encoding="utf-8")   # an absolute path is kept as is
    if s2.sha256_text(order_txt) != cfg["scenes"]["order_sha256"]:
        print("REFUSED: scene order sha256 differs from the config", file=sys.stderr)
        return 2
    order = order_txt.split()
    sr = int(cfg["rlr"]["sample_rate_hz"])
    clips, clip_info, problems = load_clips(EXP / cfg["sound"]["clip_list"], a.clips_root, sr,
                                            float(cfg["sound"]["loudness"]["target_dbfs"]), cfg["batch"]["purpose"])
    if problems:
        print("REFUSED: " + "; ".join(problems), file=sys.stderr)
        return 2
    excluded = []
    lim = cfg["clip_rules"].get("max_quiet_stretch_s")      # added 2026-12-01 (scored run); absent or null: every clip
    if lim is not None:
        excluded = [{"id": c.clip_id, "class": c.cls, "longest_quiet_stretch_s": c.longest_quiet_s}
                    for c in clips if not c.longest_quiet_s < float(lim)]
        clips = [c for c in clips if c.longest_quiet_s < float(lim)]
    hashes = {}
    if not a.place_only:
        import rlr_binding as rlr
        import rlr_tracks
        if a.hrtf is None:
            ap.error("--hrtf is needed unless --place-only")
        hashes = {"library": sl.sha256_file(rlr_tracks.library_path(a.rlr_root)), "hrtf": sl.sha256_file(a.hrtf)}
        want = {"library": cfg["pins"]["rlr_library_sha256"], "hrtf": cfg["rlr"]["hrtf"]["sha256"]}
        mism = {k: (hashes[k], want[k]) for k in hashes if hashes[k] != want[k]}
        if mism:
            print(f"REFUSED: sha256 mismatch {mism}", file=sys.stderr)
            return 2
        if rlr.struct_sizes() != rlr.EXPECTED_SIZES:
            print(f"REFUSED: ctypes struct sizes {rlr.struct_sizes()}", file=sys.stderr)
            return 2
    a.out.mkdir(parents=True)
    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True)
        with open(a.out / "generate.log", "a", encoding="utf-8") as log:
            log.write(s + "\n")

    import scipy
    run_config = {"argv": sys.argv, "config": cfg, "config_sha256": sl.sha256_file(a.config),
                  "clip_list_sha256": sl.sha256_file(EXP / cfg["sound"]["clip_list"]), "clips": clip_info,
                  **({"clips_excluded_by_quiet_rule": excluded} if lim is not None else {}),
                  "order_sha256": s2.sha256_text(order_txt), "hashes": hashes, "place_only": a.place_only,
                  "repo_commit": os.environ.get("REPO_COMMIT", "not set"), "python": sys.version,
                  "numpy": np.__version__, "scipy": scipy.__version__, "platform": platform.platform(),
                  "cpu_count": os.cpu_count(), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (a.out / "run_config.json").write_text(json.dumps(run_config, indent=2, default=float), encoding="utf-8")
    t_run = time.perf_counter()
    if not a.place_only:
        import rlr_tracks
        t0 = time.perf_counter()
        pf = rlr_tracks.preflight(a.rlr_root, cfg["rlr"]["overrides"], a.hrtf, cfg["rlr"]["preflight"],
                                  cfg["rlr"]["direction_check"], float(sr))
        pf["wall_s"] = time.perf_counter() - t0
        (a.out / "preflight.json").write_text(json.dumps(pf, indent=2, default=float), encoding="utf-8")
        for c in pf["cases"]:
            itd = "none" if c["itd_ms"] is None else f"{c['itd_ms']:+.3f} ms"
            say(f"[preflight] heading {c['heading_deg']:>3} {c['source']:16s} itd {itd} {'PASS' if c['pass'] else 'FAIL'}")
        if not pf["pass"]:
            say("[preflight] FAIL: no scene rendered. Stop and tell the lead.")
            return 3
        if a.preflight_only:
            return 0

    # 1-2. placements and clips, in order (sequential: a skipped scene moves every later pair to the next scene)
    material_config = a.rlr_root / cfg["rlr"]["material_config"]
    pair_recs, jobs, preps = [], [], {}
    mode = cfg["batch"].get("scene_walk", "shared")
    if cfg.get("audibility") and mode != "per_scenario":
        raise ValueError("the audibility rule needs batch.scene_walk: per_scenario (it skips pair indices)")

    def try_place(scenario, pidx, scene_id):
        return place(cfg, scenario, pidx, a.scenes_root / scene_id, material_config)

    def prepare(scenario, pidx):
        """per_scenario walk: the pair index's clip draw and audibility check, before placement (no scene needed)."""
        tm, pl = cfg["timing"], cfg["placement"]
        design = sl.design_pair(scenario, cfg["scenarios"][scenario], tm["length_s"], tm["step_s"],
                                float(pl["source_height_above_ears_m"]), sl.pair_rng(cfg["seed"], scenario, pidx, "design"))
        cc = choose_clips(cfg, scenario, pidx, design, clips)
        errs = [f"{v}: {c['error']}" for v, c in cc.items() if "error" in c]
        if errs:
            return {"ok": False, "reason": "clips: " + "; ".join(errs)}
        aud = pair_audibility(cfg, scenario, pidx, design, cc) if cfg.get("audibility") else None
        if aud and aud["fail"]:
            return {"ok": False, "reason": "audibility: " + "; ".join(aud["fail"])}
        return {"ok": True, "cc": cc, "audibility": aud["per_variant"] if aud else None}

    def on_pair(scenario, pidx, pair_uid, scene_id, pr, skipped, prep=None):
        plc = pr["placement"]
        cc = prep["cc"] if prep is not None else choose_clips(cfg, scenario, pidx, pr["design"], clips)
        rec = {"pair_uid": pair_uid, "scenario": scenario, "pair_index": pidx, "scene_id": scene_id,
               "scenes_skipped": skipped, "tries": plc.tries, "rejects": plc.rejects, "place_s": pr["place_s"],
               "design": pr["design"].params,
               "clips": {v: (c["error"] if "error" in c else [x.clip_id for x in c["clips"]]) for v, c in cc.items()}}
        if prep is not None:
            rec["attempt"] = 1 + sum(1 for r in pair_recs if r["pair_uid"] == pair_uid)
            if prep.get("audibility") is not None:
                rec["audibility"] = prep["audibility"]
            preps[pair_uid] = prep
        pair_recs.append(rec)
        say(f"[place] {pair_uid}: {scene_id}, pose found after {plc.tries} tries ({pr['place_s']:.1f} s); clips {rec['clips']}")
        ldir = a.out / "local" / pair_uid      # mesh size is scene-derived: local only
        ldir.mkdir(parents=True, exist_ok=True)
        (ldir / "mesh.json").write_text(json.dumps({"n_faces": int(len(pr["mesh"].faces)),
                                                    "n_vertices": int(len(pr["mesh"].vertices))}), encoding="utf-8")
        draw_topdown(a.out / "topdown" / f"{pair_uid}.png", pr["structure"], pr["labels"], plc,
                     f"{pair_uid} in {scene_id} (local only)")
        if any("error" not in c for c in cc.values()):
            jobs.append({"cfg": cfg, "scenario": scenario, "pair_index": pidx, "pair_uid": pair_uid,
                         "scene_id": scene_id, "design": pr["design"], "placement": plc, "clips": cc,
                         "vertices": pr["mesh"].vertices, "faces": pr["mesh"].faces, "place_s": pr["place_s"],
                         "out": str(a.out), "rlr_root": str(a.rlr_root), "hrtf": str(a.hrtf)})
        else:
            rec["status"] = "not_rendered"

    walk = walk_pairs(cfg, order, try_place, on_pair, say, prepare=prepare)
    walkers = walk.pop("walkers")
    scene_recs, failed = [], {}
    too_few = set()
    if walkers is not None:
        # a scenario with fewer than batch.min_pairs_to_render pairs is not rendered (TOO_FEW); the others go on
        min_pairs = int(cfg["batch"].get("min_pairs_to_render", 0))
        too_few = {sc for sc, w in walkers.items() if w.good < min_pairs}
        for sc in sorted(too_few):
            say(f"[place] {sc}: {walkers[sc].good} pairs, under {min_pairs}: not rendered (TOO_FEW)")
        walk["not_rendered_too_few"] = sorted(too_few)
        walk["min_pairs_to_render"] = min_pairs
        for r in pair_recs:
            if r["scenario"] in too_few:
                r["status"] = "not_rendered_too_few"
        jobs[:] = [j for j in jobs if j["scenario"] not in too_few]
    t_place = time.perf_counter() - t_run
    if not a.place_only and jobs:
        workers = int(cfg["run"]["workers"]) if a.workers is None else a.workers

        def outcomes(batch):
            if workers == 0:                     # in this process, one pair after another (the Mac smoke test)
                for j in batch:
                    try:
                        yield j["pair_uid"], render_pair(j), None
                    except Exception as exc:  # noqa: BLE001
                        yield j["pair_uid"], None, exc
                return
            with ProcessPoolExecutor(max_workers=min(workers, len(batch)), mp_context=get_context("spawn")) as ex:
                futs = {ex.submit(render_pair, j): j["pair_uid"] for j in batch}
                for f in as_completed(futs):
                    try:
                        yield futs[f], f.result(), None
                    except Exception as exc:  # noqa: BLE001
                        yield futs[f], None, exc

        while jobs:
            batch, jobs[:] = list(jobs), []
            by_uid = {r["pair_uid"]: r for r in pair_recs}       # the latest attempt of each pair
            for uid, res, exc in outcomes(batch):
                p = by_uid[uid]
                if exc is not None:          # recorded, the run goes on
                    failed[f"{uid}" + (f"-try{p['attempt']}" if "attempt" in p else "")] = repr(exc)
                    p["status"] = "error"
                    for v in sl.VARIANTS:
                        scene_recs.append({"scene_uid": f"{uid}-{v}", "pair_uid": uid, "scenario": p["scenario"], "variant": v,
                                           "scene_id": p["scene_id"], "status": "error", "reason": repr(exc),
                                           **({"attempt": p["attempt"]} if "attempt" in p else {})})
                    say(f"[render] {uid}: ERROR {exc!r}")
                else:
                    p.update({"problems": res["problems"], "timing_s": res["timing_s"],
                              "status": "failed" if res["problems"] else "rendered"})
                    for sc in res["scenes"]:
                        if "attempt" in p:
                            sc["attempt"] = p["attempt"]
                    scene_recs += res["scenes"]
                    say(f"[render] {uid}: {res['timing_s']['n_positions']} positions, "
                        f"{res['timing_s']['pair_total_s']:.1f} s; " + ", ".join(f"{s['variant']} {s['status']}" for s in res["scenes"]))
                if walkers is not None and p["status"] in ("failed", "error"):
                    # the pair keeps its index and clips and is tried again in the next scene of its scenario's walk
                    set_aside(a.out, uid, p["attempt"])
                    p["retried_in_next_scene"] = True
                    walkers[p["scenario"]].retry(p["pair_index"], preps[uid], p["status"])
            if walkers is not None:
                for sc, w in walkers.items():
                    if sc not in too_few:
                        w.fill(prepare, try_place, on_pair, say)
    elif a.place_only:
        for j in jobs:
            for v in sl.VARIANTS:
                c = j["clips"][v]
                scene_recs.append({"scene_uid": f"{j['pair_uid']}-{v}", "pair_uid": j["pair_uid"], "scenario": j["scenario"],
                                   "variant": v, "scene_id": j["scene_id"],
                                   "status": "placed_only" if "error" not in c else "not_rendered",
                                   **({"reason": c["error"]} if "error" in c else {})})
    for r in pair_recs:
        if r.get("status") == "not_rendered":
            for v in sl.VARIANTS:
                scene_recs.append({"scene_uid": f"{r['pair_uid']}-{v}", "pair_uid": r["pair_uid"], "scenario": r["scenario"],
                                   "variant": v, "scene_id": r["scene_id"], "status": "not_rendered", "reason": r["clips"][v]})
        elif r.get("status") == "not_rendered_too_few":
            for v in sl.VARIANTS:
                scene_recs.append({"scene_uid": f"{r['pair_uid']}-{v}", "pair_uid": r["pair_uid"], "scenario": r["scenario"],
                                   "variant": v, "scene_id": r["scene_id"], "status": "not_rendered_too_few",
                                   "reason": f"scenario under {walk['min_pairs_to_render']} pairs"})
    if walkers is not None:
        walk["scenarios"] = {sc: w.summary() for sc, w in walkers.items()}
    scene_recs.sort(key=lambda r: r["scene_uid"])
    with open(a.out / "pairs.jsonl", "w", encoding="utf-8") as fh:
        for r in pair_recs:
            fh.write(json.dumps(r, default=float) + "\n")
    with open(a.out / "scenes.jsonl", "w", encoding="utf-8") as fh:
        for r in scene_recs:
            fh.write(json.dumps(r, default=float) + "\n")
    wall = time.perf_counter() - t_run
    timing = {"wall_s": wall, "placement_phase_s": t_place, "errors": failed,
              "per_pair_total_s": {r["pair_uid"]: r.get("timing_s", {}).get("pair_total_s") for r in pair_recs},
              "n_scenes_by_status": {s: sum(1 for r in scene_recs if r["status"] == s)
                                     for s in sorted({r["status"] for r in scene_recs})},
              "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if walk["mode"] != "shared":
        timing["scene_walk"] = walk
    (a.out / "timing.json").write_text(json.dumps(timing, indent=2, default=float), encoding="utf-8")
    say(f"[done] {timing['n_scenes_by_status']} in {wall:.1f} s; {len(failed)} pair errors")
    if walk["mode"] == "per_scenario":           # failed pairs were retried in the next scene; errors still count
        return 1 if failed else 0
    return 1 if failed or any(r["status"] == "failed" for r in scene_recs) else 0


if __name__ == "__main__":
    sys.exit(main())
