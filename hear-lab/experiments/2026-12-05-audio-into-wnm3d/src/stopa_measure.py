#!/usr/bin/env python3
"""Stop A's measurements outside the trainer (PLAN.md stop A items 1, 4, 5, 6) and the summaries of the trainer runs
(items 2 and 3). Ours; the model, its loading, the dataset, the collator and the loss are the release's (WNM-3D
7fe2d5f), built from the same Hydra overrides the released launcher prints with DRY_RUN=true.

  zeroinit   (1) one batch through the released model twice (the repeat tells kernel noise from a wiring fault), then
             through the same model with stop A's change installed: loss parts and the first returned action block
             must be bit-identical if the repeat was, else within measure.zeroinit_noise_factor times the repeat's
             own difference (rule fixed before the run); then two live checks (a small random audio output
             projection, then a small random LoRA B) must change the loss by more than that.
  losses     (5, 6) per-sample losses on chosen episodes, the same batch and noise seed for every condition:
             intact / swapped (ears exchanged before the encoder) / off (audio branch zeroed) with stop A's change
             and, optionally, trained weights; or --released for the released model alone (item 6).
  fits       (2, 3) one table from the trainer runs' check2_steps.jsonl and nvidia-smi logs.
  adapter    (4) size and contents of a run's saved weights (save_lora_only: trainable parameters only).
  budget     the guard before an optional step (RUN-stopa.md section 7): exit 0 run it, exit 1 skip it.
  value, steps-for, ids-check, poses-check, keys-check, zeroinit-rule, losses --pick even, budget with several steps and --plus-steps:
             the training run's pieces (RUN-train.md; CODE.md "Training build: the run").
  preflight  the training build (config-train.yaml): every episode the run will sample, in the audio store (format 2),
             checked before training (rows equal the converted episode length, shapes, float32, finite values); no
             torch model needed, runs on the Mac too. Exit 0 all good, 2 a failure.

With config-train.yaml (audio.features: the second stream, amendment 2026-12-07): the batches carry the raw features
beside T1; "swapped" exchanges the ears of both streams; "off" is unchanged; losses adds A5's two report-only
conditions, feats_zeroed (the feature projector's input zero after the standardisation, T1 intact) and t1_zeroed (T1
tokens zero, features intact); --weights loads one saved trainable file strictly (stopa_patch.load_trainable_strict).

Every command runs in the wnm_3d environment on the GPU machine, from this folder, with WNM-3D's root given.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

import stopa_common as C

LOSS_KEYS = ("loss", "action_loss", "dynamics_loss")
RNG_FILE = "cpu_rng_states.npy"


# ============================================================================================ pure helpers (tested)
def compare_outputs(a: dict, b: dict) -> dict:
    """Exact comparison of two forward outputs (tensors or arrays), keys whose name holds 'timing' or 'profile'
    left out (the release logs its own timings there)."""
    keys = sorted(k for k in set(a) | set(b) if "timing" not in k and "profile" not in k)
    out, ok = {}, True
    for k in keys:
        if k not in a or k not in b:
            out[k] = {"equal": False, "why": "missing on one side"}
            ok = False
            continue
        x, y = np.asarray(_np(a[k]), dtype=np.float64), np.asarray(_np(b[k]), dtype=np.float64)
        same_shape = x.shape == y.shape
        eq = bool(same_shape and np.array_equal(x, y))
        d = float(np.max(np.abs(x - y))) if same_shape and x.size else None
        out[k] = {"equal": eq, "max_abs_diff": d, "shape": list(x.shape)}
        ok = ok and eq
    return {"all_equal": ok, "keys": out}


def within_noise(ref: dict, other: dict, noise: dict, factor: float) -> dict:
    """One zero-init comparison judged against the released model's own repeat (noise = compare_outputs of two
    released forwards on the same batch and seed). Repeat bit-identical: the comparison must be exact. Repeat not
    bit-identical: the rule fixed before the run (config measure.zeroinit_noise_factor, ours) is that every compared
    key differs from the released output by at most factor times the repeat's own largest difference on that key; a
    key missing on either side, or of another shape, fails."""
    c = compare_outputs(ref, other)
    if noise["all_equal"]:
        return {"mode": "exact", "pass": bool(c["all_equal"]), "compare": c}
    ok = True
    for k, v in c["keys"].items():
        n = noise["keys"].get(k, {}).get("max_abs_diff")
        d = v.get("max_abs_diff")
        v["allowed"] = None if n is None else float(factor) * n
        v["within"] = bool(v["equal"] or (d is not None and n is not None and d <= float(factor) * n))
        ok = ok and v["within"]
    return {"mode": "within %g x the released repeat's difference" % float(factor), "pass": bool(ok), "compare": c}


def exceeds_noise(ref: dict, other: dict, noise: dict, factor: float) -> bool:
    """A live check: some compared key of other differs from ref by more than factor times the released repeat's
    difference on that key (any difference when the repeat was bit-identical). Missing keys or other shapes do not
    count as a change (the check then fails and the run stops)."""
    c = compare_outputs(ref, other)
    for k, v in c["keys"].items():
        d = v.get("max_abs_diff")
        if d is None:
            continue
        n = noise["keys"].get(k, {}).get("max_abs_diff") or 0.0
        if d > float(factor) * n:
            return True
    return False


def enough_time(now: float, stop_at: float, budget_min: float, reserve_min: float) -> tuple:
    """The guard before an optional step: (run it?, minutes left). It runs only if its budget plus the reserve kept
    for the manifest and copy-off still fit before the hard stop."""
    left = (float(stop_at) - float(now)) / 60.0
    return left >= float(budget_min) + float(reserve_min), left


def trainable_of_run(run_dir: Path):
    """The trainable report stop A's hook wrote into a trainer run (stopa_runtime.on_base), or None."""
    p = Path(run_dir) / "stopa_trainable.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _np(v):
    try:
        import torch
        if isinstance(v, torch.Tensor):
            return v.detach().float().cpu().numpy()
    except ImportError:
        pass
    return np.asarray(v)


def pick_indices(sample_step, wanted: set, per_episode: int, max_scan: int) -> dict:
    """{episode key: [mixture indices]}: the first per_episode indices whose sampled step belongs to each wanted
    episode, scanning 0, 1, 2, ... (sample_step(i) -> (key, step)). Deterministic: the release's training sampling is
    a pure function of (epoch, index, seed)."""
    got = {k: [] for k in wanted}
    for i in range(int(max_scan)):
        key, _ = sample_step(i)
        if key in got and len(got[key]) < per_episode:
            got[key].append(i)
        if all(len(v) >= per_episode for v in got.values()):
            return got
    short = {k: len(v) for k, v in got.items() if len(v) < per_episode}
    raise RuntimeError(f"after {max_scan} indices some episodes have too few samples: {short}")


# A5's report-only conditions (amendment 2026-12-07): out of distribution, never read against a bar
REPORT_ONLY_CONDITIONS = ("feats_zeroed", "t1_zeroed")


def condition_item(item: dict, cond: str) -> dict:
    """The same sample under one audio condition: intact, swapped (ears exchanged before the encoder; with the
    features, both streams from the exchanged window) or off (the audio branch zeroed, as the 10 % drop does in
    training). With the features (config-train.yaml) also A5's feats_zeroed (the item as intact; the zero is set
    after the standardisation, inside the model: see zero_feats_for) and t1_zeroed (T1 tokens zero, features intact)."""
    out = dict(item)
    has_feats = C.KEY_FEATS in item
    if cond == "intact" or cond == "feats_zeroed":
        if cond == "feats_zeroed" and not has_feats:
            raise ValueError("feats_zeroed needs the features stream")
        out[C.KEY_PRESENT] = np.asarray(1.0, dtype=np.float32)
    elif cond == "swapped":
        out[C.KEY_TOKENS] = item[C.KEY_SWAPPED]
        if has_feats:
            out[C.KEY_FEATS] = item[C.KEY_FEATS_SWAPPED]
        out[C.KEY_PRESENT] = np.asarray(1.0, dtype=np.float32)
    elif cond == "off":
        out[C.KEY_PRESENT] = np.asarray(0.0, dtype=np.float32)
    elif cond == "t1_zeroed":
        if not has_feats:
            raise ValueError("t1_zeroed needs the features stream")
        out[C.KEY_TOKENS] = np.zeros_like(np.asarray(item[C.KEY_TOKENS]))
        out[C.KEY_PRESENT] = np.asarray(1.0, dtype=np.float32)
    elif cond == "released":
        for k in (C.KEY_TOKENS, C.KEY_SWAPPED, C.KEY_PRESENT, C.KEY_FEATS, C.KEY_FEATS_SWAPPED):
            out.pop(k, None)
        return out
    else:
        raise ValueError(cond)
    out.pop(C.KEY_SWAPPED, None)
    out.pop(C.KEY_FEATS_SWAPPED, None)
    return out


def zero_feats_for(cond: str) -> bool:
    """Whether the audio branch zeroes the standardised features for this condition (A5 (i) only)."""
    return cond == "feats_zeroed"


def default_conditions(scfg: dict) -> list:
    out = ["intact", "swapped", "off"]
    if (scfg.get("audio") or {}).get("features"):
        out += list(REPORT_ONLY_CONDITIONS)
    return out


def summarize_losses(rows: list, a: str = "intact", b: str = "swapped", key: str = "action_loss") -> dict:
    """Per-episode means per condition and the paired contrast a - b (negative: a lower). Descriptive only: the pass
    bar of the overfit check is the plan's, not set here."""
    by = {}
    for r in rows:
        by.setdefault(r["episode"], {}).setdefault(r["condition"], []).append(float(r[key]))
    per_ep = {}
    for ep, d in sorted(by.items()):
        per_ep[ep] = {c: statistics.fmean(v) for c, v in d.items()}
    conds = sorted({c for d in per_ep.values() for c in d})
    out = {"key": key, "n_episodes": len(per_ep), "per_episode": per_ep,
           "mean_over_episodes": {c: statistics.fmean([d[c] for d in per_ep.values() if c in d]) for c in conds}}
    if a in conds and b in conds:
        diffs = [d[a] - d[b] for d in per_ep.values() if a in d and b in d]
        md = statistics.fmean(diffs)
        out["contrast"] = {"a": a, "b": b, "mean_diff": md, "n": len(diffs),
                           "n_a_lower": int(sum(x < 0 for x in diffs)), "n_equal": int(sum(x == 0 for x in diffs)),
                           "sign": "negative" if md < 0 else ("zero" if md == 0 else "positive")}
    return out


PLAN_OVERFIT_RULE = ("PLAN.md stop A item 5: the action loss with intact audio below that with ears exchanged on those "
                     "episodes; if not, training is not asked for. The plan gives no numeric margin; none is added here.")


def overfit_outcome(summary: dict) -> dict:
    """The plan's pre-written outcome of the overfit check, read from summarize_losses(rows, 'intact', 'swapped',
    'action_loss'): the mean over the episodes of (intact - exchanged) action loss, its sign, and whether the plan's
    condition (intact below exchanged) holds. Strictly below: a zero contrast is 'not below'."""
    c = summary.get("contrast")
    if c is None or summary.get("key") != "action_loss" or (c["a"], c["b"]) != ("intact", "swapped"):
        raise ValueError("needs the intact / swapped action-loss contrast")
    below = c["mean_diff"] < 0
    return {"rule": PLAN_OVERFIT_RULE, "mean_intact_minus_exchanged": c["mean_diff"], "sign": c["sign"],
            "episodes": c["n"], "episodes_intact_lower": c["n_a_lower"],
            "outcome": "intact below exchanged: training may be asked for" if below
            else "intact not below exchanged: training is not asked for (the plan's rule)",
            "intact_below_exchanged": bool(below)}


# ---------------------------------------------------------------- training run pieces (RUN-train.md; ours unless marked)
def pick_even_indices(sample_step, wanted: set, per_episode: int, max_scan: int):
    """M0's frames (RUN-train.md section 8; ours): for each wanted episode, per_episode kept frames evenly spaced over the
    distinct steps the release's sampler reaches for it within max_scan indices (sample_step(i) -> (key, step), a pure
    function of the index outside training, so the pick is reproducible). Positions round(linspace(0, n - 1, k)) over
    the n distinct steps seen, sorted; each step's FIRST index is used. Refuses an episode with fewer than per_episode
    distinct steps seen. Returns ({key: [indices in step order]}, {key: n distinct steps seen})."""
    k = int(per_episode)
    if k < 1:
        raise ValueError("per_episode must be at least 1")
    first = {e: {} for e in wanted}
    for i in range(int(max_scan)):
        key, step = sample_step(i)
        d = first.get(key)
        if d is not None and int(step) not in d:
            d[int(step)] = i
    picks, seen, short = {}, {}, {}
    for e in sorted(first):
        steps = sorted(first[e])
        seen[e] = len(steps)
        if len(steps) < k:
            short[e] = len(steps)
            continue
        pos = np.round(np.linspace(0, len(steps) - 1, k)).astype(int)
        picks[e] = [first[e][steps[p]] for p in pos]
    if short:
        raise RuntimeError(f"after {max_scan} indices some episodes have fewer than {k} distinct steps: {short}")
    return picks, seen


def read_steps_file(path) -> list:
    rows, seen = [], set()
    for r in C.read_jsonl(path):
        for k in ("episode", "step", "set"):
            if k not in r:
                raise ValueError(f"{path}: a row without {k!r}")
        key = (str(r["episode"]), int(r["step"]))
        if key in seen:
            raise ValueError(f"{path}: {key} listed twice")
        seen.add(key)
        rows.append({"episode": key[0], "step": key[1], "set": str(r["set"])})
    if not rows:
        raise ValueError(f"{path}: no rows")
    return rows


def listed_indices(sample_step, n: int, wanted: list) -> dict:
    want = set(wanted)
    got = {}
    for i in range(int(n)):
        key, step = sample_step(i)
        k = (key, int(step))
        if k in want and k not in got:
            got[k] = i
            if len(got) == len(want):
                break
    missing = sorted(want - set(got))
    if missing:
        raise RuntimeError(f"{len(missing)} listed steps have no dataset index within {n} indices, e.g. {missing[:5]}")
    return got


def decode_nav_delta(a_norm, norm: dict):
    if list(norm.get("channel_order", []))[:3] != ["dx_m", "dy_m", "dyaw_rad"]:
        raise ValueError(f"unexpected channel order {norm.get('channel_order')}")
    if norm.get("normalization_mode") != "q99":
        raise ValueError(f"unexpected normalization mode {norm.get('normalization_mode')}")
    a = np.asarray(a_norm, dtype=np.float64)[..., :3]
    q01, q99 = np.asarray(norm["q01"], dtype=np.float64), np.asarray(norm["q99"], dtype=np.float64)
    return (((a + 1.0) * 0.5) * (q99 - q01) + q01) / float(norm["nav_action_scale"])


def config_value(cfg: dict, key: str):
    """A dotted key of the config (a dict value is refused: only leaves are read by the block scripts)."""
    d = cfg
    for part in key.split("."):
        if not isinstance(d, dict) or part not in d:
            raise KeyError(f"no config key {key!r}")
        d = d[part]
    if isinstance(d, dict):
        raise KeyError(f"{key!r} is a block, not a value")
    return d


def format_value(v) -> str:
    """How the block scripts read a config value: booleans as true/false, lists joined by commas, None refused."""
    if v is None:
        raise ValueError("the value is null")
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (list, tuple)):
        return ",".join(format_value(x) for x in v)
    return str(v)


def timed_median(fits: dict, run: str) -> float:
    """The median seconds per timed step of one run of fits.json (stopa_measure fits)."""
    rows = [r for r in fits.get("runs", []) if r.get("run") == run]
    if len(rows) != 1 or rows[0].get("result") != "FITS" or not rows[0].get("timed_median_s"):
        raise SystemExit(f"fits.json has no timed FITS row for {run!r}")
    return float(rows[0]["timed_median_s"])


def steps_within(minutes: float, median_s: float) -> int:
    """How many steps of median_s seconds fit in minutes (stop A's overfit rule: int(cap // median))."""
    if median_s <= 0:
        raise ValueError("median_s must be positive")
    return int(float(minutes) * 60.0 // float(median_s))


POSE_KEPT_NOTE = ("stop D's field-by-field pose check (RUN-stopd.md 'Known from stopd-v1', stopd_audio.compare_pose_files): "
                  "the same key set and the same value in every field except the export's own timings and video path, and but "
                  "for the angle between heading and travel (heading_vs_travel_deg per frame, max_angle_deg in heading_gate), "
                  "which may differ by 1e-5 degrees")


def poses_check(ids, exported_dir, kept_dir, compare) -> dict:
    """Every id has an exported pose file (exported_dir/poses/<id>.json) and a kept one (kept_dir/<id>.json, stop D's
    export copied flat), and compare(exported, kept) (stopd_audio.compare_pose_files) passes for each."""
    exp, kept = Path(exported_dir) / "poses", Path(kept_dir)
    missing_exported = [x for x in ids if not (exp / f"{x}.json").exists()]
    missing_kept = [x for x in ids if not (kept / f"{x}.json").exists()]
    differ, n, angles = {}, 0, {}
    for x in ids:
        if x in missing_exported or x in missing_kept:
            continue
        r = compare(json.loads((exp / f"{x}.json").read_text(encoding="utf-8")),
                    json.loads((kept / f"{x}.json").read_text(encoding="utf-8")))
        n += 1
        for k, gap in r.get("travel_angle_gaps_deg", {}).items():
            seen = angles.setdefault(k, {"files": 0, "largest_deg": 0.0})
            seen.update(files=seen["files"] + 1, largest_deg=max(seen["largest_deg"], gap))
        if not r["ok"]:
            differ[x] = {k: r.get(k) for k in ("key_sets_differ", "fields_differ")}
    return {"check": "field_by_field", "rule": POSE_KEPT_NOTE, "n_ids": len(ids), "n_compared": n,
            "missing_exported": missing_exported, "missing_kept": missing_kept, "differ": differ,
            "travel_angles_within_the_limit": angles, "passed": bool(ids) and not missing_exported and not missing_kept and not differ}


ZEROINIT_AMENDED_RULE = (
    "PLAN amendment '2026-12-06: stop A zero-init check: the owner's decision', 'equal' read as: (1) bit-identical with "
    "the audio modules alone: the three losses and the first action block (action_pred, video_pred) with and without an "
    "audio context (stopa_diag.py, bf16 build B); (2) identical losses with the DiT in float32 and autocast off "
    "(stopa_diag_followup.py (c), released against LoRA only; 'identical' read as a relative difference of at most "
    "--fp32-rel-tol on each loss: the lead's value, fixed before the run); (3) the bf16 difference of the whole change "
    "reported (zeroinit.json), no bar. Also required (ours: stop A's dead-path guard): zeroinit.json's live audio and live "
    "LoRA checks move the loss. A missing part (an error in a diagnostic, an action block not compared) fails the rule.")


def _exact_losses(c: dict) -> tuple:
    lo = c.get("losses") or {}
    bad = [k for k in LOSS_KEYS if k not in lo or lo[k].get("abs_diff") != 0.0]
    return not bad, bad


def _exact_block(c: dict) -> tuple:
    ab = c.get("action_block") or {}
    bad = [k for k in ("action_pred", "video_pred")
           if not isinstance(ab.get(k), dict) or "error" in ab[k] or ab[k].get("max_abs_diff") != 0.0]
    return not bad, bad


def zeroinit_amended(zi: dict, diag: dict, fu: dict, rel_tol: float) -> dict:
    """The zero-init re-check as amended 2026-12-06 (ZEROINIT_AMENDED_RULE), from zeroinit.json, diag.json (bf16) and
    diag_followup.json. Pure: the three dicts as those scripts write them."""
    out = {"rule": ZEROINIT_AMENDED_RULE, "fp32_rel_tol": float(rel_tol)}
    b16 = (diag or {}).get("bfloat16") or {}
    p1, why1 = True, []
    if "error" in b16:
        p1, why1 = False, [f"stopa_diag error: {b16['error']}"]
    for name in ("audio_only_with_audio", "audio_only_no_audio_context"):
        c = b16.get(name)
        if c is None:
            p1 = False
            why1.append(f"{name} missing")
            continue
        ok_l, bad_l = _exact_losses(c)
        ok_b, bad_b = _exact_block(c)
        if not (ok_l and ok_b):
            p1 = False
            why1.append(f"{name}: losses differ {bad_l}, action block differs or not compared {bad_b}")
    out["part1_audio_only_bit_identical"] = {"pass": p1, "why": why1}
    p2, why2, rels = True, [], {}
    c = (fu or {}).get("c_lora_only_fp32")
    if (fu or {}).get("c_error") or c is None:
        p2 = False
        why2.append(f"float32 comparison missing ({(fu or {}).get('c_error')})")
    else:
        for k in LOSS_KEYS:
            v = (c.get("losses") or {}).get(k)
            if v is None:
                p2 = False
                why2.append(f"{k} missing")
                continue
            rel = v.get("rel_diff")
            if rel is None:
                rel = 0.0 if v.get("abs_diff") == 0.0 else float("inf")
            rels[k] = rel
            if not rel <= float(rel_tol):
                p2 = False
                why2.append(f"{k} relative difference {rel} above {rel_tol}")
    rep = ((fu or {}).get("c_released_fp32_repeat") or {}).get("losses") or {}
    out["part2_fp32_losses"] = {"pass": p2, "why": why2, "rel_diff": rels,
                                "released_fp32_repeat_abs_diff": {k: v.get("abs_diff") for k, v in rep.items()}}
    lc = ((zi or {}).get("loss_compare") or {}).get("compare", {}).get("keys", {})
    ac = ((zi or {}).get("action_block_compare") or {}).get("compare", {}).get("keys", {})
    out["part3_bf16_whole_change_reported"] = {
        "loss_max_abs_diff": {k: v.get("max_abs_diff") for k, v in lc.items() if k in LOSS_KEYS},
        "action_block_max_abs_diff": {k: v.get("max_abs_diff") for k, v in ac.items()},
        "action_block_error": (zi or {}).get("action_block_error"),
        "cause": "PLAN amendment 2026-12-06 (stop A zero-init), 'Likely cause' (speculative, from the code): "
                 "peft 0.5.0's lora.Linear returns float32 under the release's bf16 autocast, so WanRMSNorm skips "
                 "one bf16 rounding"}
    live = {"live_audio": bool((zi or {}).get("live_audio")), "live_lora": bool((zi or {}).get("live_lora"))}
    out["live_checks"] = dict(live, **{"pass": all(live.values())})
    out["pass"] = bool(p1 and p2 and out["live_checks"]["pass"])
    return out


def parse_smi_time(s: str) -> float:
    """nvidia-smi --query-gpu=timestamp: 'YYYY/MM/DD HH:MM:SS.mmm' in the machine's local time (UTC on Vast.ai
    images, checked in RUN-stopa.md step 1)."""
    s = s.strip()
    dt = datetime.datetime.strptime(s, "%Y/%m/%d %H:%M:%S.%f")
    return dt.replace(tzinfo=datetime.timezone.utc).timestamp()


def gpu_util_window(rows: list, t0: float, t1: float) -> dict:
    """GPU utilisation samples (time, percent) inside [t0, t1]: count, mean, median, share of samples below 50 %."""
    v = [u for t, u in rows if t0 <= t <= t1]
    if not v:
        return {"n": 0}
    return {"n": len(v), "mean": statistics.fmean(v), "median": statistics.median(v),
            "share_below_50": sum(x < 50 for x in v) / len(v)}


def read_smi_csv(path) -> list:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for r in csv.reader(fh):
            if not r or r[0].startswith("timestamp"):
                continue
            try:
                rows.append((parse_smi_time(r[0]), float(r[1].strip().split()[0])))
            except (ValueError, IndexError):
                continue
    return rows


def fit_row(run_dir: Path, batch: int, warmup: int, expected_total=None) -> dict:
    """One run's line of the fit table, from its log and (when it trained) check2_steps.jsonl. A run that trained or
    ran out of memory without stop A's stopa_trainable.json (or with another trainable count than expected_total) is
    NOT_OURS: the hook did not load and the release was measured instead."""
    C.add_path(C.CHECK2_SRC)
    import check2_steplog as SL
    log = Path(str(run_dir) + ".log")
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    steps = run_dir / SL.STEPS_FILENAME
    row = {"run": run_dir.name, "batch": batch}
    oom = "CUDA out of memory" in text or "OutOfMemoryError" in text
    trained = steps.exists() and steps.stat().st_size > 0
    rep = trainable_of_run(run_dir)
    row["trainable_total"] = None if rep is None else rep.get("trainable_total")
    if (oom or trained) and (rep is None or (expected_total is not None and rep.get("trainable_total") != expected_total)):
        row["result"] = "NOT_OURS"
        row["why"] = ("no stopa_trainable.json: stop A's hook did not install" if rep is None else
                      f"trainable {rep.get('trainable_total')} != expected {expected_total}")
        return row
    if oom:
        row["result"] = "OOM"
    elif trained:
        recs = SL.read_jsonl(str(steps))
        s = SL.summarize(recs, warmup, batch)
        row.update(result="FITS", n_steps=s["n_steps"], final_peak=s["final_peak"], setup_peak=s["setup_peak"])
        if s.get("timed_steps"):
            row.update({k: s[k] for k in ("timed_steps", "timed_median_s", "timed_mean_s", "timed_min_s",
                                          "timed_max_s", "samples_per_s_at_median")})
            st = sorted((r for r in recs if r["event"] == "step_end"), key=lambda r: r["global_step"])
            smi = Path(str(run_dir) + ".nvidia-smi.csv")
            if smi.exists():
                row["gpu_util_timed"] = gpu_util_window(read_smi_csv(smi), st[warmup - 1]["time"] if warmup else
                                                        st[0]["time"], st[-1]["time"])
    else:
        row["result"] = "FAILED"
    return row


# ============================================================================================ model side
def compose(wnm3d_root: str, dry_run_log: str, extra: list | None = None):
    """Hydra config exactly as experiment.py gets it: the overrides of the launcher's DRY_RUN 'Command:' line (route
    A check 2's parser), plus extra overrides replacing same-key ones, then the release's apply_action_overrides."""
    C.add_path(C.CHECK2_SRC)
    import check2_keycheck as KC
    sys.path.insert(0, wnm3d_root)
    os.chdir(wnm3d_root)
    from hydra import compose as h_compose, initialize_config_dir
    from gammanav.vln.utils.action_args_override_utils import apply_action_overrides
    overrides = KC.overrides_from_dry_run(Path(dry_run_log).read_text(encoding="utf-8"))
    overrides = replace_overrides(overrides, extra or [])
    with initialize_config_dir(config_dir=os.path.join(wnm3d_root, "gammanav", "vln", "configs"), version_base=None):
        cfg = h_compose(config_name="conf", overrides=overrides)
    return apply_action_overrides(cfg), overrides


def replace_overrides(overrides: list, extra: list) -> list:
    """Overrides with each 'key=value' in extra replacing the one of the same key (or appended)."""
    keys = {e.split("=", 1)[0].lstrip("+") for e in extra}
    return [o for o in overrides if o.split("=", 1)[0].lstrip("+") not in keys] + list(extra)


def eval_mixture_kwargs(cfg) -> dict:
    from omegaconf import OmegaConf
    mk = OmegaConf.to_container(cfg.train_dataset.mixture_kwargs, resolve=True)
    mk["training"] = False
    return mk


def apply_training_metadata(H, path) -> dict:
    from gammanav.vln.data.schema import DatasetMetadata
    md = json.loads(Path(path).read_text(encoding="utf-8"))
    rep = {"file": str(path), "sha256": C.sha256_file(path), "datasets": []}
    merged = getattr(H.dataset, "merged_metadata", {}) or {}
    for ds in H.dataset.datasets:
        tag = ds.tag.value
        if tag not in md:
            raise RuntimeError(f"{path} has no metadata for {tag}")
        try:
            own = merged[tag].model_dump(mode="json")["statistics"]["action"]
        except Exception as exc:
            own = {"error": repr(exc)}
        applied = md[tag]["statistics"]["action"]
        ds.set_transforms_metadata(DatasetMetadata.model_validate(md[tag]))
        rep["datasets"].append({"tag": tag, "own_action_statistics": own, "applied_action_statistics": applied,
                                "own_equals_applied": own == applied})
    return rep


def trained_statistics(run: Path, want: int, train: set) -> dict:
    import stopa_runtime as R
    rec = json.loads((Path(run) / "stopa_action_statistics.json").read_text(encoding="utf-8"))
    R.check_action_statistics(rec, want, train)
    saved = json.loads((Path(run) / "experiment_cfg" / "metadata.json").read_text(encoding="utf-8"))["interiorgs"]["statistics"]["action"]["nav_delta"]
    for k in ("q01", "q99"):
        if not np.allclose(saved[k], rec[0]["action"][k], rtol=1e-6, atol=0):
            raise RuntimeError(f"the run's saved {k} of the actions is not the one it was trained with")
    return rec[0]


def check_statistics(scfg: dict, dataset, a) -> None:
    if not scfg.get("action_statistics"):
        return
    import stopa_runtime as R
    want, (train, _) = scfg["action_statistics"]["max_episodes"], C.train_heldout_ids(scfg)
    if getattr(a, "metadata", None) and getattr(a, "pick", "listed") == "listed":
        trained_statistics(Path(a.metadata).parents[1], want, train)
    elif getattr(a, "data_root", None):
        raise RuntimeError(f"{a.data_root} is not the training folder: its own action statistics are not the training's, and no --metadata of the training is given")
    else:
        R.check_action_statistics([getattr(ds, "_stopa_statistics", None) for ds in dataset.datasets], want, train)


def set_transform_mode(H, mode) -> None:
    if mode is None:
        return
    for ds in H.dataset.datasets:
        getattr(ds.transforms, mode)()


def prepare_listed(H, a) -> tuple:
    rows = read_steps_file(a.steps_file)
    set_transform_mode(H, a.listed_transforms)
    meta = apply_training_metadata(H, a.metadata) if a.metadata else None
    n = len(H.dataset) if a.index_mode == "eval" else int(a.max_scan)
    t0 = time.time()
    idx = listed_indices(lambda i: H.key_of(i), n, [(r["episode"], r["step"]) for r in rows])
    rep = {"steps_file": str(a.steps_file), "steps_file_sha256": C.sha256_file(a.steps_file), "n_listed": len(rows),
           "index_mode": a.index_mode, "transforms": a.listed_transforms or "as built", "indices_scanned": n,
           "index_map_s": time.time() - t0, "metadata": meta}
    return rows, idx, rep


class Harness:
    """The released model, dataset and collator, built once on one GPU."""

    def __init__(self, a, extra_overrides=None, eval_dataset=False):
        import torch
        import torch.distributed as dist
        from types import SimpleNamespace
        from hydra.utils import instantiate
        self.torch = torch
        self.scfg = C.load_config(a.config)
        self.cfg, self.overrides = compose(a.wnm3d_root, a.dry_run_log, extra_overrides)
        if not dist.is_initialized():
            dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo",
                                    init_method="tcp://127.0.0.1:29531", rank=0, world_size=1)
        os.environ.setdefault("LOCAL_RANK", "0")
        from gammanav.vln.experiment.base import BaseExperiment
        t0 = time.time()
        self.model = BaseExperiment.create_model(object(), self.cfg, SimpleNamespace(output_dir=str(a.out)))
        self.t_build = time.time() - t0
        self.device = torch.device("cuda")
        self.dtype = getattr(torch, self.scfg["measure"]["param_dtype"])
        self.model.to(device=self.device, dtype=self.dtype)
        self.model.train()                  # the trainer's mode (the loss is the training forward's)
        import stopa_patch as P
        from gammanav.vln.data.dataset import lerobot as LR
        audio_dir = a.audio_dir or ((self.scfg["audio"].get("store") or {}).get("dir"))
        self.store = P.AudioStore(audio_dir, P.store_format(self.scfg)) if audio_dir else None
        if self.store is not None:
            P.install_data_hook(LR.LeRobotMixtureDataset, self.store, 0.0, 0, with_swapped=True)
        if self.scfg.get("action_statistics"):
            from gammanav.vln.data.dataset import lerobot_sharded as LS
            P.install_statistics_record(LS.ShardedLeRobotSingleActionChunkDatasetInteriorGS)
        kw = {"mixture_kwargs": eval_mixture_kwargs(self.cfg)} if eval_dataset else {}
        self.dataset = instantiate(self.cfg.train_dataset, **kw)
        check_statistics(self.scfg, self.dataset, a)
        self.collator = instantiate(self.cfg.data_collator)

    def key_of(self, index):
        ds, traj, step = self.dataset.sample_step(index)
        path = str(ds.dataset_path)
        cache = self.__dict__.setdefault("_keys", {})
        if path not in cache:
            cache[path] = {int(r["episode_index"]): r["key"] for r in C.converted_episodes(Path(path) / "meta")}
        return cache[path][int(traj)], int(step)

    def forward(self, items: list, seed: int) -> dict:
        torch = self.torch
        batch = self.collator(items)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        with torch.no_grad():
            out = self.model(batch)
        return {k: v for k, v in out.items()}

    def forward_cond(self, item: dict, cond: str, seed: int) -> dict:
        """One sample under one condition (condition_item), with A5 (i)'s in-model zero set only for its forward."""
        branch = getattr(self.model.action_head, "stopa_audio", None)
        z = zero_feats_for(cond)
        if z and (branch is None or getattr(branch, "feat_projector", None) is None):
            raise RuntimeError(f"condition {cond} needs the feature projector (config audio.features)")
        if branch is not None:
            branch.zero_feats = z
        try:
            return self.forward([condition_item(item, cond)], seed)
        finally:
            if branch is not None:
                branch.zero_feats = False

    def action_block(self, items: list, seed: int):
        """The first action block the release's inference path returns for this batch (state reset first)."""
        torch = self.torch
        head = self.model.action_head
        head.current_start_frame, head.language = 0, None
        batch = self.collator(items)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        self.model.eval()
        try:
            with torch.no_grad():
                out = self.model.lazy_joint_video_action(batch)
        finally:
            self.model.train()
        return {k: v for k, v in out.items() if hasattr(v, "shape")}

    def install(self):
        import stopa_patch as P
        rep = P.install(self.model, self.scfg)
        self.model.to(device=self.device, dtype=self.dtype)
        self.model.train()
        return rep

    def load_trained(self, run_dir: Path) -> dict:
        """The trainable weights a stop A run saved (save_pretrained with save_lora_only), into the installed model.
        Every trainable parameter must be in the file and nothing else."""
        from safetensors.torch import load_file
        files = sorted(Path(run_dir).glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"no safetensors in {run_dir}")
        sd = {}
        for f in files:
            sd.update(load_file(str(f)))
        want = {n for n, p in self.model.named_parameters() if p.requires_grad}
        if set(sd) != want:
            raise RuntimeError(f"saved keys differ from the trainable set: missing {sorted(want - set(sd))[:5]}, "
                               f"extra {sorted(set(sd) - want)[:5]}")
        res = self.model.load_state_dict(sd, strict=False)
        if res.unexpected_keys:
            raise RuntimeError(f"unexpected keys {res.unexpected_keys[:5]}")
        self.model.to(device=self.device, dtype=self.dtype)
        return {"files": [f.name for f in files], "n_tensors": len(sd)}

    def load_weights(self, path) -> dict:
        """One saved trainable file into the installed model, strictly (stopa_patch.load_trainable_strict)."""
        import stopa_patch as P
        rep = P.load_trainable_strict(self.model, path)
        self.model.to(device=self.device, dtype=self.dtype)
        return rep


def cmd_zeroinit(a) -> int:
    torch = __import__("torch")
    H = Harness(a)
    scfg = H.scfg
    n = int(scfg["measure"]["zeroinit_batch"])
    seed = int(scfg["measure"]["seed"])
    factor = float(scfg["measure"]["zeroinit_noise_factor"])
    idx = list(range(n))
    items = [H.dataset[i] for i in idx]
    rep = {"indices": idx, "samples": [H.key_of(i) for i in idx], "build_s": H.t_build, "overrides": H.overrides,
           "noise_factor": factor}
    released = [condition_item(it, "released") for it in items]
    # the released model twice on the same batch and seed first: the baseline that tells kernel noise from wiring
    rel_out = H.forward(released, seed)
    noise = compare_outputs(rel_out, H.forward(released, seed))
    rep["released_repeat_equal"] = noise["all_equal"]
    rep["released_repeat"] = noise
    try:
        rel_act = H.action_block(released, seed)
        act_noise = compare_outputs(rel_act, H.action_block(released, seed))
        rep["action_block_error"] = None
        rep["released_action_repeat_equal"] = act_noise["all_equal"]
    except Exception as exc:  # noqa: BLE001 - recorded; the loss comparison still stands, the lead decides
        rel_act, act_noise, rep["action_block_error"] = None, None, repr(exc)
    rep["trainable"] = H.install()
    intact = [condition_item(it, "intact") for it in items]
    loss_j = within_noise(rel_out, H.forward(intact, seed), noise, factor)
    rep["loss_compare"] = loss_j
    if rel_act is not None:
        rep["action_block_compare"] = within_noise(rel_act, H.action_block(intact, seed), act_noise, factor)
    # live checks: the audio path and the LoRA path each change the loss once given non-zero weights
    head = H.model.action_head
    core = __import__("stopa_patch").core_model(head)
    g = torch.Generator(device="cpu").manual_seed(seed)
    att = core.blocks[__import__("stopa_patch").audio_blocks(scfg)[0]].stopa_audio_attn   # first listed block
    saved = att.to_out.weight.detach().clone()
    with torch.no_grad():
        att.to_out.weight.copy_((torch.randn(saved.shape, generator=g) * 1e-2).to(saved))
    rep["live_audio"] = exceeds_noise(rel_out, H.forward(intact, seed), noise, factor)
    with torch.no_grad():
        att.to_out.weight.copy_(saved)
    lb = next(m for n_, m in head.model.named_modules() if n_.endswith("blocks.0.self_attn.q") and hasattr(m, "lora_B"))
    wB = lb.lora_B["default"].weight
    savedB = wB.detach().clone()
    with torch.no_grad():
        wB.copy_((torch.randn(savedB.shape, generator=g) * 1e-2).to(savedB))
    rep["live_lora"] = exceeds_noise(rel_out, H.forward(intact, seed), noise, factor)
    with torch.no_grad():
        wB.copy_(savedB)
    if getattr(head.stopa_audio, "feat_projector", None) is not None:
        # the training build (ours, recorded, not part of the pass rule): with a non-zero audio output projection,
        # zeroing the standardised features must move the loss, so the feature path is wired to the attention
        with torch.no_grad():
            att.to_out.weight.copy_((torch.randn(saved.shape, generator=g) * 1e-2).to(saved))
        try:
            with_f = H.forward(intact, seed)
            head.stopa_audio.zero_feats = True
            without_f = H.forward(intact, seed)
        finally:
            head.stopa_audio.zero_feats = False
            with torch.no_grad():
                att.to_out.weight.copy_(saved)
        rep["live_features_recorded_only"] = exceeds_noise(with_f, without_f, noise, factor)
    rep["restored_equal"] = within_noise(rel_out, H.forward(intact, seed), noise, factor)["pass"]
    ok = (loss_j["pass"] and rep["live_audio"] and rep["live_lora"] and rep["restored_equal"]
          and (rel_act is None or rep["action_block_compare"]["pass"]))
    rep["pass_loss_and_live"] = bool(ok)
    rep["action_block_compared"] = rel_act is not None
    C.write_json(Path(a.out) / "zeroinit.json", rep)
    print(f"zeroinit: released repeat bit-identical {noise['all_equal']} (mode: {loss_j['mode']}); "
          f"loss {loss_j['pass']}, action block "
          f"{str(rep['action_block_compare']['pass']) if rel_act is not None else 'NOT COMPARED: ' + str(rep['action_block_error'])}, "
          f"live audio {rep['live_audio']}, live LoRA {rep['live_lora']}, restored {rep['restored_equal']}")
    if not ok:
        return 2
    return 4 if rel_act is None else 0


def cmd_losses(a) -> int:
    extra = [f"interiorgs_data_root={a.data_root}"] if a.data_root else []
    H = Harness(a, extra, eval_dataset=(a.pick == "listed" and a.index_mode == "eval"))
    scfg = H.scfg
    seed = int(scfg["measure"]["seed"])
    meta = Path(a.data_root or H.cfg.interiorgs_data_root)
    if not meta.is_absolute():
        meta = Path(a.wnm3d_root) / meta
    keys = [r["key"] for r in C.converted_episodes(meta / "meta")]
    listed, lrep = None, None
    if a.pick == "listed":
        if not a.steps_file:
            raise SystemExit("--pick listed needs --steps-file")
        listed, idx, lrep = prepare_listed(H, a)
        wanted = {r["episode"] for r in listed}
    else:
        wanted = set(keys) if not a.episodes else {x for x in Path(a.episodes).read_text().split() if x}
    t_scan = time.time()
    if a.pick == "listed":
        picks, seen = None, None
    elif a.pick == "even":
        picks, seen = pick_even_indices(lambda i: H.key_of(i), wanted, int(a.per_episode), int(a.max_scan))
    else:
        picks, seen = pick_indices(lambda i: H.key_of(i), wanted, int(a.per_episode), int(a.max_scan)), None
    t_scan = time.time() - t_scan
    if lrep is not None:
        t_scan = lrep["index_map_s"]
    print(f"[losses] index scan ({a.pick}, up to {a.max_scan} indices): {t_scan:.1f} s")   # untimed before (RUN-train.md)
    rep = {"overrides": H.overrides, "episodes": sorted(wanted), "per_episode": int(a.per_episode), "pick": a.pick,
           "max_scan": int(a.max_scan), "index_scan_s": t_scan}
    if seen is not None:
        rep["distinct_steps_seen"] = seen
    if lrep is not None:
        rep["listed"] = lrep
    if a.trained and a.weights:
        raise SystemExit("give --trained or --weights, not both")
    if a.released:
        conds = ["released"]
    else:
        rep["trainable"] = H.install()
        rep["trained"] = H.load_trained(a.trained) if a.trained else None
        rep["weights"] = H.load_weights(a.weights) if a.weights else None
        conds = list(a.conditions.split(",")) if a.conditions else default_conditions(scfg)
        rep["report_only_conditions"] = [c for c in conds if c in REPORT_ONLY_CONDITIONS]
    if listed is not None:
        samples = [(r["episode"], idx[(r["episode"], r["step"])], r) for r in listed]
    else:
        samples = [(ep, i, None) for ep in sorted(picks) for i in picks[ep]]
    rows = []
    out_path = Path(a.out) / "losses.jsonl"
    with open(out_path, "w", encoding="utf-8") as fh:
        for ep, i, lr in samples:
            item = H.dataset[i]
            key, step = H.key_of(i)
            tag = {}
            if lr is not None:
                if (key, step) != (lr["episode"], lr["step"]):
                    raise RuntimeError(f"index {i} gives {(key, step)}, listed {(lr['episode'], lr['step'])}")
                tag = {"set": lr["set"]}
            for c in conds:
                o = H.forward_cond(item, c, seed + i)
                r = {"episode": ep, "index": i, "step": step, **tag, "condition": c,
                     **{k: float(_np(o[k])) for k in LOSS_KEYS}}
                rows.append(r)
                fh.write(json.dumps(r) + "\n")
    rep["summary_action"] = summarize_losses(rows, "intact", "swapped", "action_loss")
    rep["summary_total"] = summarize_losses(rows, "intact", "swapped", "loss")
    if a.overfit_outcome:
        rep["plan_overfit_outcome"] = overfit_outcome(rep["summary_action"])
        print(json.dumps(rep["plan_overfit_outcome"]))
    C.write_json(Path(a.out) / "losses_summary.json", rep)
    print(json.dumps(rep["summary_action"].get("mean_over_episodes")), json.dumps(rep["summary_action"].get("contrast")))
    if a.overfit_exit:
        if not a.overfit_outcome:
            raise SystemExit("--overfit-exit needs --overfit-outcome")
        return 0 if rep["plan_overfit_outcome"]["intact_below_exchanged"] else 6
    return 0


def batch_digest(batch) -> str:
    """sha256 of the collated model input: every key, array and plain value; another kind of value by its type only."""
    h = hashlib.sha256()
    for k in sorted(batch.keys()):
        v = batch[k]
        h.update(k.encode())
        if hasattr(v, "shape"):
            v = np.ascontiguousarray(_np(v))
            h.update(f"{v.dtype}{v.shape}".encode())
            h.update(v.tobytes())
        else:
            flat = v if isinstance(v, (list, tuple)) else [v]
            plain = all(x is None or isinstance(x, (str, int, float, bool)) for x in flat)
            h.update((repr(v) if plain else type(v).__name__).encode())
    return h.hexdigest()


def read_reference(path, set_name: str, wanted: list, idx: dict, conds: list) -> dict:
    """The rows of an earlier actions.jsonl, refused unless it holds every wanted sample and condition at the same dataset
    index (the inference seed is measure.seed + index)."""
    ref = {(r["episode"], r["step"], r["condition"]): r for r in C.read_jsonl(path) if r["set"] == set_name}
    want = [(e, s, c) for e, s in wanted for c in conds]
    missing = sum(k not in ref for k in want)
    if missing:
        raise SystemExit(f"{path}: {missing} of {len(want)} samples x conditions are not in the reference")
    moved = sum(ref[k]["index"] != idx[k[:2]] for k in want)
    if moved:
        raise SystemExit(f"{path}: {moved} of {len(want)} rows have another dataset index, so another inference seed")
    return ref


def reference_rng_states(reference, n: int):
    """torch's CPU random state before each sample of an earlier --sampler run (the crops and colour changes of the listed
    transforms draw from it), or None when the reference has none (a run without --sampler)."""
    f = Path(reference).parent / RNG_FILE
    if not f.exists():
        return None
    states = np.load(f)
    if len(states) != n:
        raise SystemExit(f"{f}: {len(states)} states, {n} samples")
    return states


def check_against_reference(ref_row: dict, ref_actions, digest: str) -> None:
    if np.abs(np.asarray(ref_row["ref_actions"]) - ref_actions).max() > 1e-6:
        raise SystemExit("the teacher's block differs from the reference's for the same sample")
    if ref_row.get("input_sha256") not in (None, digest):
        raise SystemExit("the model's input differs from the reference's for the same sample")


def server_compile_limits(torch) -> dict:
    """The server's own call before it builds the model (wnm_3d_server.py 749): more compiled versions of the
    scheduler's step are kept. More than 4 steps need more than torch's default of 8, and one_graph then raises."""
    from scripts.inference.wnm_3d_common import configure_torch_dynamo
    configure_torch_dynamo()
    c = torch._dynamo.config
    out = {"recompile_limit": int(c.recompile_limit), "cache_size_limit": int(c.cache_size_limit)}
    if min(out.values()) < 800:
        raise RuntimeError(f"torch's compile limits are {out}, not the server's 800")
    return out


def cmd_actions(a) -> int:
    extra = [f"interiorgs_data_root={a.data_root}"] if a.data_root else []
    arm = None
    if a.sampler:
        import sampler_arms as SA
        arm = SA.arm(SA.load(a.sampler_config), a.sampler)
        os.environ.update(SA.env(arm))
    H = Harness(a, extra, eval_dataset=(a.index_mode == "eval"))
    limits = server_compile_limits(H.torch) if arm is not None else None
    seed = int(H.scfg["measure"]["seed"])
    norm = json.loads(Path(a.action_normalization).read_text(encoding="utf-8"))
    listed, idx, lrep = prepare_listed(H, a)
    chosen = [r for r in listed if r["set"] == a.set]
    if not chosen:
        raise SystemExit(f"no listed steps in set {a.set!r}")
    conds = list(a.conditions.split(","))
    rep = {"overrides": H.overrides, "listed": lrep, "set": a.set, "n": len(chosen), "conditions": conds,
           "action_normalization": {"file": str(a.action_normalization), "sha256": C.sha256_file(a.action_normalization)},
           "inference_seed": "measure.seed + index, set as the action head's seed for each call"}
    ref_rows, states, seen = None, None, []
    if a.reference:
        ref_rows = read_reference(a.reference, a.set, [(r["episode"], r["step"]) for r in chosen], idx, conds)
        states = reference_rng_states(a.reference, len(chosen))
        rep["reference"] = {"file": str(a.reference), "sha256": C.sha256_file(a.reference),
                            "cpu_random_states_reused": states is not None}
    rep["trainable"] = H.install()
    rep["weights"] = H.load_weights(a.weights)
    head = H.model.action_head
    if arm is not None:
        rep["sampler"] = SA.check_head(head, arm)
        rep["compile_limits"] = limits
    seed0 = getattr(head, "seed", None)
    rep["release_head_seed"] = seed0
    t0 = time.time()
    n_calls = 0
    with open(Path(a.out) / "actions.jsonl", "w", encoding="utf-8") as fh:
        for n, lr in enumerate(chosen):
            i = idx[(lr["episode"], lr["step"])]
            if states is not None:
                H.torch.set_rng_state(H.torch.from_numpy(states[n].copy()))
            if arm is not None:
                seen.append(H.torch.get_rng_state().numpy().copy())
            item = H.dataset[i]
            key, step = H.key_of(i)
            if (key, step) != (lr["episode"], lr["step"]):
                raise RuntimeError(f"index {i} gives {(key, step)}, listed {(lr['episode'], lr['step'])}")
            batch = H.collator([condition_item(item, "intact")])
            if "action" not in batch:
                raise RuntimeError(f"the collated batch has no 'action' key: {sorted(batch.keys())}")
            ref = decode_nav_delta(_np(batch["action"])[0][:8], norm)
            digest = batch_digest(batch)
            if ref_rows is not None:
                check_against_reference(ref_rows[(lr["episode"], lr["step"], conds[0])], ref, digest)
            for c in conds:
                try:
                    head.seed = seed + i
                    out = H.action_block([condition_item(item, c)], seed + i)
                finally:
                    head.seed = seed0
                n_calls += 1
                pred = decode_nav_delta(_np(out["action_pred"])[0][:8], norm)
                r = {"episode": lr["episode"], "index": i, "step": step, "set": lr["set"], "condition": c,
                     "inference_seed": seed + i, "actions": pred.tolist(), "net_dyaw_rad": float(pred[:, 2].sum()),
                     "ref_actions": ref.tolist(), "ref_net_dyaw_rad": float(ref[:, 2].sum()),
                     "input_sha256": digest}
                fh.write(json.dumps(r) + "\n")
    rep["seconds"] = time.time() - t0
    rep["calls"] = n_calls
    if seen:
        np.save(Path(a.out) / RNG_FILE, np.stack(seen))
    C.write_json(Path(a.out) / "actions_summary.json", rep)
    print(f"[actions] {len(chosen)} samples x {len(conds)} conditions, {n_calls} calls, {rep['seconds']:.1f} s")
    return 0


def cmd_fits(a) -> int:
    import stopa_patch as P
    scfg = C.load_config(a.config)
    expected = None if scfg["train_released_lora_extras"] else P.expected_trainable(scfg)["total"]
    rows = []
    for spec in a.runs:
        name, batch, warm = spec.split(":")
        if not (Path(a.runs_dir) / name).exists() and a.skip_missing:
            continue
        rows.append(fit_row(Path(a.runs_dir) / name, int(batch), int(warm), expected))
    C.write_json(Path(a.out), {"runs": rows, "expected_trainable_total": expected})
    for r in rows:
        fp = r.get("final_peak", {})
        print(r["run"], r["result"], "batch", r["batch"],
              "peak alloc GiB %.1f reserved GiB %.1f" % (fp.get("max_memory_allocated", 0) / 2**30,
                                                         fp.get("max_memory_reserved", 0) / 2**30) if fp else "",
              "median s %.2f" % r["timed_median_s"] if "timed_median_s" in r else "", r.get("why", ""))
    if any(r["result"] == "NOT_OURS" for r in rows):
        print("NOT_OURS: at least one run trained without stop A's change; its numbers are the release's (stop)")
        return 2
    return 0


def cmd_budget(a) -> int:
    """Exit 0: run the step; exit 1: skip it (too close to the hard stop). Several --step budgets add up; with
    --plus-steps N (the training run, RUN-train.md section 7) N steps at the timed median of --run in --fits are added."""
    scfg = C.load_config(a.config)
    sch = scfg["schedule"]
    unknown = [s for s in a.step if s not in sch["budgets_min"]]
    if unknown:
        raise SystemExit(f"unknown step {unknown!r}; known: {sorted(sch['budgets_min'])}")
    need = float(sum(sch["budgets_min"][s] for s in a.step))
    extra = ""
    if a.plus_steps:
        if not (a.fits and a.run):
            raise SystemExit("--plus-steps needs --fits and --run")
        med = timed_median(json.loads(Path(a.fits).read_text(encoding="utf-8")), a.run)
        need += int(a.plus_steps) * med / 60.0
        extra = f" (with {a.plus_steps} steps at {med:.3f} s)"
    name = "+".join(a.step)
    ok, left = enough_time(time.time(), a.stop_at, need, sch["reserve_min"])
    print(f"{'RUN' if ok else 'SKIP'} {name}: {left:.0f} min to the stop, needs {need:.0f}{extra} "
          f"+ reserve {sch['reserve_min']}")
    return 0 if ok else 1


def cmd_value(a) -> int:
    """One config value for the block scripts (RUN-train.md); load_config refuses any value left pending."""
    scfg = C.load_config(a.config, allow_pending=a.allow_pending)
    try:
        v = config_value(scfg, a.key)
    except KeyError:
        if a.default is None:
            raise
        print(a.default)
        return 0
    if v == "pending":      # an Unresolved value reads "pending" too; only reachable with --allow-pending (the dry walk; RUN-train.md section 0)
        print("pending")
        return 0
    print(str(C.exp_path(v)) if a.path else format_value(v))
    return 0


def cmd_steps_for(a) -> int:
    """How many steps of the --run's timed median fit in --minutes (the overfit re-check's step count)."""
    print(steps_within(a.minutes, timed_median(json.loads(Path(a.fits).read_text(encoding="utf-8")), a.run)))
    return 0


def cmd_poses_check(a) -> int:
    """RUN-train.md section 5c: the machine's export against stop D's kept pose files, field by field. Exit 5 on any
    difference or missing file (the block then stops: EXPORT_MISMATCH)."""
    C.add_path(C.HERE)
    from stopd_audio import compare_pose_files
    ids = [x for x in Path(a.ids).read_text(encoding="utf-8").split() if x]
    res = poses_check(ids, a.exported, a.kept, compare_pose_files)
    res["written_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists; not overwritten")
    C.write_json(Path(a.out), res)
    print(f"[poses check] {res['n_ids']} ids; compared {res['n_compared']}; missing exported "
          f"{len(res['missing_exported'])}, kept {len(res['missing_kept'])}; differ {len(res['differ'])}; "
          f"passed {res['passed']}")
    return 0 if res["passed"] else 5


def keys_check(meta_dir, ids) -> dict:
    """The converted dataset's episodes (WNM-3D's converter, meta/episodes.jsonl) against the id list: the same set,
    each once."""
    keys = [r["key"] for r in C.converted_episodes(meta_dir)]
    want = set(ids)
    dup = sorted({k for k in keys if keys.count(k) > 1})
    return {"n_converted": len(keys), "n_ids": len(want), "missing": sorted(want - set(keys)),
            "extra": sorted(set(keys) - want), "duplicates": dup,
            "passed": set(keys) == want and not dup and len(keys) == len(want)}


def ids_check(ids: list, counts: dict, n: int) -> dict:
    """The id list against its own record (train_data.py's counts.json, pool block) and the run's expected count:
    n distinct ids, the record's available count n, and the list's sha256 the record's (when the record holds it)."""
    pool = (counts or {}).get("pool") or {}
    rec_n = (pool.get("available") or {}).get("episodes")
    out = {"n_expected": int(n), "n_ids": len(ids), "n_distinct": len(set(ids)), "counts_available": rec_n}
    out["passed"] = len(ids) == len(set(ids)) == int(n) and rec_n == int(n)
    return out


def cmd_ids_check(a) -> int:
    """RUN-train.md section 5 start: N_IDS (vars.sh) checked against the uploaded id list and counts.json rather than
    trusted. Exit 8 on any difference."""
    p = Path(a.ids)
    ids = [x for x in p.read_text(encoding="utf-8").split() if x]
    counts = json.loads(Path(a.counts).read_text(encoding="utf-8"))
    res = ids_check(ids, counts, a.n)
    want = ((counts.get("pool") or {}).get("available_ids_sha256"))
    res["ids_sha256"] = C.sha256_file(p)
    res["counts_ids_sha256"] = want
    if want is not None and want != res["ids_sha256"]:
        res["passed"] = False
    C.write_json(Path(a.out), res)
    print(f"[ids check] {res['n_ids']} ids ({res['n_distinct']} distinct), counts.json {res['counts_available']}, "
          f"expected {a.n}, sha256 {'matches' if want == res['ids_sha256'] else 'differs or absent'}; passed {res['passed']}")
    return 0 if res["passed"] else 8


def cmd_keys_check(a) -> int:
    """RUN-train.md section 5d: every id converted, none more. Exit 7 otherwise."""
    ids = [x for x in Path(a.ids).read_text(encoding="utf-8").split() if x]
    res = keys_check(Path(a.data_root) / "meta", ids)
    C.write_json(Path(a.out), res)
    print(f"[keys check] converted {res['n_converted']}, ids {res['n_ids']}, missing {len(res['missing'])}, extra "
          f"{len(res['extra'])}, duplicates {len(res['duplicates'])}; passed {res['passed']}")
    return 0 if res["passed"] else 7


def cmd_zeroinit_rule(a) -> int:
    """RUN-train.md section 6b: the zero-init re-check read by the rule as amended 2026-12-06. Exit 0 pass, 2 fail."""
    try:
        tol = float(a.fp32_rel_tol)
    except ValueError:
        raise SystemExit(f"--fp32-rel-tol {a.fp32_rel_tol!r} is not a number (the lead's value; still pending?)")
    d = Path(a.zeroinit_dir)
    rd = lambda n: json.loads((d / n).read_text(encoding="utf-8")) if (d / n).exists() else {}  # noqa: E731
    res = zeroinit_amended(rd("zeroinit.json"), rd("diag.json"), rd("diag_followup.json"), tol)
    C.write_json(Path(a.out), res)
    print("[zero-init rule] " + ZEROINIT_AMENDED_RULE)
    print(f"[zero-init rule] (1) audio only bit-identical {res['part1_audio_only_bit_identical']['pass']}; "
          f"(2) float32 losses within {tol} {res['part2_fp32_losses']['pass']} {res['part2_fp32_losses']['rel_diff']}; "
          f"live checks {res['live_checks']['pass']}; (3) bf16 whole change {res['part3_bf16_whole_change_reported']}")
    print(f"[zero-init rule] {'PASS' if res['pass'] else 'FAIL'}")
    return 0 if res["pass"] else 2


def cmd_adapter(a) -> int:
    from safetensors import safe_open
    import stopa_patch as P
    files = sorted(Path(a.run_dir).glob("*.safetensors"))
    groups, n_bytes, n_params = {}, 0, 0
    for f in files:
        n_bytes += f.stat().st_size
        with safe_open(str(f), "pt") as fh:
            for k in fh.keys():
                t = fh.get_slice(k)
                n = int(np.prod(t.get_shape()))
                g = P.group_of(k)
                groups[g] = groups.get(g, 0) + n
                n_params += n
    rep = {"files": [f.name for f in files], "bytes_on_disk": n_bytes, "parameters": n_params, "by_group": groups}
    C.write_json(Path(a.out), rep)
    print(json.dumps(rep))
    return 0 if files else 1


def cmd_preflight(a) -> int:
    """Every episode the run will sample, checked in the audio store before training (see stopa_runtime.restriction:
    the train ids of the config, or the overfit list given with --only, inside them)."""
    import stopa_patch as P
    import stopa_runtime as R
    scfg = C.load_config(a.config)
    audio_dir = a.audio_dir or ((scfg["audio"].get("store") or {}).get("dir"))
    if not audio_dir:
        raise SystemExit("no audio store: give --audio-dir or set audio.store.dir")
    store = P.AudioStore(audio_dir, P.store_format(scfg))
    if a.ids_file and a.only:
        raise SystemExit("give --ids-file or --only, not both")
    if a.ids_file:
        only, held = R.read_ids(a.ids_file), None
    else:
        only_env = R.read_ids(a.only) if a.only else None
        only, held = R.restriction(scfg, only_env)
    lengths, in_data = {}, set()
    for root in a.data_root:
        for r in C.converted_episodes(Path(root) / "meta"):
            in_data.add(r["key"])
            if r["key"] in lengths:
                raise SystemExit(f"episode {r['key']} is in two data roots")
            if only is None or r["key"] in only:
                lengths[r["key"]] = int(r["length"])
    if held is not None and set(lengths) & held:
        raise SystemExit(f"held-out episodes would be sampled: {sorted(set(lengths) & held)[:5]}")
    t0 = time.time()
    rep = P.preflight_store(store, lengths, **P.store_shapes(scfg))
    rep["seconds"] = time.time() - t0
    rep["config"] = scfg["_path"]
    rep["data_roots"] = list(a.data_root)
    rep["restricted_to"] = None if only is None else len(only)
    rep["restriction_ids_not_in_data"] = None if only is None else sorted(only - in_data)
    if a.out:
        C.write_json(Path(a.out), rep)
    print(f"preflight {'OK' if rep['ok'] else 'FAILED'}: {rep['n_episodes']} episodes, {rep['n_rows']} rows, "
          f"{len(rep['failures'])} failures, {rep['seconds']:.1f} s"
          + ("" if only is None else f"; {len(rep['restriction_ids_not_in_data'])} restricted ids not in the data"))
    for f_ in rep["failures"][:20]:
        print("  FAIL", f_["episode"], f_["why"])
    return 0 if rep["ok"] else 2


def build_parser() -> argparse.ArgumentParser:
    """The command line (built apart from main so the training block test parses the block scripts' exact lines)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def listed_args(p):
        p.add_argument("--index-mode", choices=("eval", "train"), default="eval",
                       help="eval: the dataset built with training false, every step once; train: the sampler's "
                            "indices up to --max-scan")
        p.add_argument("--listed-transforms", choices=("eval", "train"), default=None,
                       help="set the dataset transforms to this mode (default: as the dataset was built)")
        p.add_argument("--metadata", default=None, help="the training run's experiment_cfg/metadata.json, applied")

    def model_args(p):
        p.add_argument("--config", default=None)
        p.add_argument("--wnm3d-root", required=True)
        p.add_argument("--dry-run-log", required=True)
        p.add_argument("--audio-dir", default=None)
        p.add_argument("--out", required=True)

    z = sub.add_parser("zeroinit")
    model_args(z)
    l = sub.add_parser("losses")
    model_args(l)
    l.add_argument("--data-root", default=None, help="another converted dataset (item 6: development episodes)")
    l.add_argument("--episodes", default=None, help="file of Step 2 ids; default every episode of the dataset")
    l.add_argument("--per-episode", type=int, default=4)
    l.add_argument("--max-scan", type=int, default=200000)
    l.add_argument("--released", action="store_true", help="the released model only (item 6)")
    l.add_argument("--trained", default=None, help="a stop A run's output folder (its saved trainable weights)")
    l.add_argument("--weights", default=None, help="one saved trainable safetensors file, loaded strictly")
    l.add_argument("--conditions", default=None,
                   help="default intact,swapped,off (plus feats_zeroed,t1_zeroed with audio.features)")
    l.add_argument("--overfit-outcome", action="store_true", help="item 5: also write the plan's overfit outcome")
    l.add_argument("--overfit-exit", action="store_true",
                   help="with --overfit-outcome: exit 6 unless the plan's outcome is 'intact below exchanged'")
    l.add_argument("--pick", choices=("first", "even", "listed"), default="first",
                   help="first: the first --per-episode indices per episode (stop A); even: --per-episode kept frames "
                        "evenly spaced over the distinct steps seen within --max-scan (M0, RUN-train.md); listed: the "
                        "(episode, step) rows of --steps-file, each at its first dataset index (RUN-targeted.md)")
    l.add_argument("--steps-file", default=None, help="--pick listed: jsonl rows {episode, step, set}")
    listed_args(l)
    ac = sub.add_parser("actions", help="the first action block, intact and exchanged, on listed steps")
    model_args(ac)
    ac.add_argument("--data-root", default=None)
    ac.add_argument("--weights", required=True, help="one saved trainable safetensors file, loaded strictly")
    ac.add_argument("--steps-file", required=True, help="jsonl rows {episode, step, set}")
    ac.add_argument("--set", default="decision", help="the rows of this set only")
    ac.add_argument("--conditions", default="intact,swapped")
    ac.add_argument("--action-normalization", required=True, help="the training run's action_normalization.json")
    ac.add_argument("--max-scan", type=int, default=200000)
    ac.add_argument("--sampler-config", default=None, help="config-sampler-diag.yaml, with --sampler")
    ac.add_argument("--sampler", default=None, help="a sampler of --sampler-config (default: the head's own)")
    ac.add_argument("--reference", default=None, help="an earlier actions.jsonl of the same samples: same dataset index, "
                                                      "same teacher block and, where it was written, same model input")
    listed_args(ac)
    f = sub.add_parser("fits")
    f.add_argument("--config", default=None)
    f.add_argument("--runs-dir", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--skip-missing", action="store_true", help="leave out listed runs that were skipped")
    f.add_argument("runs", nargs="+", help="name:batch:warmup")
    g = sub.add_parser("budget")
    g.add_argument("--config", default=None)
    g.add_argument("--step", required=True, action="append", help="a schedule.budgets_min key (repeatable: summed)")
    g.add_argument("--stop-at", type=float, required=True, help="the hard stop, epoch seconds")
    g.add_argument("--plus-steps", type=int, default=0, help="training steps added at --run's timed median")
    g.add_argument("--fits", default=None, help="fits.json with --plus-steps")
    g.add_argument("--run", default=None, help="the timed run's name in --fits")
    v = sub.add_parser("value", help="print one config value (the block scripts' only way to read the config)")
    v.add_argument("--config", default=None)
    v.add_argument("--key", required=True, help="dotted, e.g. train.max_steps")
    v.add_argument("--default", default=None, help="printed when the config has no such key")
    v.add_argument("--path", action="store_true", help="resolve as a path (relative to the experiment folder)")
    v.add_argument("--allow-pending", action="store_true",
                   help="the dry walk only: read the config although owner's values are pending (printed 'pending')")
    s = sub.add_parser("steps-for", help="steps of --run's timed median that fit in --minutes")
    s.add_argument("--fits", required=True)
    s.add_argument("--run", required=True)
    s.add_argument("--minutes", type=float, required=True)
    pc = sub.add_parser("poses-check", help="the machine's pose export against stop D's kept pose files")
    pc.add_argument("--ids", required=True, help="file of the ids exported")
    pc.add_argument("--exported", required=True, help="export_poses.py --out (holds poses/)")
    pc.add_argument("--kept", required=True, help="folder of stop D's kept pose files <id>.json")
    pc.add_argument("--out", required=True, help="report json (not overwritten)")
    ic = sub.add_parser("ids-check", help="N_IDS against the id list and counts.json")
    ic.add_argument("--ids", required=True)
    ic.add_argument("--counts", required=True)
    ic.add_argument("--n", type=int, required=True)
    ic.add_argument("--out", required=True)
    kc = sub.add_parser("keys-check", help="the converted episodes against the id list")
    kc.add_argument("--data-root", required=True, help="the converted dataset (holds meta/)")
    kc.add_argument("--ids", required=True)
    kc.add_argument("--out", required=True)
    zr = sub.add_parser("zeroinit-rule", help="the zero-init re-check by the rule as amended 2026-12-06")
    zr.add_argument("--zeroinit-dir", required=True, help="holds zeroinit.json, diag.json, diag_followup.json")
    zr.add_argument("--fp32-rel-tol", required=True, help="the lead's tolerance for part (2)")
    zr.add_argument("--out", required=True)
    d = sub.add_parser("adapter")
    d.add_argument("--run-dir", required=True)
    d.add_argument("--out", required=True)
    q = sub.add_parser("preflight")
    q.add_argument("--config", default=None)
    q.add_argument("--audio-dir", default=None, help="the audio store; default audio.store.dir of the config")
    q.add_argument("--data-root", action="append", required=True, help="a converted dataset (repeatable)")
    q.add_argument("--only", default=None, help="the overfit list (STOPA_ONLY_EPISODES of the run)")
    q.add_argument("--ids-file", default=None, help="check exactly these episodes (held-out ids; no restriction)")
    q.add_argument("--out", default=None, help="report json")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if getattr(a, "out", None) and a.cmd in ("zeroinit", "losses", "actions"):
        Path(a.out).mkdir(parents=True, exist_ok=False)
    return {"zeroinit": cmd_zeroinit, "losses": cmd_losses, "actions": cmd_actions, "fits": cmd_fits, "adapter": cmd_adapter,
            "budget": cmd_budget, "preflight": cmd_preflight, "value": cmd_value, "steps-for": cmd_steps_for,
            "poses-check": cmd_poses_check, "zeroinit-rule": cmd_zeroinit_rule,
            "keys-check": cmd_keys_check, "ids-check": cmd_ids_check}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
