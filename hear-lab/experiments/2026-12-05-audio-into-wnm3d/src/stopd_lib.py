"""Stop D of Step 3: the pure parts (numpy only; no RLR, no torch, no encoder), tested on the Mac.

PLAN.md section 6 "Stop D" and the amendments of 2026-12-05 "stop D design" (the two-draw subset, the host check, the
settings, the S3-4 clarification), "stop D choices" (cross-fitting, size, balanced accuracy, probe (b)), "stop D size
and reading" (the four-label reading) and "stop D keep and overlap". Every value comes from ../config-stopd.yaml.

What each part does and where its rule comes from:
- windows (S3-4, S3-7): the source frame of each frame the converter keeps (range(0, n, 3)); Step 2's clip with the
  start pose's response before step 0 (the pre-roll), so every window is all audio; one 10.08 s window per kept frame,
  ending after that frame's own 0.1 s step ("frame_step_end"). The same rules as stop A's stopa_audio.py (merged with
  PR #167; restated here, and test_stopd checks that they agree).
- the gain (S3-6): one gain for every window, the 99th percentile of the windows' two-ear RMS put at -20 dBFS.
- the bins (S3-5): per-frame features over the window -> 10 bins of 1 s, the oldest frames dropped, newest last
  (T1: 252 frames at 25 per second, 2 dropped; the references: 1,009 frames at 100 per second, 9 dropped).
- the folds ("stop D choices"): two-fold cross-fitting over InteriorGS scenes, seeded (crossfit_folds, built on
  split_scenes); each fold is scored by the probes trained on the other, so every scene is tested once.
- the step sets: line of sight and occluded steps (Step 2's ray test on the plain mesh, as stop C), each with the
  source at least 20 degrees off the median plane (Step 2's lateral rule).
- the measures: left/right accuracy, plain and balanced (the mean of the left and right steps' accuracies), with a
  scene bootstrap over all scenes and the majority-side share beside (lr_block).
- the readings: section 6's bars (the encoder check's R1 bars, probe (a)) and the occluded-step reading on balanced
  accuracy with probe (b) as the headline: carries / does not (weakly above guessing) / partly above guessing / not
  distinguishable from guessing, void on the one-channel point estimate; mechanical.
Ours (choices the plan does not fix, marked in config-stopd.yaml): the fold seed and rounding, and the outcome labels'
names in code.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

FORMS = ("newest", "mean10")
FEATURES = ("t1", "ild_ipd", "ild")
INPUTS = ("two_ear", "swapped", "one_channel")


# ----------------------------------------------------------------------------- windows (S3-4, S3-7)
def kept_frames(n_poses: int, stride: int) -> List[int]:
    """Source (10 fps) frame index of each frame the converter keeps: range(0, n, stride) (WNM-3D converter line 377)."""
    if int(stride) < 1 or int(n_poses) < 0:
        raise ValueError("stride must be positive and n_poses non-negative")
    return list(range(0, int(n_poses), int(stride)))


def preroll_steps(window_s: float, fps: float) -> int:
    """Steps of the start pose before step 0, so that the window of frame 0 is all audio: ceil(window * fps)."""
    return int(math.ceil(float(window_s) * float(fps) - 1e-9))


def window_samples(window_s: float, sr: int) -> int:
    n = float(window_s) * int(sr)
    if abs(n - round(n)) > 1e-6:
        raise ValueError(f"window {window_s} s is not a whole number of samples at {sr} Hz")
    return int(round(n))


def window_end_sample(frame: int, preroll: int, step_samples: int, rule: str) -> int:
    """End (exclusive) of the window of source frame 'frame' in the pre-rolled clip.
    frame_step_end: after the frame's own 0.1 s step (the audio heard at the pose the frame shows);
    frame_start: at the frame's start (only audio heard at earlier poses)."""
    if rule == "frame_step_end":
        return (int(preroll) + int(frame) + 1) * int(step_samples)
    if rule == "frame_start":
        return (int(preroll) + int(frame)) * int(step_samples)
    raise ValueError(f"unknown window end rule {rule!r}")


def cut_window(clip: np.ndarray, end: int, n: int) -> np.ndarray:
    clip = np.asarray(clip)
    if clip.ndim != 2 or end - n < 0 or end > clip.shape[1]:
        raise ValueError(f"window [{end - n}, {end}) outside the clip of shape {clip.shape}")
    return clip[:, end - n: end]


def preroll_irs(irs: Sequence[np.ndarray], preroll: int) -> list:
    """The start pose's response repeated 'preroll' times, then every step's response (Step 2's synthesize input)."""
    irs = list(irs)
    if not irs:
        raise ValueError("no impulse response")
    return [irs[0]] * int(preroll) + irs


def preroll_offset(start_offset: int, preroll: int, step_samples: int) -> int:
    """Source sample the pre-rolled clip starts at, so that sample preroll * N + j of it is sample j of Step 2's clip."""
    return int(start_offset) - int(preroll) * int(step_samples)


def rms_both_dbfs(x: np.ndarray) -> float:
    """RMS over both channels and the whole window, in dB re full scale 1.0 (the encoder check's rms_both)."""
    x = np.asarray(x, dtype=np.float64)
    r = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
    return 20.0 * math.log10(r) if r > 0 else float("-inf")


def fixed_gain_db(window_dbfs: Sequence[float], target_dbfs: float, percentile: float) -> dict:
    """S3-6: one gain for every window, putting the given percentile of the windows' two-ear RMS at target_dbfs."""
    v = np.asarray([w for w in window_dbfs if w is not None and np.isfinite(w)], dtype=np.float64)
    if len(v) == 0:
        raise ValueError("no finite window level")
    p = float(np.percentile(v, float(percentile)))
    return {"gain_db": float(target_dbfs) - p, "percentile": float(percentile), "level_at_percentile_dbfs": p,
            "target_dbfs": float(target_dbfs), "n_windows": int(len(v)), "n_silent": int(len(window_dbfs) - len(v)),
            "min_dbfs": float(v.min()), "median_dbfs": float(np.median(v)), "max_dbfs": float(v.max())}


def bin_frames(frames: np.ndarray, n_bins: int, frames_per_bin: int) -> np.ndarray:
    """S3-5: (T, D) per-frame features -> (n_bins, D): the oldest T - n_bins * frames_per_bin frames dropped, then the
    mean of each run of frames_per_bin frames, oldest bin first (newest last)."""
    f = np.asarray(frames)
    need = int(n_bins) * int(frames_per_bin)
    if f.ndim != 2 or f.shape[0] < need:
        raise ValueError(f"features of shape {f.shape} have fewer than {need} frames")
    kept = f[f.shape[0] - need:].astype(np.float64)
    return kept.reshape(int(n_bins), int(frames_per_bin), f.shape[1]).mean(axis=1).astype(np.float32)


def form(tokens: np.ndarray, which: str) -> np.ndarray:
    """(n, n_bins, D) binned features -> (n, D): 'newest' = the last bin; 'mean10' = the mean of all bins."""
    t = np.asarray(tokens)
    if t.ndim != 3:
        raise ValueError(f"tokens must be (n, bins, D), got {t.shape}")
    if which == "newest":
        return t[:, -1, :]
    if which == "mean10":
        return t.astype(np.float64).mean(axis=1).astype(np.float32)
    raise ValueError(which)


# ----------------------------------------------------------------------------- host check (amendment item 3)
def host_check(sha256_found: Optional[str], sha256_reference: str) -> dict:
    """The standing rule: the host reproduces Step 2 episode 0710_841546_440's _two_ear.wav bit for bit, or is not used."""
    ok = sha256_found is not None and sha256_found == sha256_reference
    return {"passed": bool(ok), "found": sha256_found, "reference": sha256_reference,
            "text": "host reproduces the reference render" if ok else
            "HOST MISMATCH: this host does not reproduce the reference render; it is not used (the run stops)"}


# ----------------------------------------------------------------------------- render failures
def allowed_failures(failed: Mapping[str, str], allowed_text: str) -> dict:
    """The amendment's rule, written before rendering: an episode whose render fails with Step 2's ear-clipping error
    (scene geometry, before any sound; stop C found two in the first 100 ids) is left out and listed; any other
    failure stops the run."""
    left_out = {e: m for e, m in failed.items() if allowed_text in str(m)}
    other = {e: m for e, m in failed.items() if allowed_text not in str(m)}
    return {"left_out": left_out, "other": other, "ok": not other}


# ----------------------------------------------------------------------------- split (section 6; amendment item 2)
def split_scenes(scenes: Iterable[str], forced_test: Iterable[str], test_share: float, seed: int) -> dict:
    """Room-disjoint halves over scenes. The forced scenes go to the test half first; the test half is filled up to
    round(test_share * n) scenes from a seeded permutation of the other scenes (sorted first, so the draw depends only
    on the scene set and the seed). If the forced scenes alone exceed that, the test half is the forced scenes."""
    sc = sorted(set(scenes))
    forced = sorted(set(forced_test))
    missing = [s for s in forced if s not in sc]
    if missing:
        raise ValueError(f"forced test scenes not among the scenes: {missing[:3]}")
    n_test = int(round(float(test_share) * len(sc)))
    others = [s for s in sc if s not in forced]
    rng = np.random.default_rng(int(seed))
    perm = [others[i] for i in rng.permutation(len(others))]
    extra = max(0, n_test - len(forced))
    test = sorted(forced + perm[:extra])
    train = sorted(s for s in sc if s not in set(test))
    return {"train": train, "test": test, "forced_test": forced, "n_scenes": len(sc), "n_test_target": n_test,
            "seed": int(seed), "test_share": float(test_share)}


# ----------------------------------------------------------------------------- step sets
def is_lateral(lateral_deg: float, min_lateral_deg: float) -> bool:
    """Step 2's lateral rule: the source at least min_lateral_deg off the median plane."""
    return abs(float(lateral_deg)) >= float(min_lateral_deg)


def step_set(rows: Sequence[Mapping], which: str, min_lateral_deg: float) -> np.ndarray:
    """Boolean mask: 'los' = line of sight and lateral (section 6's counted steps); 'occluded' = no line of sight and
    lateral (stop C's unit); 'occluded_any' = no line of sight (any direction); 'los_any' = line of sight."""
    los = np.array([bool(r["los"]) for r in rows], dtype=bool)
    lat = np.array([is_lateral(r["lateral_deg"], min_lateral_deg) for r in rows], dtype=bool)
    if which == "los":
        return los & lat
    if which == "occluded":
        return (~los) & lat
    if which == "occluded_any":
        return ~los
    if which == "los_any":
        return los
    raise ValueError(which)


def majority_side_share(true_side: Sequence[int]) -> Optional[float]:
    """Share of the more common true side: what a probe that always names that side would score (descriptive)."""
    t = np.asarray(true_side)
    t = t[t != 0]
    if len(t) == 0:
        return None
    left = float(np.mean(t > 0))
    return max(left, 1.0 - left)


def first_wavefront_values(rows: Sequence[Mapping]) -> np.ndarray:
    """Step 2's first-wavefront estimate per step: 1 when its side equals the true side, else 0 (no side = 0)."""
    return np.array([1.0 if int(r["cue_side"]) != 0 and int(r["cue_side"]) == int(r["true_side"]) else 0.0
                     for r in rows], dtype=np.float64)


# ----------------------------------------------------------------------------- two-draw agreement (amendment item 2)
def side_of(az) -> np.ndarray:
    """+1 left (azimuth above 0), -1 right (the encoder check's readout.side)."""
    a = (np.asarray(az, dtype=float) + 180.0) % 360.0 - 180.0
    return np.where(a > 0, 1, -1)


def probe_side_agreement(pred1: np.ndarray, pred2: np.ndarray) -> np.ndarray:
    """Per step, the share of probe seeds whose predicted side is the same for the two draws. pred*: (S, n) degrees."""
    p1, p2 = np.atleast_2d(pred1), np.atleast_2d(pred2)
    if p1.shape != p2.shape:
        raise ValueError(f"shapes {p1.shape} and {p2.shape}")
    return (side_of(p1) == side_of(p2)).mean(axis=0)


def wavefront_agreement(cue1: Sequence[int], cue2: Sequence[int]) -> np.ndarray:
    """Per step, 1 when the first-wavefront estimate's side is the same in both draws (no side in both counts as the
    same, as the noise test counted its 648 of 1,169)."""
    a, b = np.asarray(cue1, dtype=int), np.asarray(cue2, dtype=int)
    if a.shape != b.shape:
        raise ValueError("different step counts")
    return (a == b).astype(np.float64)


# ----------------------------------------------------------------------------- readings
def _g(d, *path):
    for p in path:
        if d is None:
            return None
        d = d.get(p) if isinstance(d, dict) else None
    return d


def section6_reading(two_ear: Optional[dict], swapped: Optional[dict], one_channel: Optional[dict], bars: Mapping) -> dict:
    """Section 6's bars for one feature and form, on the line-of-sight steps (the encoder check's R1 rule and its
    choices): two-ear left/right lower bound >= two_ear_lr_lower_min, ears exchanged flip (point) >= swapped_flip_min,
    one-channel left/right (point) <= one_channel_lr_max. Arguments are score dicts (readout.score_azimuth) or None."""
    a, b, c = _g(two_ear, "lr", "lo"), _g(swapped, "flip_share", "mean"), _g(one_channel, "lr", "mean")
    parts = {"two_ear_lr_lower": a, "swapped_flip": b, "one_channel_lr": c}
    if a is None or b is None or c is None:
        return {"passed": None, "parts": parts, "note": "a measure is missing"}
    ok = {"two_ear_lr_lower": a >= bars["two_ear_lr_lower_min"], "swapped_flip": b >= bars["swapped_flip_min"],
          "one_channel_lr": c <= bars["one_channel_lr_max"]}
    return {"passed": all(ok.values()), "parts": parts, "ok": ok}


def section6_outcome(t1: Mapping[str, Optional[bool]], refs: Mapping[str, Mapping[str, Optional[bool]]]) -> dict:
    """Section 6's 'Read', mechanically. t1: {form: passed}; refs: {ref_name: {form: passed}}.
    T1 passes on the newest bin: pass. Fails on the newest bin, passes on the 10-bin mean: the owner chooses between W1
    and longer bins. Fails on both: per-step T1 does not carry the side under S3-4 to S3-6. Beside a T1 fail: a reference
    passing on the same form reads the fail as the encoder's on these paths; no reference passing reads it first as the
    renders' (ours: 'a reference passes' = at least one of the two)."""
    n, m = t1.get("newest"), t1.get("mean10")
    if n is None or (n is False and m is None):
        label, text = "not_readable", "a measure is missing"
    elif n:
        label, text = "pass", "T1 binned per query carries the side on these paths; training may be planned"
    elif m:
        label, text = "newest_fails_mean_passes", ("fail on the newest bin, pass on the 10-bin mean: the owner chooses "
                                                   "between W1 (one pooled vector) and longer bins before training")
    else:
        label, text = "fail", ("per-step T1 does not carry the side under S3-4 to S3-6; training is not asked for until "
                               "the owner decides (another tap, another window, or stopping Step 3)")
    blame = {}
    for f in FORMS:
        if t1.get(f) is False:
            rp = [r for r, v in refs.items() if v.get(f) is True]
            blame[f] = ("encoder" if rp else "renders_first", rp)
    return {"label": label, "text": text, "t1_fail_read_as": blame}


def crossfit_folds(scenes: Iterable[str], seed: int) -> dict:
    """Two-fold cross-fitting over scenes (planning's choice, amendment 'stop D choices'): the scenes, sorted, are cut
    into two halves by a seeded permutation (split_scenes with no forced scene); fold 0 is one half, fold 1 the other.
    Each fold's windows are scored by the probe trained on the other fold, so every scene is tested once."""
    sp = split_scenes(scenes, [], 0.5, seed)
    fold = {s: 0 for s in sp["test"]}
    fold.update({s: 1 for s in sp["train"]})
    return {"fold_of_scene": fold, "folds": [sorted(sp["test"]), sorted(sp["train"])], "seed": int(seed),
            "n_scenes": sp["n_scenes"]}


def side_correct(true_az, preds) -> np.ndarray:
    """Per step, the share of probe seeds whose predicted side equals the true side. preds: (seeds, n) azimuths."""
    t = side_of(true_az)
    p = np.asarray(preds, dtype=float)
    if p.ndim == 1:
        p = p[None, :]
    return (side_of(p) == t[None, :]).mean(axis=0) if p.shape[1] else np.zeros(0)


def lr_block(true_az, preds, scenes: Sequence[str], resamples: int, level: float, seed: int) -> dict:
    """Left/right accuracy on a step set, plain (the mean over steps) and balanced (the mean of the left steps' and the
    right steps' accuracies: a constant guess scores 0.50 whatever the imbalance), each the mean over probe seeds per
    step, with an interval from a bootstrap over scenes (the encoder check's resampling: multinomial scene counts, the
    quantile interval); the majority-side share beside (what a constant guess of the more common side scores, plain)."""
    corr = side_correct(true_az, preds)
    t = side_of(true_az)
    n = len(corr)
    if n == 0:
        return {"n": 0}
    uniq, inv = np.unique(np.asarray(scenes), return_inverse=True)
    S = len(uniq)
    isL, isR = (t > 0).astype(float), (t < 0).astype(float)
    cL = np.bincount(inv, weights=corr * isL, minlength=S)
    cR = np.bincount(inv, weights=corr * isR, minlength=S)
    nL = np.bincount(inv, weights=isL, minlength=S)
    nR = np.bincount(inv, weights=isR, minlength=S)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(S, np.full(S, 1.0 / S), size=int(resamples)).astype(float)
    a = (1.0 - level) / 2.0

    def ci(point, boots):
        b = boots[~np.isnan(boots)]
        if len(b) == 0 or point is None:
            return {"mean": point, "lo": None, "hi": None}
        lo, hi = np.quantile(b, [a, 1.0 - a])
        return {"mean": float(point), "lo": float(lo), "hi": float(hi), "half_width": float(hi - lo) / 2.0}

    with np.errstate(invalid="ignore", divide="ignore"):
        plain_b = (counts @ (cL + cR)) / (counts @ (nL + nR))
        bl, br = counts @ cL / (counts @ nL), counts @ cR / (counts @ nR)
        bal_b = 0.5 * (bl + br)
    both = nL.sum() > 0 and nR.sum() > 0
    bal = 0.5 * (cL.sum() / nL.sum() + cR.sum() / nR.sum()) if both else None
    return {"n": int(n), "n_scenes": int(S), "n_left": int(nL.sum()), "n_right": int(nR.sum()),
            "plain": ci(float(corr.mean()), plain_b), "balanced": ci(bal, bal_b if both else np.array([np.nan])),
            "majority_side_share": float(max(nL.sum(), nR.sum()) / n)}


def occluded_reading(two_ear: Optional[dict], one_channel: Optional[dict], rule: Mapping) -> dict:
    """The amendment's occluded-step reading for one feature, form and probe. two_ear and one_channel: lr_block dicts of
    the same probe on the same steps. The measure is rule['metric'] ('balanced', planning's choice, or 'plain'); the
    interval is the run's own scene-clustered bootstrap interval, its half-width reported beside. In this order (planning,
    amendment "stop D size and reading"): lower 95 % bound >= carries_lower_min: 'carries'; upper bound <= not_upper_max:
    'does_not', named 'does_not_weakly_above_guessing' when the lower bound is also above guess_level (0.50); lower
    bound > guess_level: 'partly_above_guessing'; otherwise the interval contains 0.50:
    'not_distinguishable_from_guessing' (this also covers "no information" when the interval is too wide for
    'does_not' to be reachable). Void unless the one-channel figure of the same measure is at most one_channel_max: its point
    estimate (one_channel_test 'point', planning's choice) or its upper bound ('upper'). The one-channel interval, the
    plain accuracy and the majority-side share are reported beside."""
    metric = rule.get("metric", "balanced")
    if metric not in ("balanced", "plain"):
        raise ValueError(f"metric must be balanced or plain, got {metric!r}")
    test = rule["one_channel_test"]
    if test not in ("point", "upper"):
        raise ValueError(f"one_channel_test must be point or upper, got {test!r}")
    acc = (two_ear or {}).get(metric)
    one = (one_channel or {}).get(metric)
    out = {"metric": metric, "two_ear": acc, "one_channel": one, "one_channel_test": test,
           "one_channel_value": _g(one, "mean" if test == "point" else "hi"),
           "plain_two_ear": (two_ear or {}).get("plain"), "majority_side_share": (two_ear or {}).get("majority_side_share"),
           "n": (two_ear or {}).get("n"), "n_scenes": (two_ear or {}).get("n_scenes"), "rule": dict(rule),
           "half_width": (float(acc["hi"] - acc["lo"]) / 2.0 if _g(acc, "lo") is not None and _g(acc, "hi") is not None else None)}
    one_v = out["one_channel_value"]
    if _g(acc, "mean") is None or acc.get("lo") is None or acc.get("hi") is None or one_v is None:
        return dict(out, label="not_readable", note="no occluded step scored, or an interval or the one-channel figure is missing")
    if one_v > float(rule["one_channel_max"]):
        return dict(out, label="void", text=("one-channel left/right is above the bar on the same steps: the reading "
                                             "is void (the side could come from something other than the two ears)"))
    if acc["lo"] >= float(rule["carries_lower_min"]):
        return dict(out, label="carries", text="T1 carries the side behind obstacles")
    if acc["hi"] <= float(rule["not_upper_max"]):
        if acc["lo"] > float(rule.get("guess_level", 0.5)):
            return dict(out, label="does_not_weakly_above_guessing",
                        text=("does not (weakly above guessing): the upper bound is at most 0.60 and the lower bound above 0.50"))
        return dict(out, label="does_not", text="it does not; behind obstacles the model has loudness and presence")
    if acc["lo"] > float(rule.get("guess_level", 0.5)):
        return dict(out, label="partly_above_guessing", text="partly, above guessing: the owner decides")
    return dict(out, label="not_distinguishable_from_guessing",
                text=("not distinguishable from guessing: the interval contains 0.50 (this covers 'no information' when "
                      "the interval is too wide for 'does not' to be reachable)"))


def level_summary(values: Sequence[float]) -> dict:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=np.float64)
    if len(v) == 0:
        return {"n": 0}
    q = np.quantile(v, [0.0, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0])
    return {"n": int(len(v)), "min": float(q[0]), "p01": float(q[1]), "q1": float(q[2]), "median": float(q[3]),
            "q3": float(q[4]), "p99": float(q[5]), "max": float(q[6])}
