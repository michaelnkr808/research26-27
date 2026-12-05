"""Stop C of Step 3: the pure parts (no RLR, no scene files), tested on the Mac.

PLAN.md section 6 "Stop C" and the amendment of 2026-12-05, change 2 (the stop rule). Every value comes from
../config-stopc.yaml; nothing here is tuned. What each function does and where its rule comes from:

- occluded-step unit (amendment, "Unit"): a step without line of sight (Step 2's ray test, the "los" field of
  render_audio.py's steps.jsonl) whose source is at least min_lateral_deg off the median plane (Step 2's lateral
  rule, its config direction_check.min_lateral_deg). "Correct" is Step 2's: the cue side equals the true side; a step
  where the estimate finds no side (cue_side 0) counts as not correct.
- selection (amendment, "Episodes"): Step 2's frozen order, the first ids until target episodes have at least one
  counted occluded step, at most the first cap ids. The order's first 12 ids are Step 2's batch episodes.
- the share and its interval (amendment, "Uncertainty"): pooled over episodes (sum of correct steps over sum of
  steps), a percentile bootstrap over episodes with n_boot resamples.
- the rule (amendment, "Rule"): upper bound below the bar: fail; point share at or above the bar: pass; otherwise
  not settled. Applied to the two renders Step 3 could use without a deviation (indirect sound on, with and without
  S3-9's mesh rule); indirect off is reported with the same numbers as a deviation, outside the rule.
- the R1 cue reading (PLAN section 6 "Stop C", "Read"): median |ILD| on lateral files (the encoder check README
  item 7: lateral = not within 10 degrees of straight ahead or behind), off against on, "clearly larger" = at least
  ratio times.
Ours (choices the plan does not fix, marked in config-stopc.yaml): the bootstrap seed, the percentile method, the
paired resampling (one set of resampled episodes for every render), and the order of the rule's checks.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

NO_SIDE = 0
FAIL, PASS, NOT_SETTLED = "fail", "pass", "not_settled"


# ----------------------------------------------------------------------------- the occluded-step unit
def is_occluded_counted(step: Mapping, min_lateral_deg: float) -> bool:
    """No line of sight and the source at least min_lateral_deg off the median plane (Step 2's lateral rule)."""
    return (not bool(step["los"])) and abs(float(step["lateral_deg"])) >= float(min_lateral_deg)


def cue_kind(step: Mapping) -> str:
    """'right', 'wrong' or 'no_cue' (Step 2's occlusion breakdown)."""
    c = int(step["cue_side"])
    if c == NO_SIDE:
        return "no_cue"
    return "right" if c == int(step["true_side"]) else "wrong"


def is_correct(step: Mapping) -> bool:
    """Step 2's rule: the cue side equals the true side; no side found = not correct."""
    return cue_kind(step) == "right"


def unit_mask(steps: Sequence[Mapping], min_lateral_deg: float) -> List[bool]:
    return [is_occluded_counted(s, min_lateral_deg) for s in steps]


def count_steps(steps: Sequence[Mapping], mask: Sequence[bool]) -> Dict[str, int]:
    """Counts over the masked steps: n, correct, and the three cue kinds."""
    if len(steps) != len(mask):
        raise ValueError(f"{len(steps)} steps but a mask of {len(mask)}")
    out = {"n": 0, "correct": 0, "right": 0, "wrong": 0, "no_cue": 0}
    for s, m in zip(steps, mask):
        if not m:
            continue
        k = cue_kind(s)
        out["n"] += 1
        out[k] += 1
        out["correct"] += int(k == "right")
    return out


def check_same_path(a: Sequence[Mapping], b: Sequence[Mapping], tol_deg: float = 1e-6) -> Optional[str]:
    """None when two renders of one episode have the same steps (same step numbers and the same source direction
    at each), else what differs. The renders share one pose export, so anything else is an error."""
    if len(a) != len(b):
        return f"{len(a)} steps against {len(b)}"
    for x, y in zip(a, b):
        if int(x["step"]) != int(y["step"]):
            return f"step numbers {x['step']} and {y['step']}"
        if abs(float(x["lateral_deg"]) - float(y["lateral_deg"])) > tol_deg:
            return f"step {x['step']}: lateral {x['lateral_deg']} against {y['lateral_deg']}"
        if int(x["true_side"]) != int(y["true_side"]):
            return f"step {x['step']}: true side {x['true_side']} against {y['true_side']}"
    return None


# ----------------------------------------------------------------------------- selection
def select_episodes(order: Sequence[str], n_occluded_counted: Mapping[str, int], target: int, cap: int,
                    skip_failed: bool = False) -> dict:
    """Walk the order from its start, at most cap ids; keep each id with at least one counted occluded step; stop
    when target ids are kept. An id of the scanned prefix with no count (its render failed) stops the selection
    unless skip_failed (the lead's call on the machine), and is then listed."""
    if target < 1 or cap < 1:
        raise ValueError("target and cap must be positive")
    if len(set(order)) != len(order):
        raise ValueError("the order repeats an id")
    selected, failed, scanned = [], [], 0
    for eid in list(order)[:cap]:
        if len(selected) >= target:
            break
        scanned += 1
        if eid not in n_occluded_counted:
            if not skip_failed:
                raise SystemExit(f"STOP: no render record for {eid} (position {scanned - 1}); run again with "
                                 f"--skip-failed only after the lead says so")
            failed.append(eid)
            continue
        if int(n_occluded_counted[eid]) >= 1:
            selected.append(eid)
    return {"selected": selected, "n_selected": len(selected), "n_scanned": scanned,
            "last_scanned": list(order)[scanned - 1] if scanned else None, "failed_skipped": failed,
            "target": int(target), "cap": int(cap), "reached_target": len(selected) >= target,
            "positions": {eid: list(order).index(eid) for eid in selected}}


# ----------------------------------------------------------------------------- share and bootstrap
def pooled_share(n: Sequence[int], k: Sequence[int]) -> Optional[float]:
    n_tot = int(np.sum(n))
    return float(np.sum(k)) / n_tot if n_tot else None


def bootstrap_indices(n_episodes: int, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n_episodes) resampled episode indices, drawn with replacement. One draw is shared by every render
    and split, so their intervals are paired (ours)."""
    rng = np.random.default_rng(int(seed))
    return rng.integers(0, int(n_episodes), size=(int(n_boot), int(n_episodes)))


def bootstrap_interval(n: Sequence[int], k: Sequence[int], idx: np.ndarray, ci: float) -> Optional[List[float]]:
    """Percentile interval of the pooled share over resampled episodes. A resample whose episodes hold no step
    has no share and is left out (counted in the result's caller via bootstrap_dropped)."""
    n, k = np.asarray(n, dtype=np.float64), np.asarray(k, dtype=np.float64)
    if n.shape != k.shape or n.ndim != 1:
        raise ValueError("n and k must be 1-d and the same length")
    if idx.size and idx.max() >= len(n):
        raise ValueError("resample indices do not match the episodes")
    if n.sum() == 0:
        return None
    nn, kk = n[idx].sum(axis=1), k[idx].sum(axis=1)
    ok = nn > 0
    shares = kk[ok] / nn[ok]
    a = (1.0 - float(ci)) / 2.0
    return [float(np.quantile(shares, a)), float(np.quantile(shares, 1.0 - a))]


def bootstrap_dropped(n: Sequence[int], idx: np.ndarray) -> int:
    return int((np.asarray(n, dtype=np.float64)[idx].sum(axis=1) == 0).sum())


def rule_outcome(point: Optional[float], upper: Optional[float], bar: float) -> Optional[str]:
    """The amendment's rule, checked in its written order: upper bound below the bar, fail; point share at or above
    the bar, pass; otherwise not settled. None when there is no step."""
    if point is None or upper is None:
        return None
    if upper < bar:
        return FAIL
    if point >= bar:
        return PASS
    return NOT_SETTLED


def combined_reading(outcomes: Mapping[str, Optional[str]], plain: str = "indirect_on",
                     mesh_rule: str = "mesh_rule") -> dict:
    """What the amendments say follows from the two candidate renders' outcomes. Wording from the amendment of
    2026-12-05 (change 2); "only one passes" includes the other being not settled (PLAN amendment "stop C build
    choices", item b). 'both_pass' and 'neither passes, at least one not settled' go to the owner as they are."""
    a, b = outcomes.get(plain), outcomes.get(mesh_rule)
    if a == FAIL and b == FAIL:
        return {"label": "both_fail", "text": "in these renders the out-of-sight steps mostly carry no correct side "
                "cue; loudness and presence remain. No training is asked for until the owner decides: go on with "
                "the question read as loudness and presence; change the sound engine's settings as a stated "
                "deviation (for example indirect off, if that render passes); or stop."}
    if a == PASS and b == PASS:
        return {"label": "both_pass", "text": "both renders pass; no stop. Which setting Step 3 uses (S3-9) is read "
                "from the descriptive part and goes to the owner."}
    if a == PASS and b != PASS:
        return {"label": "only_plain_passes", "text": "only the render without S3-9's mesh rule passes: that setting "
                "is used, without the mesh rule."}
    if b == PASS and a != PASS:
        return {"label": "only_mesh_rule_passes", "text": "only the render with S3-9's mesh rule passes: that setting "
                "is used, with the mesh rule."}
    return {"label": "not_settled", "text": "neither candidate render passes and at least one is not settled (point "
            "share below the bar, upper bound at or above it): reported, and the owner is asked before training."}


# ----------------------------------------------------------------------------- R1 cue reading
def r1_pick(scene_rows: Iterable[Mapping], level: str, set_name: str, length_s: float, n: int) -> List[str]:
    """The first n uids, in sorted order, of one level, set and length of the encoder check's scenes.jsonl."""
    u = sorted(r["uid"] for r in scene_rows
               if r["level"] == level and r["set"] == set_name and float(r["length_s"]) == float(length_s))
    if len(u) < n:
        raise SystemExit(f"STOP: only {len(u)} scenes of {level} {set_name} {length_s} s, {n} asked")
    return u[:n]


def is_lateral(azimuth_deg: float, exclude_deg: float) -> bool:
    """Scored for left/right: not within exclude_deg of straight ahead (0) or straight behind (180); exactly
    exclude_deg away is scored. The rule of the encoder check's readout.lr_scorable (README item 7's "lateral"),
    restated here because readout.py imports torch, which the render environment does not have."""
    a = abs(((float(azimuth_deg) + 180.0) % 360.0) - 180.0)
    return exclude_deg <= a <= 180.0 - exclude_deg


def sign(x: float) -> int:
    return 0 if x == 0 or (isinstance(x, float) and math.isnan(x)) else (1 if x > 0 else -1)


def ild_summary(rows: Sequence[Mapping], exclude_deg: float, column: str = "ild_db_all") -> dict:
    """On the lateral rows: median |ILD| and its quartiles, the share with the azimuth's sign, the share under 1 dB,
    and the high-band time difference at exactly 0 (the encoder check README item 7's measures)."""
    lat = [r for r in rows if is_lateral(float(r["azimuth_deg"]), exclude_deg)]
    vals = np.array([float(r[column]) for r in lat], dtype=np.float64)
    vals = vals[~np.isnan(vals)] if len(vals) else vals
    out = {"n_rows": len(rows), "n_lateral": len(lat), "column": column}
    if len(vals) == 0:
        return dict(out, median_abs_db=None)
    a = np.abs(vals)
    same = sum(sign(float(r[column])) == sign(float(r["azimuth_deg"])) for r in lat)
    out.update({"median_abs_db": float(np.median(a)), "q1_abs_db": float(np.quantile(a, 0.25)),
                "q3_abs_db": float(np.quantile(a, 0.75)), "max_abs_db": float(a.max()),
                "share_under_1db": float(np.mean(a < 1.0)), "n_sign_as_azimuth": int(same),
                "share_sign_as_azimuth": same / len(lat)})
    if lat and "itd_ms_high_phat" in lat[0]:
        out["n_itd_high_phat_zero"] = int(sum(float(r["itd_ms_high_phat"]) == 0.0 for r in lat))
    if lat and "itd_ms_low_phat" in lat[0]:
        out["n_itd_low_phat_sign_as_azimuth"] = int(sum(sign(float(r["itd_ms_low_phat"])) == sign(float(r["azimuth_deg"]))
                                                        for r in lat))
    return out


def ild_reading(median_on: Optional[float], median_off: Optional[float], ratio: float) -> dict:
    """PLAN section 6 'Stop C', 'Read': off clearly larger (median at least ratio times on's) -> the small cue comes
    from the indirect sound at these settings; otherwise from elsewhere (the head, the geometry), stated as a limit."""
    if median_on is None or median_off is None or median_on <= 0:
        return {"label": "not_readable", "ratio_off_on": None}
    r = median_off / median_on
    if r >= ratio:
        return {"label": "indirect_sound", "ratio_off_on": r, "text": "the small level cue comes from the indirect "
                "sound at these settings: the owner chooses between keeping SoundSpaces 2.0's settings and a "
                "deviation, before any Step 3 data"}
    return {"label": "elsewhere", "ratio_off_on": r, "text": "the small level cue comes from elsewhere (the head, "
            "the geometry); stated as a limit"}
