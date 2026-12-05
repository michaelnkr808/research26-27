"""Stop B of the Step 3 plan (PLAN.md section 6, items 1 to 3): pure counting functions, no file access.

Every function here takes rows already read (route A check 3 CSV rows as dicts of strings, Step 2 per-episode
records as dicts) and returns counts or id lists. The file reading and writing is in stopb_counts.py.
"""
from __future__ import annotations

import json
from typing import Dict, Iterable, List, Sequence

import numpy as np

FRAMES = ("identity", "mirror_x", "mirror_y", "mirror_xy")
QS = (0.10, 0.25, 0.50, 0.75, 0.90)


def mirrored_scenes(lines: Iterable[str]) -> set:
    """Route A check 3 rule, as Step 1 summarize.py and Step 2 step2lib.mirrored_scenes: per scenes.jsonl record,
    totals per frame; a scene is possibly mirrored if a mirrored frame has the largest total (max() with identity
    first, so ties go to identity); records with all-zero totals are skipped."""
    out = set()
    for line in lines:
        if not line.strip():
            continue
        r = json.loads(line)
        d = r.get("frame_diag") or {}
        tot = {k: (d.get(k) or {}).get("total", 0) for k in FRAMES}
        if any(tot.values()) and max(tot, key=tot.get) != "identity":
            out.add(r["scene"])
    return out


def episode_id(scene: str, trajectory_id) -> str:
    """GN0's id: '<scene>_<trajectory_id>'."""
    return f"{scene}_{trajectory_id}"


def scene_of(eid: str) -> str:
    return eid.rsplit("_", 1)[0]


def index_rows(rows: Sequence[dict]) -> Dict[str, dict]:
    out = {}
    for r in rows:
        eid = episode_id(r["scene"], r["trajectory_id"])
        if eid in out:
            raise ValueError(f"duplicate id {eid}")
        out[eid] = r
    return out


def quantiles(xs: Sequence[float], qs: Sequence[float] = QS) -> dict:
    """Linear-interpolation quantiles (numpy default) plus n; empty input gives n 0 and no quantiles."""
    xs = np.asarray(list(xs), dtype=np.float64)
    out = {"n": int(xs.size)}
    if xs.size:
        for q in qs:
            out[f"q{int(round(q * 100)):02d}"] = round(float(np.quantile(xs, q)), 3)
        out["max"] = round(float(xs.max()), 3)
    return out


def goal_box(r: dict) -> float:
    return float(r["goal_to_box_horiz_m"])


def eligible(r: dict, mirrored: set, max_goal_box_m: float, visible: str | None) -> bool:
    """S3-10 (i) and (ii): status ok, scene not possibly mirrored, goal point within max_goal_box_m of the target's
    box (inclusive); visible None keeps both, '0' or '1' keeps that visible_primary value only."""
    if r["status"] != "ok" or r["scene"] in mirrored:
        return False
    if visible is not None and r["visible_primary"] != visible:
        return False
    return goal_box(r) <= max_goal_box_m


def ids_with_rows(order: Sequence[str], rows_by_id: Dict[str, dict]) -> List[dict]:
    missing = [e for e in order if e not in rows_by_id]
    if missing:
        raise ValueError(f"{len(missing)} ids not in the check 3 table, first {missing[0]}")
    return [rows_by_id[e] for e in order]


def filter_counts(order: Sequence[str], rows_by_id: Dict[str, dict], mirrored: set, max_goal_box_m: float) -> dict:
    """Counts for one ordered id list: in mirrored scenes, kept by the goal-to-box filter, by visible flag."""
    rows = ids_with_rows(order, rows_by_id)
    out = {"n": len(rows),
           "n_in_mirrored_scenes": sum(r["scene"] in mirrored for r in rows),
           "n_status_not_ok": sum(r["status"] != "ok" for r in rows)}
    for vis, name in ((None, "all"), ("1", "visible"), ("0", "not_visible")):
        sub = [r for r in rows if vis is None or r["visible_primary"] == vis]
        out[name] = {"n": len(sub),
                     "goal_to_box_m": quantiles(goal_box(r) for r in sub if r["status"] == "ok"),
                     "n_kept_by_all_filters": sum(eligible(r, mirrored, max_goal_box_m, None) for r in sub),
                     "n_goal_box_over_max_not_mirrored": sum(r["status"] == "ok" and r["scene"] not in mirrored
                                                             and goal_box(r) > max_goal_box_m for r in sub)}
    return out


def dev_set(order: Sequence[str], rows_by_id: Dict[str, dict], mirrored: set, max_goal_box_m: float,
            n_max: int) -> tuple:
    """S3-12: the ids of order (Step 1's first 1,000 test_unseen ids, in its frozen order) whose target is not
    visible at start, after S3-10 (i) and (ii); the first n_max of them (all if fewer). Returns (dev, n_eligible)."""
    rows = ids_with_rows(order, rows_by_id)
    elig = [e for e, r in zip(order, rows) if eligible(r, mirrored, max_goal_box_m, "0")]
    return elig[:n_max], len(elig)


def test_remainder(rows_by_id: Dict[str, dict], dev: Sequence[str], mirrored: set, max_goal_box_m: float) -> dict:
    """The test set left for the end (S3-12): test_unseen episodes outside every scene holding a development episode;
    counted with and without S3-10's filters, and by visible flag."""
    dev_scenes = {scene_of(e) for e in dev}
    rest = [r for r in rows_by_id.values() if r["scene"] not in dev_scenes]
    kept = [r for r in rest if eligible(r, mirrored, max_goal_box_m, None)]
    return {"n_dev_scenes": len(dev_scenes),
            "n_test_unseen_episodes_in_dev_scenes": len(rows_by_id) - len(rest),
            "n_left_unfiltered": len(rest),
            "n_scenes_left_unfiltered": len({r["scene"] for r in rest}),
            "n_left_after_filters": len(kept),
            "n_left_after_filters_not_visible": sum(r["visible_primary"] == "0" for r in kept),
            "n_left_after_filters_visible": sum(r["visible_primary"] == "1" for r in kept),
            "n_scenes_left_after_filters": len({r["scene"] for r in kept}),
            "n_left_in_mirrored_scenes_after_filters": sum(r["scene"] in mirrored for r in kept)}


def batch_item1(episodes: Sequence[dict]) -> dict:
    """Item 1 on the Step 2 batch: per episode, episode.json (source_inside_other_boxes, n_label_entries) and its
    steps (the step 0 'los' flag, Step 2's ray test), plus the visible_start flag of episode_records.jsonl.
    Each element: {'enclosed': bool, 'los_start': bool, 'ever_los': bool, 'visible_start': bool,
    'n_label_entries': int}. Counts only."""
    out = {"n": len(episodes),
           "n_source_inside_another_box": sum(e["enclosed"] for e in episodes),
           "n_los_at_start": sum(e["los_start"] for e in episodes),
           "n_never_los": sum(not e["ever_los"] for e in episodes),
           "n_label_entries_over_1": sum(e["n_label_entries"] > 1 for e in episodes),
           "crosstab": {}}
    for enc in (True, False):
        for los in (True, False):
            for vis in (True, False):
                k = f"{'enclosed' if enc else 'not_enclosed'}|{'los' if los else 'no_los'}_at_start|" \
                    f"{'visible' if vis else 'not_visible'}_start"
                out["crosstab"][k] = sum(e["enclosed"] == enc and e["los_start"] == los and e["visible_start"] == vis
                                         for e in episodes)
    return out


def wall_time_summary(results: Sequence[dict], rows_by_id: Dict[str, dict], ids: Iterable[str] | None = None) -> dict:
    """Step 1 per-episode wall time and success split by the visible flag (for the closed-loop quote, PLAN
    section 8) and, if ids is given, on those ids only."""
    sel = set(ids) if ids is not None else None
    out = {}
    for vis, name in (("1", "visible"), ("0", "not_visible"), (None, "all")):
        sub = [r for r in results if (sel is None or r["id"] in sel)
               and (vis is None or rows_by_id[r["id"]]["visible_primary"] == vis)]
        w = np.asarray([float(r["wall_s"]) for r in sub], dtype=np.float64)
        out[name] = {"n": len(sub),
                     "wall_s_mean": round(float(w.mean()), 2) if len(sub) else None,
                     "wall_s_median": round(float(np.median(w)), 2) if len(sub) else None,
                     "n_success": int(sum(float(r["success"]) == 1.0 for r in sub))}
    return out
