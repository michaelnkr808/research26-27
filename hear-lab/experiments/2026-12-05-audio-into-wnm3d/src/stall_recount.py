#!/usr/bin/env python3
"""How many of train-fs1's correctly decoded walks reach 2 m when the metres of a stall recovery do not count (PLAN.md note "2026-12-26: backing up is
not walking"). Run: python3.11 stall_recount.py --results <results> --out <results/heading-2m-v1/recovery.json>

These walks were driven before recoveries were logged. A recovery is told by its steps, 0.08 m straight back, at least 3 in a row (GN0 makes 8); a
single one is a step of the walk's own."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import evalfs1_read as ER
import heading_2m as H
import walk_cap as W

STEP_M, WITHIN_M, IN_A_ROW = 0.08, 0.004, 3


def recovery_frames(eyes, forward) -> list:
    """The frames from which a recovery moved the robot."""
    d = np.diff(np.asarray(eyes, dtype=float)[:, :2], axis=0)
    size, ahead = np.linalg.norm(d, axis=1), (d * np.asarray(forward, dtype=float)[:-1, :2]).sum(1)
    at = np.flatnonzero((np.abs(size - STEP_M) < WITHIN_M) & (ahead < -0.5 * size))
    runs = np.split(at, np.flatnonzero(np.diff(at) > 1) + 1)
    return [int(k) for r in runs if len(r) >= IN_A_ROW for k in r]


def recount(run: Path) -> dict:
    frames, queries = defaultdict(dict), defaultdict(list)
    for r in ER.jsonl(run / "stope_client_frames.jsonl"):
        frames[r["episode_id"]][int(r["frame"])] = r
    for r in ER.jsonl(run / "stope_client_queries.jsonl"):
        queries[r["episode_id"]].append(int(r["frame_index"]))
    lateral = {r["episode_id"]: r["lateral_deg"] for r in ER.jsonl(run / "stope_render_frames.jsonl") if r["frame"] == 0}
    out = {"walks": len(frames), "reach_2_m": {"counted": 0, "not_counted": 0}, "queries_needed": {"counted": [], "not_counted": []}, "with_recovery_before_2_m": 0, "side_changes": 0}
    for e, by in frames.items():
        f = [by[k] for k in sorted(by)]
        eyes, ahead = [x["eye"] for x in f], f[0]["forward"]
        back = recovery_frames(eyes, [x["forward"] for x in f])
        at = {}
        for name, skip in (("counted", ()), ("not_counted", back)):
            i = W.frame_at(eyes, W.DISTANCE_M, skip)
            used = None if i is None else sum(q < i for q in queries[e])
            if used is not None and used <= W.MAX_QUERIES:
                at[name] = i
                out["reach_2_m"][name] += 1
                out["queries_needed"][name].append(used)
        if "counted" in at:
            out["with_recovery_before_2_m"] += any(k < at["counted"] for k in back)
        if len(at) == 2:
            out["side_changes"] += H.toward_at(eyes, ahead, lateral[e], at["counted"]) != H.toward_at(eyes, ahead, lateral[e], at["not_counted"])
    out["queries_needed"] = {k: sorted(v) for k, v in out["queries_needed"].items()}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    rep = {"what": "train-fs1's correctly decoded walks: how many reach 2 m when the metres of a stall recovery count and when they do not", "runs": {k: recount(a.results / v) for k, v in H.RUNS.items()},
           "guard_at_150_reach_0.775": {str(d): H.guard(150, (0.775, 0.775), d) for d in (0.15, 0.2, 0.3)}, "guard_at_150_reach_0.8": {str(d): H.guard(150, (0.8, 0.8), d) for d in (0.15, 0.2, 0.3)}}
    a.out.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
