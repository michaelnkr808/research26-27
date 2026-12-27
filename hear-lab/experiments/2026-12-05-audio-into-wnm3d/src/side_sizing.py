#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import evalfs1_read as ER
import heading_2m as H
import stall_recount as R
import walk_cap as W

ROOMS, ROOMS_WITH_TWO = 193, 69
QUERY_S, EPISODE_S, CONDITIONS = 9.2, 3.7, 3
WHAT = "Chance that the driving test passes, and its hours, by the number of test starts (simulation, no result of a model on these starts)"
SIZES = {"one per room": (ROOMS, 0), "up to two per room": (ROOMS, ROOMS_WITH_TWO), "150 rooms": (150, 0)}


def saved_walks(res: Path) -> dict:
    out = {}
    for name, run in H.RUNS.items():
        frames, queries = defaultdict(dict), defaultdict(list)
        for r in ER.jsonl(res / run / "stope_client_frames.jsonl"):
            frames[r["episode_id"]][int(r["frame"])] = r
        for r in ER.jsonl(res / run / "stope_client_queries.jsonl"):
            queries[r["episode_id"]].append(int(r["frame_index"]))
        used, reach = [], 0
        for e, by in frames.items():
            f = [by[k] for k in sorted(by)]
            eyes = [x["eye"] for x in f]
            i = W.frame_at(eyes, W.DISTANCE_M, R.recovery_frames(eyes, [x["forward"] for x in f]))
            n = len(queries[e]) if i is None else sum(q < i for q in queries[e])
            used.append(min(n, W.MAX_QUERIES))
            reach += i is not None and n <= W.MAX_QUERIES
        out[name] = {"walks": len(used), "reach_2_m": int(reach), "mean_queries": float(np.mean(used))}
    return out


def lower(x, room, rooms: int, keep=None):
    keep = np.ones_like(x) if keep is None else keep.astype(float)
    n = keep.sum(1)
    mean = (x * keep).sum(1) / n
    rest = (x - mean[:, None]) * keep
    by_room = np.zeros((len(x), rooms))
    for j in range(x.shape[1]):
        by_room[:, room[j]] += rest[:, j]
    return mean, mean - 1.96 * np.sqrt((by_room ** 2).sum(1)) / n


def chances(size: tuple, effect: float, reach: float, alike: float, draws: int, seed: int = 0) -> dict:
    rooms, second = size
    room = np.r_[np.arange(rooms), np.arange(second)]
    behind = np.r_[np.arange(rooms) % 2, 1 - np.arange(second) % 2] == 1
    g = np.random.default_rng(seed)
    r, t = g.random((3, draws, len(room))), g.random((3, draws, len(room)))
    same = g.random((draws, second)) < alike
    for u in (r, t):
        u[:, :, rooms:] = np.where(same, u[:, :, :second], u[:, :, rooms:])
    reached = r < reach
    toward = reached & (t < np.array([0.5 + effect / 2, 0.5 - effect / 2, 0.5])[:, None, None])
    ears, sound = (toward[0].astype(float) - toward[k] for k in (1, 2))
    mean, low = lower(ears, room, rooms)
    bar = (mean >= H.BAR - 1e-12) & (low > 0) & (lower(ears, room, rooms, reached[0] & reached[1])[1] > 0)
    full = bar & (lower(sound, room, rooms)[1] > 0) & (lower(sound, room, rooms, reached[0] & reached[2])[1] > 0)
    parts = np.all([lower(ears, room, rooms, np.broadcast_to(p, ears.shape))[1] > 0 for p in (behind, ~behind)], axis=0)
    return {k: round(float(v.mean()), 2) for k, v in (("bar", bar), ("bar_in_both_parts", bar & parts), ("gain_over_silence_too", full), ("gain_over_silence_too_in_both_parts", full & parts))}


def hours(starts: int, queries: float) -> float:
    return round(starts * CONDITIONS * (queries * QUERY_S + EPISODE_S) / 3600, 1)


def sizing(walks: dict, draws: int) -> dict:
    reach = sum(w["reach_2_m"] for w in walks.values()) / sum(w["walks"] for w in walks.values())
    out = {}
    for name, size in SIZES.items():
        n = sum(size)
        out[name] = {"rooms": size[0], "starts": n, "loop_hours": {k: hours(n, w["mean_queries"]) for k, w in walks.items()},
                     "chances": {f"effect_{d}": {f"alike_{a}": chances(size, d, reach, a, draws) for a in ((0.0, 0.5, 1.0) if size[1] else (0.0,))}
                                 for d in (0.0, 0.10, 0.15, 0.20, 0.30)}}
    return {"what": WHAT, "alike": "the share of rooms whose two starts always end the same way", "parts": "beside and behind to one side, half of the starts each", "reach_2_m": reach, "saved_walks": walks, "draws": draws, "sizes": out}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=WHAT)
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--draws", type=int, default=10000)
    a = ap.parse_args(argv)
    rep = sizing(saved_walks(a.results), a.draws)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
