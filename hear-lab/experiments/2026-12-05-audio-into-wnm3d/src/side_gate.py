#!/usr/bin/env python3
"""The decision-step gate on the held-out new walks: how many steps it has and how often its reading 5 would come out (PLAN.md amendment "2026-12-26: the source beside or behind", item 7).

  side_gate.py --results <results> --starts <side-probe-inputs/starts.jsonl> --out <gate.json>     (counts only, no ids)

Simulated: every held-out scene and walk borrows a scene and an episode of train-fs1's 544 decision steps, with their differences
(intact minus exchanged) in order, so steps of one walk stay as alike as they were there. "effect" 1 is train-fs1's own mean difference.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import targeted_read as T

STRIDE, RUNS, RESAMPLES, SEED = 3, 1000, 400, 20261226


def blind_steps(row: dict) -> int:
    """Kept frames of a walk before the source is in the picture."""
    end = row["frames"] if row["in_picture_from"] is None else row["in_picture_from"]
    return len(range(0, end, STRIDE))


def saved(path: Path) -> tuple:
    """train-fs1's differences: scene to a list of episodes, and their mean."""
    by = defaultdict(dict)
    for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()):
        if r["set"] == "decision":
            by[r["episode"], r["step"]][r["condition"]] = r["action_loss"]
    out = defaultdict(lambda: defaultdict(list))
    for (e, _), v in sorted(by.items()):
        out[e.rsplit("_", 1)[0]][e].append(v["intact"] - v["swapped"])
    scenes = [[np.array(x) for x in eps.values()] for eps in out.values()]
    return scenes, float(np.mean(np.concatenate([x for eps in scenes for x in eps])))


def chance(walks: dict, n_scenes: int, effect: float, source: list, mean: float, rng) -> dict:
    """How often reading 5 comes out on n_scenes of the scenes, and the usual number of steps."""
    five, steps, names = 0, [], sorted(walks)
    for _ in range(RUNS):
        d, s = [], []
        for k in rng.permutation(len(names))[:n_scenes]:
            eps = source[rng.integers(len(source))]
            for n in walks[names[k]]:
                x = eps[rng.integers(len(eps))]
                d.append(x[(rng.integers(len(x)) + np.arange(n)) % len(x)] - (1 - effect) * mean)
                s += [k] * n
        five += T.read_five(np.concatenate(d), s, {"resamples": RESAMPLES, "level": 0.95, "seed": int(rng.integers(1 << 30))})["step"] == 5
        steps.append(len(s))
    return {"scenes": n_scenes, "steps_median": int(np.median(steps)), "effect": effect, "chance_of_reading_5": round(five / RUNS, 3)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for k in ("results", "starts", "out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    a = ap.parse_args(argv)
    held = [r for r in map(json.loads, a.starts.read_text(encoding="utf-8").splitlines()) if r["set"] == "heldout"]
    source, mean = saved(a.results / "train-fs1" / "targeted" / "losses.jsonl")
    rng = np.random.default_rng(SEED)
    out = {"what": "the gate before the loop on the held-out new walks, geometry and a simulation; no model run", "train_fs1_mean_difference": mean, "sets": {}}
    for name, parts, times in (("(i) beside and behind", ("beside", "behind to one side"), 1), ("(ii) beside only, the same walks", ("beside",), 1), ("(ii) beside only, twice the walks", ("beside",), 2)):
        walks = defaultdict(list)
        for r in held:
            if r["part"] in parts:
                walks[r["scene"]] += [blind_steps(r)] * times
        n = [x for v in walks.values() for x in v]
        out["sets"][name] = {"walks": len(n), "scenes": len(walks), "steps": sum(n), "walks_with_one_step": sum(x == 1 for x in n), "steps_per_walk_median": float(np.median(n)),
                             "simulated": [chance(walks, k, e, source, mean, rng) for k in (len(walks), 10, 8, 6) for e in (0.0, 1.0, 2.0)]}
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
