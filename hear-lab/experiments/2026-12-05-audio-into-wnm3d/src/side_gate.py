#!/usr/bin/env python3
"""The decision-step gate on the new walks: how many steps it has and how often its reading 5 would come out (PLAN.md amendment "2026-12-26: the source beside or behind", item 7,
and "2026-12-26: the gate on the development walks").

  side_gate.py --results <results> --starts <side-probe-inputs/starts.jsonl> [--beside <the same drawn with --beside>] --out <gate.json>     (counts only, no ids)
  ... --set development --most 4 --scenes 93 70 55 --out <gate-development.json>                 (that set, at most the first 4 steps of a walk)
  ... --windows <windows.jsonl of the renders> --steps-out <local steps.jsonl>          (after the render: only the steps louder than the hiss, and their list for the gate)

Simulated: every scene and walk of the set borrows a scene and an episode of train-fs1's 544 decision steps, with their differences
(intact minus exchanged) in order, so steps of one walk stay as alike as they were there. The usual borrowed difference is taken out
and "effect" times train-fs1's own mean difference over its steps put in, so 0 is no effect and 1 is the one measured there.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import ear_noise as EN
import targeted_read as T

STRIDE, RUNS, RESAMPLES, SEED = 3, 1000, 400, 20261226


def blind_steps(row: dict) -> int:
    """Kept frames of a walk before the source is in the picture."""
    end = row["frames"] if row["in_picture_from"] is None else row["in_picture_from"]
    return len(range(0, end, STRIDE))


def heard_steps(row: dict, most: int, windows: dict | None) -> list:
    """The decision steps of one walk, at most the first ones; with the renders' windows only those louder than the hiss, none taken for a dropped one."""
    first = range(min(blind_steps(row), most or row["frames"]))
    return [k for k in first if windows is None or EN.audible(windows[row["episode_id"], k])]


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


def usual(source: list) -> float:
    """The mean of a borrowed difference: every scene alike, every episode of a scene alike."""
    return float(np.mean([np.mean([x.mean() for x in eps]) for eps in source]))


def chance(walks: dict, n_scenes: int, effect: float, source: list, mean: float, rng) -> dict:
    """How often reading 5 comes out on n_scenes of the scenes, and the usual number of steps."""
    five, steps, names, off = 0, [], sorted(walks), usual(source)
    for _ in range(RUNS):
        d, s = [], []
        for k in rng.permutation(len(names))[:n_scenes]:
            eps = source[rng.integers(len(source))]
            for n in walks[names[k]]:
                x = eps[rng.integers(len(eps))]
                d.append(x[(rng.integers(len(x)) + np.arange(n)) % len(x)] - off + effect * mean)
                s += [k] * n
        five += T.read_five(np.concatenate(d), s, {"resamples": RESAMPLES, "level": 0.95, "seed": int(rng.integers(1 << 30))})["step"] == 5
        steps.append(len(s))
    return {"scenes": n_scenes, "steps_median": int(np.median(steps)), "effect": effect, "chance_of_reading_5": round(five / RUNS, 3)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for k in ("results", "starts", "out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    ap.add_argument("--beside", type=Path)
    ap.add_argument("--windows", type=Path)
    ap.add_argument("--steps-out", type=Path)
    ap.add_argument("--set", default="heldout", choices=("heldout", "development"))
    ap.add_argument("--most", type=int, default=0)
    ap.add_argument("--scenes", type=int, nargs="+", default=[12, 10, 8, 6])
    a = ap.parse_args(argv)
    held = lambda p: [r for r in map(json.loads, p.read_text(encoding="utf-8").splitlines()) if r["set"] == a.set]
    windows = {(r["episode_id"], r["k"]): r for r in map(json.loads, a.windows.read_text(encoding="utf-8").splitlines())} if a.windows else None
    steps = lambda r: len(heard_steps(r, a.most, windows))
    if a.steps_out:
        if windows is None or a.steps_out.exists():
            raise SystemExit("--steps-out needs --windows and a file that does not exist")
        a.steps_out.write_text("".join(json.dumps({"set": a.set, "episode": r["episode_id"], "scene": r["scene"], "step": k, "part": r["part"]}) + "\n"
                                       for r in held(a.starts) for k in heard_steps(r, a.most, windows)), encoding="utf-8")
    source, mean = saved(a.results / "train-fs1" / "targeted" / "losses.jsonl")
    rng = np.random.default_rng(SEED)
    out = {"what": f"the gate before the loop on the {'held-out' if a.set == 'heldout' else a.set} new walks, geometry and a simulation; no model run", "train_fs1_mean_difference": mean, "borrowed_from": {"scenes": len(source), "episodes": sum(map(len, source))}, "sets": {}}
    for name, rows in (("(i) beside and behind", held(a.starts)), *((("(ii) beside only", held(a.beside)),) if a.beside else ())):
        walks = defaultdict(list)
        for r in rows:
            if steps(r):
                walks[r["scene"]].append(steps(r))
        n = [x for v in walks.values() for x in v]
        out["sets"][name] = {"walks": len(n), "scenes": len(walks), "steps": sum(n), "walks_with_one_step": sum(x == 1 for x in n), "steps_per_walk_median": float(np.median(n)), "steps_beside": sum(steps(r) for r in rows if r["part"] == "beside"),
                             "simulated": [chance(walks, k, e, source, mean, rng) for k in dict.fromkeys(min(n, len(walks)) for n in (len(walks), *a.scenes)) for e in (0.0, 1.0, 2.0)]}
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
