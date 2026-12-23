"""How often each candidate for the plumbing gate's rule 2 fails in draws of 10 episodes (PLAN amendment
2026-12-23). Ours, post hoc: written after eval-fs1-r2 and the 10 gate episodes of eval-fs1-r3 were seen. Mac only, saved files
only; counts and shares only in the output (no ids).

    /opt/homebrew/bin/python3.11 closedloop_gate_rules.py --results <main checkout>/.../results --out gate_rules.json

Also the numbers the open-loop bars are set against: the saved first action blocks' error against the teacher in the
trainer's normalised units (mean absolute difference over 8 steps and 3 channels, q01 to q99 = 2), intact and ears exchanged.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path

import numpy as np

import closedloop_plumbing as P
import closedloop_plumbing_look as L
from closedloop_plumbing import BIG_TURN_DEG, STEP_MAX_M, TURN_OVER_DEG

SEED, N, K = 0, 10000, 10
BIG_SHARE = 0.75
Q01, Q99 = (np.array(L.TRAINED[k]) / L.NAV_SCALE for k in ("q01", "q99"))
LEFT_MAX, RIGHT_MAX = math.degrees(Q99[2]), -math.degrees(Q01[2])


def failures(ep: dict) -> dict:
    rng = np.random.default_rng(SEED)
    keys = list(ep)
    deg = [np.degrees(ep[k][0]) for k in keys]
    step = [np.array(ep[k][1]) for k in keys]
    lo, hi = (f * P.TEACHER_STEP_M for f in P.FIRST_STEP_RANGE)
    c = collections.Counter()
    for _ in range(N):
        i = rng.choice(len(keys), K, replace=len(keys) <= K)
        t, s = np.concatenate([deg[j] for j in i]), np.concatenate([step[j] for j in i])
        big = t[np.abs(t) > BIG_TURN_DEG]
        first = float(np.median([step[j][0] for j in i]))
        r = {"left_share_all_above_0.65": (t > 0).mean() > P.LEFT_SHARE_MAX,
             "left_share_big_turns_above_0.75": len(big) > 0 and (big > 0).mean() > BIG_SHARE,
             "a_step_above_0.25_m": s.max() > STEP_MAX_M,
             "a_turn_1.5_deg_beyond_the_trained_limits": t.max() > LEFT_MAX + TURN_OVER_DEG or -t.min() > RIGHT_MAX + TURN_OVER_DEG,
             "median_first_step_outside_the_band": not lo <= first <= hi}
        r["proposed_rule_2"] = (r["a_step_above_0.25_m"] or r["a_turn_1.5_deg_beyond_the_trained_limits"]
                                or r["median_first_step_outside_the_band"])
        c.update(k for k, v in r.items() if v)
        for k in r:
            c.setdefault(k, 0)
    return {"episodes": len(keys), "drawn": K, "with_replacement": len(keys) <= K,
            "share_of_draws_failing": {k: v / N for k, v in sorted(c.items())}}


def open_loop(rows: list, key: str) -> dict:
    d = collections.defaultdict(lambda: ([], []))
    for r in rows:
        d[r["episode"]][0].extend(x[2] for x in r[key])
        d[r["episode"]][1].extend(math.hypot(x[0], x[1]) for x in r[key])
    return dict(d)


def error(rows: list) -> np.ndarray:
    a, b = (np.array([r[k] for r in rows]) for k in ("actions", "ref_actions"))
    return np.abs((a - b) / (Q99 - Q01) * 2).mean((1, 2))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="failure rates of the candidates for the plumbing gate's rule 2")
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    rows = L.rows(a.results / "train-fs1/actions/actions.jsonl")
    intact = [r for r in rows if r["condition"] == "intact"]
    swapped = [r for r in rows if r["condition"] == "swapped"]
    sets = {"teacher_open_loop": open_loop(intact, "ref_actions"), "train_fs1_open_loop_right_decode": open_loop(intact, "actions"),
            "eval_fs1_r3_gate_T": L.episodes(a.results / "eval-fs1-r3/plumbing/runs/T")}
    for c in ("intact", "swapped", "off"):
        sets[f"mis_decoded_eval_fs1_r2_{c}"] = L.episodes(a.results / f"eval-fs1-r2/{c}/runs/T")
    if [(r["episode"], r["step"]) for r in intact] != [(r["episode"], r["step"]) for r in swapped]:
        raise SystemExit("intact and swapped rows do not pair")
    ei, es = error(intact), error(swapped)
    p = np.array([r["actions"] for r in intact]) - np.array([r["actions"] for r in swapped])
    out = {"limits": {"trained_left_deg": LEFT_MAX, "trained_right_deg": RIGHT_MAX, "trained_step_m": float(math.hypot(Q99[0], max(Q99[1], -Q01[1])))},
           "rules": {k: failures(v) for k, v in sets.items()},
           "open_loop_error": {"samples": len(ei), "intact_mean": float(ei.mean()), "intact_median": float(np.median(ei)),
                               "swapped_mean": float(es.mean()),
                               "intact_prediction_against_swapped_prediction_mean": float(np.abs(p / (Q99 - Q01) * 2).mean())}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
