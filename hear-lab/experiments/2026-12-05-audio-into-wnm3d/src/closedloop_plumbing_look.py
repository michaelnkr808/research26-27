"""A descriptive look at eval-fs1-r3's failed plumbing gate (LOG 2026-12-23 eval-fs1-r3; PLAN amendment 2026-12-22 item 4).
Ours, post hoc, no bar and not a reading: the statistics were chosen after the gate failed. Mac only, saved files only,
counts and quantiles only in the output (no ids).

    /opt/homebrew/bin/python3.11 closedloop_plumbing_look.py --results <main checkout>/.../results --out look.json

turns: per pass, the frame turns' quantiles, the left share at several smallest turn sizes, an episode bootstrap of the
gate's left share. draws: the gate's left share over random draws of 10 episodes from the open-loop predictions, from
the teacher (train-fs1's 544 decision samples) and from the mis-decoded eval-fs1-r2 pass. limits: the largest executed
step and turns against what the two sets of action statistics allow. chunks: the client log's chunk translation per
query and what follows it. sampler: the sampling settings the closed-loop server and the open-loop test logged.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
import statistics
from pathlib import Path

import numpy as np

from closedloop_plumbing import LEFT_SHARE_MAX, rows, turn

SEED, N = 0, 10000
CUTS = (0.0, 0.25, 0.5, 1.0, 2.0)
STOP_M = 0.15
TRAINED = {"q01": [-0.40965691208839417, -0.5942389369010925, -0.8680955767631531],
           "q99": [0.6129789352416992, 0.5993204712867737, 0.8204044699668884]}
RELEASE = {"q01": [-0.6557483077049255, -0.8707880973815918, -1.104737639427185],
           "q99": [1.4973504543304443, 0.861659824848175, 1.2756091356277466]}
NAV_SCALE = 4.0
SAMPLER = re.compile(r"WNM-3D full inference: .*?(steps=\S+) model_forwards=\d+ \S+ (cfg=\S+) (dit_cache=\S+)")
QUERY = re.compile(r"step=(\d+) request_frames=\d+.*chunk_translation=([\d.]+)m chunk_stop=(\w+)")


def episodes(run: Path) -> dict:
    by = collections.defaultdict(dict)
    for r in rows(run / "stope_client_frames.jsonl"):
        by[r["episode_id"]][r["frame"]] = r
    out = {}
    for e, f in by.items():
        ks = [k for k in range(1, max(f) + 1) if k in f and k - 1 in f]
        out[e] = ([turn(f[k - 1]["forward"], f[k]["forward"]) for k in ks],
                  [math.dist(f[k]["eye"][:2], f[k - 1]["eye"][:2]) for k in ks])
    return out


def share(ts) -> float:
    return sum(t > 0 for t in ts) / len(ts)


def draws(groups: list, k: int, replace: bool) -> dict:
    rng = np.random.default_rng(SEED)
    left = np.array([sum(t > 0 for t in g) for g in groups])
    n = np.array([len(g) for g in groups])
    s = []
    for _ in range(N):
        i = rng.choice(len(groups), k, replace=replace)
        s.append(left[i].sum() / n[i].sum())
    return {"episodes": len(groups), "pooled": float(left.sum() / n.sum()), "drawn": k,
            "q025_q50_q975": [float(x) for x in np.quantile(s, [0.025, 0.5, 0.975])],
            "share_of_draws_above_limit": float(np.mean(np.array(s) > LEFT_SHARE_MAX))}


def turns(ep: dict) -> dict:
    deg = [math.degrees(t) for ts, _ in ep.values() for t in ts]
    cut = {}
    for c in CUTS:
        a, b = sum(t > c for t in deg), sum(t < -c for t in deg)
        cut[str(c)] = {"n": a + b, "left_share": a / (a + b)}
    return {"frame_steps": len(deg), "deg_q05_q25_q50_q75_q95": [float(x) for x in np.quantile(deg, [.05, .25, .5, .75, .95])],
            "mean_deg": statistics.mean(deg), "left_share_of_turns_larger_than_deg": cut,
            "episode_bootstrap": draws([ts for ts, _ in ep.values()], len(ep), True)}


def limits(ep: dict) -> dict:
    def allowed(s):
        return {"dx_m": s["q99"][0] / NAV_SCALE, "left_deg": math.degrees(s["q99"][2] / NAV_SCALE),
                "right_deg": math.degrees(s["q01"][2] / NAV_SCALE)}
    deg = [math.degrees(t) for ts, _ in ep.values() for t in ts]
    return {"largest_step_m": max(p for _, ps in ep.values() for p in ps), "largest_left_deg": max(deg),
            "largest_right_deg": min(deg), "trained_statistics_allow": allowed(TRAINED),
            "release_statistics_allow": allowed(RELEASE)}


def chunks(run: Path) -> dict:
    per = []
    for log in sorted(run.glob("launch_*/client.log")):
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            if "Reset Complete for Episode" in line:
                per.append([])
            m = QUERY.search(line)
            if m:
                per[-1].append(float(m[2]))
    by = collections.defaultdict(list)
    for q in per:
        for i, c in enumerate(q):
            by[i].append(c)
    later = [c for q in per for c in q[1:]]
    return {"queries": sum(map(len, per)), "largest_m": max(max(q) for q in per),
            "after_the_first_query": {"n": len(later), "below_0.15_m": sum(c < STOP_M for c in later)},
            "by_query": {str(i): {"n": len(v), "median_m": statistics.median(v), "below_0.15_m": sum(c < STOP_M for c in v)}
                         for i, v in sorted(by.items()) if i < 6}}


def sampler(files) -> dict:
    c = collections.Counter()
    for f in files:
        c.update(" ".join(m) for m in SAMPLER.findall(f.read_text(encoding="utf-8", errors="replace")))
    return dict(c)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="descriptive look at eval-fs1-r3's failed plumbing gate")
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    t_run = a.results / "eval-fs1-r3/plumbing/runs/T"
    z_run = a.results / "eval-fs1-r3/recheck/runs/Z0"
    old = episodes(a.results / "eval-fs1-r2/intact/runs/T")
    t, z = episodes(t_run), episodes(z_run)
    ol = [r for r in rows(a.results / "train-fs1/actions/actions.jsonl") if r["condition"] == "intact"]
    model, teacher = collections.defaultdict(list), collections.defaultdict(list)
    for r in ol:
        model[r["episode"]] += [x[2] for x in r["actions"]]
        teacher[r["episode"]] += [x[2] for x in r["ref_actions"]]
    path = [sum(math.hypot(x[0], x[1]) for x in r["actions"]) for r in ol]
    ref = [sum(math.hypot(x[0], x[1]) for x in r["ref_actions"]) for r in ol]
    out = {"turns": {"T": turns(t), "Z0": turns(z), "mis_decoded_T_same_ids": turns({e: old[e] for e in t})},
           "draws_of_10_episodes": {
               "open_loop_predictions": draws(list(model.values()), 10, False),
               "teacher": draws(list(teacher.values()), 10, False),
               "mis_decoded_closed_loop": draws([ts for ts, _ in old.values()], 10, False),
               "mis_decoded_closed_loop_first_40_frames": draws([ts[:40] for ts, _ in old.values()], 10, False)},
           "limits": {"T": limits(t), "mis_decoded_T_same_ids": limits({e: old[e] for e in t})},
           "chunks": {"T": chunks(t_run), "Z0": chunks(z_run),
                      "open_loop": {"n": len(path), "median_m": statistics.median(path),
                                    "below_0.15_m": sum(p < STOP_M for p in path),
                                    "teacher_median_m": statistics.median(ref), "teacher_smallest_m": min(ref)}},
           "sampler": {"closed_loop_T": sampler(t_run.glob("launch_*/server.log")),
                       "closed_loop_Z0": sampler(z_run.glob("launch_*/server.log")),
                       "open_loop_train_fs1": sampler([a.results / "train-fs1/blocks/tactions.log"])}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
