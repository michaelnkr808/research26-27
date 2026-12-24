#!/usr/bin/env python3
"""Post hoc, descriptive: where train-fs1 stops in the closed loop, beside how its training episodes end.

No rule, no bar, no sampler choice. Reads saved files only; writes counts and quantiles, no ids.

  python early_stop_look.py --results RESULTS_DIR --gn-train PARQUET --gn-dev PARQUET --out OUT_JSON
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

import teacher_turns as TT

BLOCK = TT.BLOCK
STOP_M = 0.15
BINS = ((0, 8), (8, 16), (16, 24), (24, 32), (32, 40), (40, 48), (48, 10000))
QUERY = re.compile(r"\[RemoteNav\] step=(\d+) .*chunk_translation=([\d.]+)m")
PASSES = {"B1_S2": "sampler-diag-v1/B1/runs/T", "B2_S1": "sampler-diag-v1/B2/runs/T",
          "released_no_audio_Z0": "sampler-diag-v1/recheck/runs/Z0"}


def rows(p: Path) -> list:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def ids_of(p: Path) -> list:
    return [x.strip() for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def quant(x) -> dict:
    x = np.asarray(list(x), float)
    if not len(x):
        return {"n": 0}
    q = np.quantile(x, [0, 0.25, 0.5, 0.75, 1])
    return {"n": int(len(x)), **{k: round(float(v), 4) for k, v in zip(("min", "q25", "median", "q75", "max"), q)}}


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None

    def rank(x):
        _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
        end = np.cumsum(cnt)
        return ((end - cnt + end - 1) / 2.0)[inv]

    return round(float(np.corrcoef(rank(a), rank(b))[0, 1]), 3)


def chunk_m(a) -> float:
    a = np.asarray(a, float)
    return float(np.hypot(a[:, 0], a[:, 1]).sum())


def by_bin(t, hit) -> dict:
    t, hit = np.asarray(t), np.asarray(hit, bool)
    out = {}
    for lo, hi in BINS:
        m = (t >= lo) & (t < hi)
        out[f"{lo}-{hi - 1}" if hi < 10000 else f"{lo}+"] = {"n": int(m.sum()), "count": int(hit[m].sum())}
    return out


def teacher(exts: dict) -> dict:
    t_all, short, ends, metres = [], [], [], []
    for ext in exts.values():
        last = len(ext) - 1
        metres.append(float(np.linalg.norm(np.diff(ext[:, :2, 3], axis=0), axis=1).sum()))
        for t in range(len(ext)):
            t_all.append(t)
            short.append(chunk_m(TT.nav_actions(ext, t)[:BLOCK]) < STOP_M)
            ends.append(last - t < BLOCK)
    return {"episodes": len(exts), "route_m": quant(metres), "route_steps": quant(len(e) - 1 for e in exts.values()),
            "starts": len(t_all), "first_block_short": int(sum(short)), "first_block_runs_past_the_end": int(sum(ends)),
            "first_block_short_by_step": by_bin(t_all, short), "first_block_runs_past_the_end_by_step": by_bin(t_all, ends)}


def open_loop(path: Path) -> dict:
    r = [x for x in rows(path) if x["condition"] == "intact"]
    m = [chunk_m(x["actions"]) for x in r]
    return {"n": len(r), "short_by_step": by_bin([int(x["step"]) for x in r], [v < STOP_M for v in m])}


def queries(run: Path) -> list:
    per = []
    for log in sorted(run.glob("launch_*/client.log")):
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            if "Reset Complete for Episode" in line:
                per.append([])
            q = QUERY.search(line)
            if q:
                per[-1].append((int(q[1]), float(q[2])))
    return per


def moves(frames: list, chunks: list) -> list:
    f = sorted(frames, key=lambda x: x["frame"])
    p, step = np.array([x["eye"][:2] for x in f], float), [x["step_idx"] for x in f]
    out = []
    for i, (s, asked) in enumerate(chunks):
        end = chunks[i + 1][0] if i + 1 < len(chunks) else float("inf")
        k = [j for j, v in enumerate(step) if s <= v < end]
        if asked >= STOP_M and k:
            out.append((asked, float(np.linalg.norm(np.diff(p[k[0]:k[-1] + 2], axis=0), axis=1).sum())))
    return out


def rollouts(run: Path, routes: dict) -> tuple:
    eps, per = rows(run / "rung1_episodes.jsonl"), queries(run)
    if len(eps) != len(per):
        raise SystemExit(f"{run}: {len(eps)} episodes against {len(per)} in the client's log")
    seen = {}
    for x in rows(run / "stope_client_frames.jsonl"):
        seen.setdefault(x["episode_id"], []).append(x)
    sound = {}
    for x in rows(run / "stope_render_frames.jsonl"):
        sound.setdefault(x["episode_id"], []).append(x)
    out = []
    for e, q in zip(eps, per):
        s = sorted(sound[e["id"]], key=lambda x: x["frame"])
        out.append({"id": e["id"], "stop": e["stop"], "success": e["success"] > 0, "driven": e["path_length"],
                    "left_m": e["distance_to_goal"], "route": routes[e["id"]], "start_straight": s[0]["distance_m"],
                    "end_straight": s[-1]["distance_m"], "los_end": bool(s[-1]["los"]), "chunks": q, "moves": moves(seen[e["id"]], q)})
    own = [r for r in out if r["stop"] in ("chunk_low_translation", "action_near_zero")]
    by_query = {}
    for r in out:
        for i, (_, c) in enumerate(r["chunks"]):
            by_query.setdefault(i, []).append(c)
    rep = {"episodes": len(out), "own_stops": len(own), "successes": sum(r["success"] for r in out),
           "route_m": quant(r["route"] for r in out),
           "own_stop_driven_m": quant(r["driven"] for r in own),
           "own_stop_asked_m": quant(sum(a for a, _ in r["moves"]) for r in own),
           "executed_blocks": sum(len(r["moves"]) for r in out),
           "executed_blocks_moved_less_than_half": sum(m < a / 2 for r in out for a, m in r["moves"]),
           "own_stops_with_such_a_block_before": sum(any(m < a / 2 for a, m in r["moves"]) for r in own),
           "own_stops_with_such_a_block_last": sum(r["moves"][-1][1] < r["moves"][-1][0] / 2 for r in own),
           "own_stop_route_share": quant(r["driven"] / r["route"] for r in own),
           "own_stop_distance_left_m": quant(r["left_m"] for r in own),
           "own_stop_straight_line_to_source_m": quant(r["end_straight"] for r in own),
           "own_stop_source_in_sight": sum(r["los_end"] for r in own),
           "own_stop_at_query": quant(len(r["chunks"]) - 1 for r in own),
           "spearman_driven_with_route": spearman([r["driven"] for r in own], [r["route"] for r in own]),
           "chunks_by_query": {str(i): dict(quant(v), short=int(sum(c < STOP_M for c in v)))
                               for i, v in sorted(by_query.items()) if i < 8}}
    return rep, {r["id"]: r for r in out}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--gn-train", type=Path, required=True)
    ap.add_argument("--gn-dev", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    R = a.results
    train = ids_of(R / "train-split-v2-h20" / "train_ids.txt")
    gn, gn_dev = TT.gn_matrix_rows(a.gn_train), TT.gn_matrix_rows(a.gn_dev)
    exts = {e: TT.collector_ext(json.loads((R / "stopd-v1" / "export" / "poses" / f"{e}.json").read_text(encoding="utf-8")))
            for e in train}
    dev = ids_of(R / "evalfs1-inputs" / "dev_set_ids.txt")
    routes = {e: TT.raster_length(gn_dev[e]) for e in dev}
    rep = {"label": "post hoc, descriptive; no rule and no bar", "short_block_m": STOP_M, "training": teacher(exts),
           "training_route_m_same_source_as_evaluation": quant(TT.raster_length(gn[e]) for e in train),
           "evaluation_279_route_m": quant(routes.values()),
           "open_loop_decision_steps": {s: open_loop(R / "sampler-diag-v1" / "parta" / "actions" / s / "actions.jsonl")
                                        for s in ("S0", "S1", "S2")}, "closed_loop": {}}
    per = {}
    for name, d in PASSES.items():
        rep["closed_loop"][name], per[name] = rollouts(R / d, routes)
    b1, b2, z = (per[k] for k in PASSES)
    metres = [float(np.linalg.norm(np.diff(x[:, :2, 3], axis=0), axis=1).sum()) for x in exts.values()]
    rep["training_routes_no_longer_than"] = {k: {s: {"m": round(v, 3), "share": round(float(np.mean(np.asarray(metres) <= v)), 3)}
                                                 for s, v in (("median_stop", float(np.median([r["driven"] for r in per[k].values()]))),
                                                              ("longest_stop", max(r["driven"] for r in per[k].values())))}
                                             for k in ("B1_S2", "B2_S1")}
    same = sorted(b1)
    rep["same_ids"] = {"n": len(same), "b2_drives_further_than_b1": sum(b2[e]["driven"] > b1[e]["driven"] for e in same),
                       "released_drives_further_than_b1": sum(z[e]["driven"] > b1[e]["driven"] for e in same),
                       "released_drives_further_than_b2": sum(z[e]["driven"] > b2[e]["driven"] for e in same),
                       "spearman_driven_b1_with_b2": spearman([b1[e]["driven"] for e in same], [b2[e]["driven"] for e in same])}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
