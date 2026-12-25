#!/usr/bin/env python3
"""Heading after 2 m (PLAN.md amendment 2026-12-25): the measure, and the saved-file evidence it was chosen on.

A walk counts as toward when the point where it has covered 2 m lies on the source's side of the starting heading.
An episode that never covers 2 m counts as not toward.

Run: python3.11 heading_2m.py --results <results> --out <evidence.json>
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "2026-11-26-step2-audio-check" / "src")]

import evalfs1_read as ER  # noqa: E402
import step2lib as s2  # noqa: E402
import teacher_turns as TT  # noqa: E402

DISTANCE_M = 2.0
MAX_QUERIES = 8
BAR = 0.10
TEACHER_AT = (0.25, 0.5, 1.0, 2.0, 3.0, 4.0)
RUNS = {"a0": "train-dagger/a0/runs/T", "b1": "sampler-diag-v1/B1/runs/T"}


def frame_at(eyes, distance_m: float):
    """Index of the first frame at or beyond the walked distance, or None."""
    xy = np.asarray(eyes, dtype=np.float64)[:, :2]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    return int(np.searchsorted(s, distance_m)) if s[-1] >= distance_m else None


def toward_after(eyes, forward, source_lateral_deg: float, distance_m: float = DISTANCE_M):
    """1 or 0 once the distance is walked, None if it never is."""
    i = frame_at(eyes, distance_m)
    if i is None:
        return None
    a, b = np.asarray(eyes[0], dtype=np.float64), np.asarray(eyes[i], dtype=np.float64)
    lateral = s2.source_direction(a, np.asarray(forward, dtype=np.float64), np.array([b[0], b[1], a[2]]))["lateral_deg"]
    return TT.toward(lateral, source_lateral_deg)


def power(n: int, share: float, effect: float, draws: int = 100000, seed: int = 0) -> float:
    """Chance that the paired difference is at least BAR with a normal 95 % lower bound above 0, episodes independent."""
    x = np.random.default_rng(seed).multinomial(n, [(share + effect) / 2, (share - effect) / 2, 1 - share], size=draws)
    m = (x[:, 0] - x[:, 1]) / n
    low = m - 1.96 * np.sqrt(((x[:, 0] + x[:, 1]) / n - m * m) / n)
    return float(((m >= BAR - 1e-12) & (low > 0)).mean())


def teacher(res: Path) -> dict:
    rows = []
    for f in sorted((res / "stopd-v1/export/poses").glob("*.json")):
        steps = res / "stopd-v1/paths/main/episodes" / f.stem / "steps.jsonl"
        if steps.exists():
            frames = json.loads(f.read_text(encoding="utf-8"))["frames"]
            with open(steps, encoding="utf-8") as h:
                first = json.loads(h.readline())
            rows.append((f.stem.rsplit("_", 1)[0], [x["gs_eye"] for x in frames], frames[0]["gs_forward"],
                         float(first["lateral_deg"]), bool(first["los"])))
    sel = [r for r in rows if abs(r[3]) >= ER.MIN_LAT]
    out = {"routes": len(rows), "eligible": len(sel)}
    for name, keep in (("all", sel), ("out_of_sight", [r for r in sel if not r[4]])):
        out[name] = {}
        for d in TEACHER_AT:
            got = [(toward_after(r[1], r[2], r[3], d), r[0]) for r in keep]
            got = [x for x in got if x[0] is not None]
            out[name][str(d)] = TT.share_block([x[0] for x in got], [x[1] for x in got])
    return out


def walks(run: Path) -> dict:
    frames, queries = defaultdict(dict), defaultdict(list)
    for r in ER.jsonl(run / "stope_client_frames.jsonl"):
        frames[r["episode_id"]][int(r["frame"])] = r["eye"]
    for r in ER.jsonl(run / "stope_client_queries.jsonl"):
        queries[r["episode_id"]].append(int(r["frame_index"]))
    need, capped = [], []
    for e, f in frames.items():
        i = frame_at([f[k] for k in sorted(f)], DISTANCE_M)
        used = len(queries[e]) if i is None else sum(q < sorted(f)[i] for q in queries[e])
        capped.append(min(used, MAX_QUERIES))
        if i is not None:
            need.append(used)
    return {"episodes": len(frames), "reach_2_m": len(need), "queries_needed": sorted(need),
            "mean_queries_when_capped": float(np.mean(capped))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    out = {"what": "PLAN amendment 2026-12-25, heading after 2 m: the evidence on saved files", "teacher": teacher(a.results),
           "train_fs1_walks": {k: walks(a.results / v) for k, v in RUNS.items()},
           "power": {f"n{n}_s{s}": {str(d): round(power(n, s, d), 3) for d in (0.0, 0.10, 0.15, 0.20)}
                     for n in (73, 120, 150, 180) for s in (0.25, 0.35, 0.45)}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
