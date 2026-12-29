#!/usr/bin/env python3
"""Heading after 2 m (PLAN.md amendment 2026-12-25): the measure, and the saved-file evidence it was chosen on.

A walk counts as toward when the point where it has covered 2 m lies on the source's side of the starting heading.
A walk that never covers 2 m has no side; `contrast` counts it as not toward and gives the sentence for the outcome.

Run: python3.11 heading_2m.py --results <results> --out <evidence.json>
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "2026-11-26-step2-audio-check" / "src")]

import evalfs1_read as ER  # noqa: E402
import step2lib as s2  # noqa: E402
import teacher_turns as TT  # noqa: E402
from walk_cap import DISTANCE_M, MAX_QUERIES, frame_at  # noqa: E402

GN = "gn-matrix-50a68253/InteriorGS"
DEV = "eval-fs1-r2/intact/runs/T"

BAR = 0.10
ENOUGH = 120
PAIRS = 77
TEACHER_AT = (0.25, 0.5, 1.0, 2.0, 3.0, 4.0)
RUNS = {"a0": "train-dagger/a0/runs/T", "b1": "sampler-diag-v1/B1/runs/T"}


def toward_after(eyes, forward, source_lateral_deg: float, distance_m: float = DISTANCE_M, recovery=()):
    """1 or 0 once the distance is walked, None if it never is."""
    i = frame_at(eyes, distance_m, recovery)
    return None if i is None else toward_at(eyes, forward, source_lateral_deg, i)


def toward_at(eyes, forward, source_lateral_deg: float, i: int) -> int:
    """Whether frame i lies on the source's side of the starting heading."""
    a, b = np.asarray(eyes[0], dtype=np.float64), np.asarray(eyes[i], dtype=np.float64)
    lateral = s2.source_direction(a, np.asarray(forward, dtype=np.float64), np.array([b[0], b[1], a[2]]))["lateral_deg"]
    return TT.toward(lateral, source_lateral_deg)


def contrast(intact: dict, exchanged: dict, scene: dict, wording=None, other: str = "exchanged") -> dict:
    """The primary reading; with wording=sentence_off and other="off", intact against audio off in the second place.

    Values per episode: 1 toward, 0 not, None for a walk that never covered the distance."""
    ids = sorted(intact)
    if ids != sorted(exchanged):
        raise ValueError("the two conditions hold different episodes")
    both = [e for e in ids if intact[e] is not None and exchanged[e] is not None]
    main = ER.scene_boot([(intact[e] or 0) - (exchanged[e] or 0) for e in ids], [scene[e] for e in ids])
    pair = ER.scene_boot([intact[e] - exchanged[e] for e in both], [scene[e] for e in both]) if both else None
    return {"n": len(ids), "reached": {"intact": sum(v is not None for v in intact.values()),
                                       other: sum(v is not None for v in exchanged.values()), "both": len(both)},
            f"intact_minus_{other}": main, "on_pairs_that_reach": pair, "sentence": (wording or sentence)(main, pair, len(ids), len(both))}


def sentence(main: dict, pair, n: int, both: int) -> str:
    few = f"; underpowered, {n} usable starts" if n < ENOUGH else ""
    short = f"; few walks reach 2 m: only {both} of {n} starts do in both, so a miss says little" if both < PAIRS else ""
    wide = "; an effect of the bar's size is not excluded" if main["hi"] >= BAR else ""
    if main["mean"] >= BAR and main["lo"] > 0:
        if pair is not None and pair["lo"] > 0:
            return "passes: the side of the sound moves the heading" + few
        return "bar reached, heading not shown: exchanging the ears changes how often the walk reaches 2 m on the source's side; a change of heading is not shown" + few + short
    if main["hi"] < 0:
        return "does not pass: the walk goes away from the source's side more often with the ears as they are; not a use of the sound as meant" + few + short
    if main["lo"] > 0:
        return "does not pass: a difference below the bar" + wide + few + short
    return "does not pass: no sign after 2 m that the model uses the sound's direction" + wide + few + short


def sentence_off(main: dict, pair, n: int, both: int) -> str:
    if main["lo"] <= 0:
        return "no gain from sound shown"
    if pair is not None and pair["lo"] > 0:
        return "with sound the walk heads to the source's side more often than without"
    return "with sound the walk reaches 2 m on the source's side more often; a change of heading is not shown"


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


def guard(n: int, reach: tuple, effect: float, draws: int = 40000, seed: int = 0) -> dict:
    """Chance to reach the bar, and to reach it with the pairs that reach 2 m in both conditions also above 0."""
    g = np.random.default_rng(seed)
    r = g.random((2, draws, n)) < np.array(reach)[:, None, None]
    t = g.random((2, draws, n)) < np.array([0.5 + effect / 2, 0.5 - effect / 2])[:, None, None]
    d, both = (r[0] & t[0]).astype(float) - (r[1] & t[1]), r[0] & r[1]
    m = d.mean(1)
    bar = (m >= BAR - 1e-12) & (m - 1.96 * d.std(1) / math.sqrt(n) > 0)
    c = both.sum(1)
    p = (d * both).sum(1) / c
    low = p - 1.96 * np.sqrt(((d * d * both).sum(1) / c - p * p) / c)
    return {"bar": round(float(bar.mean()), 3), "bar_and_pairs": round(float((bar & (low > 0)).mean()), 3)}


def raster_toward(row: dict, source_lateral_deg: float, distance_m: float):
    """As toward_after, on a GN-Matrix route: + is left of the starting heading in the world frame."""
    p = np.c_[row["path_raster_world_x"], row["path_raster_world_y"]].astype(np.float64)
    p = p[np.concatenate([[True], np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-9])]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    if s[-1] < distance_m:
        return None
    x, y = (float(np.interp(distance_m, s, p[:, k])) - p[0, k] for k in (0, 1))
    h = math.radians(row["start_facing_heading_degrees"])
    return TT.toward(math.cos(h) * y - math.sin(h) * x, source_lateral_deg)


def development(res: Path) -> dict:
    train, test = (TT.gn_matrix_rows(res / GN / f"InteriorGS_{k}.parquet") for k in ("train_seen", "test_unseen"))
    same = []
    for f in sorted((res / "stopd-v1/export/poses").glob("*.json")):
        frames = json.loads(f.read_text(encoding="utf-8"))["frames"]
        if f.stem in train:
            pair = (raster_toward(train[f.stem], 1.0, DISTANCE_M), toward_after([x["gs_eye"] for x in frames], frames[0]["gs_forward"], 1.0))
            same += [pair[0] == pair[1]] if None not in pair else []
    run = res / DEV
    first = {r["episode_id"]: r for r in ER.jsonl(run / "stope_render_frames.jsonl") if r["frame"] == 0}
    token = {r["episode_id"]: r["tokens_sha256"] for r in ER.jsonl(run / "stope_client_queries.jsonl") if r["query_index"] == 0}
    constant = Counter(token.values()).most_common(1)[0][0]
    sel = [e for e in sorted(first) if abs(first[e]["lateral_deg"]) >= ER.MIN_LAT]
    occ = [e for e in sel if not first[e]["los"]]
    out = {"side_agrees_with_poses_on_training_routes": [int(sum(same)), len(same)], "ids": len(first)}
    for name, keep in (("eligible", sel), ("out_of_sight", occ), ("out_of_sight_live_tokens", [e for e in occ if token[e] != constant])):
        v = [(raster_toward(test[e], first[e]["lateral_deg"], DISTANCE_M), e.rsplit("_", 1)[0]) for e in keep]
        got = [x for x in v if x[0] is not None]
        out[name] = {"starts": len(keep), "teacher_toward_at_2_m": TT.share_block([x[0] for x in got], [x[1] for x in got])}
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
    out = {"what": "PLAN amendment 2026-12-25, heading after 2 m: the evidence on saved files", "teacher": teacher(a.results), "development_starts": development(a.results),
           "train_fs1_walks": {k: walks(a.results / v) for k, v in RUNS.items()},
           "power": {f"n{n}_s{s}": {str(d): round(power(n, s, d), 3) for d in (0.0, 0.10, 0.15, 0.20)}
                     for n in (73, 120, 150, 180) for s in (0.25, 0.35, 0.45)},
           "guard_at_150": {"stops_only_reach_1.0_and_0.8": guard(150, (1.0, 0.8), 0.0), "stops_only_reach_0.8_and_0.65": guard(150, (0.8, 0.65), 0.0),
                            **{f"heading_effect_{d}_reach_0.8_both": guard(150, (0.8, 0.8), d) for d in (0.15, 0.2, 0.3)}}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
