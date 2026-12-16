#!/usr/bin/env python3
"""eval-fs1: M1 and M2 read by PLAN S3-14, amendment 2026-12-07 Part B, the 2026-12-08 grid, F4 and amendment 2026-12-14.

  python evalfs1_read.py RUN_DIR OUT_JSON
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

CONDS = ("intact", "swapped", "off")
MIN_LAT = 20.0
BLOCK = 8
SEED = 20261207
RESAMPLES = 10000
LEVEL = 0.95
M1_BAR = 0.15
M2_BAR_PTS = 5


def scene_of(eid: str) -> str:
    return eid.rsplit("_", 1)[0]


def jsonl(p: Path) -> list:
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def net_yaw(yaw_deg, start: int, end: int) -> float:
    return float(sum(wrap180(yaw_deg[i + 1] - yaw_deg[i]) for i in range(start, end)))


def wilson(k: int, n: int, z: float = 1.959963984540054) -> dict:
    if n == 0:
        return {"k": k, "n": n, "rate": None, "lo": None, "hi": None}
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return {"k": k, "n": n, "rate": p, "lo": c - h, "hi": c + h}


def mcnemar_exact(b: int, c: int) -> float:
    m = b + c
    if m == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(m, i) for i in range(k + 1)) / 2.0 ** m
    return min(1.0, 2.0 * tail)


def scene_boot(diffs, scenes) -> dict:
    d = np.asarray(diffs, dtype=float)
    uniq, inv = np.unique(np.asarray(scenes), return_inverse=True)
    S = len(uniq)
    sd = np.bincount(inv, weights=d, minlength=S)
    sn = np.bincount(inv, minlength=S).astype(float)
    rng = np.random.default_rng(SEED)
    counts = rng.multinomial(S, np.full(S, 1.0 / S), size=RESAMPLES).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        boots = (counts @ sd) / (counts @ sn)
    boots = boots[~np.isnan(boots)]
    a = (1.0 - LEVEL) / 2.0
    lo, hi = np.quantile(boots, [a, 1.0 - a])
    return {"mean": float(d.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(d)), "n_scenes": int(S)}


def load(run: Path):
    ids = [x.strip() for x in open(run / "ids.txt", encoding="utf-8") if x.strip()]
    out = {}
    for c in CONDS:
        T = run / c / "runs" / "T"
        eps = defaultdict(list)
        for r in jsonl(T / "rung1_episodes.jsonl"):
            eps[r["id"]].append(r)
        frames = defaultdict(dict)
        for r in jsonl(T / "stope_client_frames.jsonl"):
            frames[r["episode_id"]][int(r["frame"])] = r
        render0 = {}
        for r in jsonl(T / "stope_render_frames.jsonl"):
            if int(r["frame"]) == 0:
                render0.setdefault(r["episode_id"], r)
        q1 = {}
        for r in jsonl(T / "stope_client_queries.jsonl"):
            if int(r["query_index"]) == 1:
                q1.setdefault(r["episode_id"], int(r["frame_index"]))
            if r.get("condition") != c:
                raise SystemExit(f"{c}: a query row says condition {r.get('condition')}")
        out[c] = {"eps": eps, "frames": frames, "render0": render0, "q1": q1}
    return ids, out


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    run, out_path = Path(argv[0]), Path(argv[1])
    ids, D = load(run)
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate ids")
    dup = {c: sorted(e for e, v in D[c]["eps"].items() if len(v) > 1) for c in CONDS}
    extra = {c: sorted(set(D[c]["eps"]) - set(ids)) for c in CONDS}
    missing = {c: sorted(set(ids) - set(D[c]["eps"])) for c in CONDS}
    dropped = sorted(set().union(*missing.values()))
    kept = [e for e in ids if e not in set(dropped)]
    ep = {c: {e: D[c]["eps"][e][-1] for e in kept} for c in CONDS}

    geo = {}
    for e in kept:
        r0 = {c: D[c]["render0"].get(e) for c in CONDS}
        if any(v is None for v in r0.values()):
            raise SystemExit(f"{e}: no render frame 0 in some condition")
        lats = [float(r0[c]["lateral_deg"]) for c in CONDS]
        loss = [bool(r0[c]["los"]) for c in CONDS]
        if max(lats) - min(lats) > 1e-6 or len(set(loss)) != 1:
            raise SystemExit(f"{e}: start geometry differs between conditions {lats} {loss}")
        geo[e] = {"lateral_deg": lats[0], "los": loss[0]}

    first = {c: {} for c in CONDS}
    ends = {c: defaultdict(int) for c in CONDS}
    for c in CONDS:
        for e in kept:
            fr = D[c]["frames"][e]
            last = max(fr)
            if sorted(fr) != list(range(last + 1)):
                raise SystemExit(f"{c} {e}: frames not contiguous")
            yaw = [math.degrees(math.atan2(fr[i]["forward"][1], fr[i]["forward"][0])) for i in range(last + 1)]
            end = min(D[c]["q1"].get(e, last), last)
            ends[c][end] += 1
            first[c][e] = {"net_yaw_deg": net_yaw(yaw, 0, end), "end_frame": end}

    elig = [e for e in kept if abs(geo[e]["lateral_deg"]) >= MIN_LAT]

    def toward(c, e):
        y = first[c][e]["net_yaw_deg"]
        return 1 if (y != 0 and math.copysign(1, y) == math.copysign(1, geo[e]["lateral_deg"])) else 0

    def m1_block(sub):
        r = {"n": len(sub), "n_scenes": len({scene_of(e) for e in sub})}
        for c in CONDS:
            k = sum(toward(c, e) for e in sub)
            r[c] = {"toward": k, "fraction": (k / len(sub)) if sub else None,
                    "zero_yaw": sum(1 for e in sub if first[c][e]["net_yaw_deg"] == 0)}
        for other in ("swapped", "off"):
            if sub:
                diffs = [toward("intact", e) - toward(other, e) for e in sub]
                r[f"intact_minus_{other}"] = scene_boot(diffs, [scene_of(e) for e in sub])
        return r

    m1 = m1_block(elig)
    m1["by_los_at_start"] = {"los": m1_block([e for e in elig if geo[e]["los"]]),
                             "no_los": m1_block([e for e in elig if not geo[e]["los"]])}
    d = m1["intact_minus_swapped"]
    m1["passes"] = bool(d["mean"] >= M1_BAR and d["lo"] > 0)

    n = len(kept)
    m2 = {"n": n, "n_scenes": len({scene_of(e) for e in kept}), "conditions": {}}
    for c in CONDS:
        s = [int(round(float(ep[c][e]["success"]))) for e in kept]
        m2["conditions"][c] = {
            "success": wilson(sum(s), n),
            "spl": float(np.mean([float(ep[c][e]["spl"]) for e in kept])),
            "oracle_success": wilson(int(sum(round(float(ep[c][e]["oracle_success"])) for e in kept)), n),
            "distance_to_goal_mean": float(np.mean([float(ep[c][e]["distance_to_goal"]) for e in kept])),
            "path_length_mean": float(np.mean([float(ep[c][e]["path_length"]) for e in kept])),
        }
    for other in ("swapped", "off"):
        si = [int(round(float(ep["intact"][e]["success"]))) for e in kept]
        so = [int(round(float(ep[other][e]["success"]))) for e in kept]
        b = sum(1 for x, y in zip(si, so) if x == 1 and y == 0)
        cc = sum(1 for x, y in zip(si, so) if x == 0 and y == 1)
        p = mcnemar_exact(b, cc)
        boot = scene_boot([x - y for x, y in zip(si, so)], [scene_of(e) for e in kept])
        net = b - cc
        gain_ok = net * 100 >= M2_BAR_PTS * n
        passes = bool(gain_ok and p < 0.05)
        if passes:
            label = "pass"
        elif boot["hi"] < M2_BAR_PTS / 100.0:
            label = "no gain of 5 points"
        else:
            label = "not settled"
        m2[f"intact_vs_{other}"] = {
            "intact_only": b, "other_only": cc, "net": net, "difference": net / n, "mcnemar_exact_p": p,
            "scene_bootstrap": boot, "passes": passes, "label": label,
            "significant_wrong_way": bool(net < 0 and p < 0.05),
            "significant_gain_below_5": bool(net > 0 and p < 0.05 and not gain_ok),
        }

    res = {"run": run.name, "ids": len(ids), "read": n, "dropped_rule_b": dropped, "duplicates": dup, "extra": extra,
           "first_block_end_frames": {c: dict(sorted(ends[c].items())) for c in CONDS},
           "m1": m1, "m2": m2,
           "settings": {"min_lateral_deg": MIN_LAT, "block": BLOCK, "seed": SEED, "resamples": RESAMPLES,
                        "m1_bar": M1_BAR, "m2_bar_points": M2_BAR_PTS}}
    out_path.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"read": n, "dropped": len(dropped), "m1": {k: m1[k] for k in ("n", "passes", "intact_minus_swapped")},
                      "m1_fracs": {c: m1[c]["fraction"] for c in CONDS},
                      "m2": {c: m2["conditions"][c]["success"] for c in CONDS},
                      "m2_sw": m2["intact_vs_swapped"], "m2_off": m2["intact_vs_off"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
