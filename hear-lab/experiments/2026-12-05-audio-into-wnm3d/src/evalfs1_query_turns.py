#!/usr/bin/env python3
"""eval-fs1: the turn after every policy query by acoustic line of sight (PLAN amendment 2026-12-16, post hoc).

  python evalfs1_query_turns.py RUN_DIR OUT_JSON
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import evalfs1_read as R

TURN = 15.0
MIN_Q = 100
MIN_SCENES = 30
STRATA = ("los", "no_los")


def units(run: Path, cond: str, ids: set) -> tuple:
    T = run / cond / "runs" / "T"
    frames = defaultdict(dict)
    for r in R.jsonl(T / "stope_client_frames.jsonl"):
        frames[r["episode_id"]][int(r["frame"])] = r
    render = defaultdict(dict)
    for r in R.jsonl(T / "stope_render_frames.jsonl"):
        render[r["episode_id"]].setdefault(int(r["frame"]), r)
    qs = defaultdict(list)
    for r in R.jsonl(T / "stope_client_queries.jsonl"):
        if r.get("condition") != cond:
            raise SystemExit(f"{cond}: a query row says condition {r.get('condition')}")
        qs[r["episode_id"]].append((int(r["query_index"]), int(r["frame_index"])))
    out, dropped = [], 0
    for e in sorted(ids):
        fr = frames[e]
        last = max(fr)
        if sorted(fr) != list(range(last + 1)):
            raise SystemExit(f"{cond} {e}: frames not contiguous")
        yaw = [math.degrees(math.atan2(fr[i]["forward"][1], fr[i]["forward"][0])) for i in range(last + 1)]
        q = sorted(qs[e])
        if [k for k, _ in q] != list(range(len(q))):
            raise SystemExit(f"{cond} {e}: query indices not 0..n-1")
        for j, (k, f) in enumerate(q):
            end = q[j + 1][1] if j + 1 < len(q) else last
            end = min(end, last)
            if end <= f:
                dropped += 1
                continue
            rf = render[e].get(f)
            if rf is None:
                raise SystemExit(f"{cond} {e}: no render frame {f}")
            out.append({"episode": e, "scene": R.scene_of(e), "query": k, "frame": f, "end": end,
                        "lateral_deg": float(rf["lateral_deg"]), "los": bool(rf["los"]),
                        "net_yaw_deg": R.net_yaw(yaw, f, end)})
    return out, dropped


def toward(u) -> int:
    y = u["net_yaw_deg"]
    return 1 if (y != 0 and math.copysign(1, y) == math.copysign(1, u["lateral_deg"])) else 0


def block(U: dict, scenes_all: list, keep) -> dict:
    sidx = {s: i for i, s in enumerate(scenes_all)}
    S = len(scenes_all)
    num, den, res = {}, {}, {}
    for c in R.CONDS:
        sel = [u for u in U[c] if keep(u)]
        num[c] = np.bincount([sidx[u["scene"]] for u in sel], weights=[toward(u) for u in sel], minlength=S)
        den[c] = np.bincount([sidx[u["scene"]] for u in sel], minlength=S).astype(float)
        n = len(sel)
        res[c] = {"n": n, "n_scenes": len({u["scene"] for u in sel}), "toward": int(sum(toward(u) for u in sel)),
                  "zero_yaw": sum(1 for u in sel if u["net_yaw_deg"] == 0),
                  "share": (sum(toward(u) for u in sel) / n) if n else None}
    rng = np.random.default_rng(R.SEED)
    counts = rng.multinomial(S, np.full(S, 1.0 / S), size=R.RESAMPLES).astype(float)
    a = (1.0 - R.LEVEL) / 2.0
    with np.errstate(invalid="ignore", divide="ignore"):
        boots = {c: (counts @ num[c]) / (counts @ den[c]) for c in R.CONDS}

    def ci(b, point):
        b = b[~np.isnan(b)]
        if point is None or len(b) == 0:
            return {"point": point, "lo": None, "hi": None, "n_resamples": int(len(b))}
        lo, hi = np.quantile(b, [a, 1.0 - a])
        return {"point": float(point), "lo": float(lo), "hi": float(hi), "n_resamples": int(len(b))}

    for c in R.CONDS:
        res[c]["interval"] = ci(boots[c], res[c]["share"])
    for other in ("swapped", "off"):
        p = None if res["intact"]["share"] is None or res[other]["share"] is None else res["intact"]["share"] - res[other]["share"]
        res[f"intact_minus_{other}"] = ci(boots["intact"] - boots[other], p)
    res["too_few"] = any(res[c]["n"] < MIN_Q or res[c]["n_scenes"] < MIN_SCENES for c in R.CONDS)
    return res


def where(iv) -> str:
    if iv["lo"] is None:
        return "none"
    if iv["lo"] > 0:
        return "above 0"
    if iv["hi"] < 0:
        return "below 0"
    return "contains 0"


def reading(los: dict, nolos: dict) -> list:
    s = []
    w = where(los["intact_minus_swapped"])
    if los["too_few"]:
        s.append("too few to read (with line of sight)")
    elif w == "above 0":
        s.append("1: with a usable cue the turn follows the sound's side more with correct ears than exchanged: "
                 "the model uses the direction where the cue is good")
        if nolos["too_few"]:
            s.append("without line of sight: too few to read")
        elif where(nolos["intact_minus_swapped"]) == "above 0":
            s.append("1, without line of sight: it uses the direction behind obstacles too; the closed-loop null is "
                     "not explained by an unusable cue there")
        else:
            s.append("1, without line of sight: it does not where the source is behind obstacles, consistent with the "
                     "cue behind obstacles being the limit")
    elif w == "contains 0":
        s.append("2: with line of sight the turn does not follow the sound's side more with correct ears than "
                 "exchanged: the model does not use a cue that is usable there")
        if (los["intact"]["interval"]["lo"] > 0.5 and los["off"]["interval"]["lo"] > 0.5
                and where(los["intact_minus_off"]) == "contains 0"):
            s.append("2, beside: intact and audio off both turn toward the side more than half the time and d_off "
                     "contains 0: the view alone can explain turning toward the source in line of sight")
    else:
        s.append("3: with line of sight the model turns toward the side the exchanged ears point to (reported as is)")
    s.append(f"4: d_off with line of sight {where(los['intact_minus_off'])}, without {where(nolos['intact_minus_off'])} "
             "(what the sound adds beyond the view and habits; not a test of direction)")
    return s


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    run, out_path = Path(argv[0]), Path(argv[1])
    ids = [x.strip() for x in open(run / "ids.txt", encoding="utf-8") if x.strip()]
    U, dropped = {}, {}
    for c in R.CONDS:
        u, d = units(run, c, set(ids))
        U[c] = [x for x in u if abs(x["lateral_deg"]) >= R.MIN_LAT]
        dropped[c] = {"no_frame_after_query": d, "queries": len(u) + d, "eligible": len(U[c])}
    scenes_all = sorted({R.scene_of(e) for e in ids})
    prim = {"los": block(U, scenes_all, lambda u: u["los"]), "no_los": block(U, scenes_all, lambda u: not u["los"])}
    sec = {"los": block(U, scenes_all, lambda u: u["los"] and abs(u["net_yaw_deg"]) >= TURN),
           "no_los": block(U, scenes_all, lambda u: (not u["los"]) and abs(u["net_yaw_deg"]) >= TURN)}
    turning = {c: {k: {"eligible": prim[k][c]["n"],
                       "turning": sec[k][c]["n"],
                       "share": (sec[k][c]["n"] / prim[k][c]["n"]) if prim[k][c]["n"] else None} for k in STRATA}
               for c in R.CONDS}
    res = {"run": run.name, "ids": len(ids), "n_scenes": len(scenes_all), "counts": dropped,
           "primary": prim, "secondary_turn_ge_15": sec, "turning_share": turning,
           "reading_primary": reading(prim["los"], prim["no_los"]),
           "reading_secondary": reading(sec["los"], sec["no_los"]),
           "settings": {"min_lateral_deg": R.MIN_LAT, "turn_deg": TURN, "min_queries": MIN_Q, "min_scenes": MIN_SCENES,
                        "seed": R.SEED, "resamples": R.RESAMPLES}}
    out_path.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    brief = {k: {s: {c: (res["primary"][s][c]["n"], res["primary"][s][c]["n_scenes"], res["primary"][s][c]["interval"])
                     for c in R.CONDS} for s in STRATA} for k in ("primary",)}
    print(json.dumps({"counts": dropped, "primary": brief["primary"],
                      "d": {s: {o: res["primary"][s][f"intact_minus_{o}"] for o in ("swapped", "off")} for s in STRATA},
                      "reading": res["reading_primary"], "reading_secondary": res["reading_secondary"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
