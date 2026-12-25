#!/usr/bin/env python3
"""POST HOC, after mesh-check-v1 was read: which side the repeatable sound out of sight points at, and the gate's forecast.

The way there and its test are item B of PLAN.md amendment "2026-12-25: POST HOC, the near-silent windows", unchanged;
the windows are mesh-check-v1's, out of sight in the mesh they were rendered with and audible with their newest second.

Run: python3.11 mesh_check_sides.py --run <results/mesh-check-v1> --inputs <results/mesh-check-inputs> --results <results> --out <sides.json>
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

import near_silent_read as N  # noqa: E402
import near_silent_why as W  # noqa: E402

AUDIBLE, NOISE, LEAST_DEG = -100.0, -57.4, 20.0
CONDITIONS = ("old-r500", "old-r5000", "repaired-r500", "repaired-r5000")
AT_LEAST_DB = (0.0, 0.5, 1.0, 2.0, 4.0)


def side(x: float) -> int:
    return int(np.sign(x))


def table(units: list) -> dict:
    sc = [u["scene"] for u in units]
    out = {"windows": len(units),
           "same_in_both_draws": W.boot_share([u["a"] == u["b"] for u in units], sc),
           "on_the_source_side": W.boot_share([u["a"] == u["source"] for u in units], sc)}
    out["second_draw_on_the_source_side"] = W.boot_share([u["b"] == u["source"] for u in units], sc)
    rep = [u for u in units if u["a"] == u["b"]]
    out["repeating_on_the_source_side"] = W.boot_share([u["a"] == u["source"] for u in rep], [u["scene"] for u in rep])
    for m in W.AHEAD_M:
        w = f"ahead_{m:g}"
        has = [u for u in units if u[w]]
        opp = [u for u in has if u[w] == -u["source"]]
        out[w] = {"on_the_way_side": W.boot_share([u["a"] == u[w] for u in has], [u["scene"] for u in has]),
                  "opposite_sides_on_the_way": W.boot_share([u["a"] == u[w] for u in opp], [u["scene"] for u in opp])}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for k in ("run", "inputs", "results", "out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    a = ap.parse_args(argv)
    gain = float(json.loads((a.inputs / "inputs.json").read_text(encoding="utf-8"))["gain_db"])
    poses = {}
    out = {"what": "post hoc: sides out of sight on mesh-check-v1, and the decision-step gate's forecast"}
    heard = {}
    for c in CONDITIONS:
        x, y = ({(r["episode_id"], r["k"]): r for r in N.read_jsonl(a.run / "windows" / f"{c}-d{d}" / "windows.jsonl")} for d in (1, 2))
        ears, cues = [], []
        for k, r in x.items():
            s = y[k]
            if r["los"] or abs(r["lateral_deg"]) < LEAST_DEG:
                continue
            if min(r["level_dbfs"], s["level_dbfs"], r["newest_dbfs"], s["newest_dbfs"]) + gain <= AUDIBLE:
                continue
            e = k[0]
            if e not in poses:
                poses[e] = json.loads((a.inputs / "poses" / "poses" / f"{e}.json").read_text(encoding="utf-8"))["frames"]
            eyes = np.array([f["gs_eye"] for f in poses[e]], dtype=float)
            u = {"scene": r["scene"], "source": int(r["true_side"]), "db": min(abs(r["ear_db"]), abs(s["ear_db"])),
                 "start": k[1] == 0,
                 **{f"ahead_{m:g}": W.sided(W.ahead(eyes, poses[e][r["frame"]]["gs_forward"], r["frame"], m), W.MIN_LAT) for m in W.AHEAD_M}}
            ears.append({**u, "a": side(r["ear_db"]), "b": side(s["ear_db"])})
            if r["cue_side"] and s["cue_side"]:
                cues.append({**u, "a": int(r["cue_side"]), "b": int(s["cue_side"])})
        out[c] = {"louder_ear": table(ears), "louder_ear_at_the_starts": table([u for u in ears if u["start"]]),
                  "louder_ear_later": table([u for u in ears if not u["start"]]), "time_cue_where_both_have_one": table(cues),
                  "louder_ear_by_least_difference_db": {str(q): {k: v for k, v in table([u for u in ears if u["db"] >= q]).items() if not k.startswith("ahead")}
                                                       for q in AT_LEAST_DB}}
        heard[c] = x
    steps = [r for r in N.read_jsonl(a.results / "targeted-sets-v1" / "steps.jsonl") if r["set"] == "decision"]
    out["gate"] = {"frozen": {"steps": len(steps), "scenes": len({r["episode"].rsplit("_", 1)[0] for r in steps})}}
    for c in ("old-r500", "repaired-r500", "repaired-r5000"):
        have = [(r, heard[c][(r["episode"], r["step"])]) for r in steps if (r["episode"], r["step"]) in heard[c]]
        hidden = [r for r in have if not r[1]["los"]]
        got = {n: [r for r, w in hidden if w["level_dbfs"] + gain > t] for n, t in (("audible", AUDIBLE), ("above_noise", NOISE))}
        out["gate"][c] = {"frozen_steps_rendered_here": len(have), "still_out_of_sight": len(hidden),
                          "scenes_rendered_here": len({r["scene"] for _, r in have}),
                          **{n: {"steps": len(v), "episodes": len({r["episode"] for r in v}),
                                 "scenes": len({r["episode"].rsplit("_", 1)[0] for r in v})} for n, v in got.items()}}
    first = defaultdict(dict)
    for c in CONDITIONS:
        for (e, k), r in heard[c].items():
            if k == 0:
                first[c][e] = r
    out["starts"] = {c: {"starts": len(v), "eligible": sum(abs(r["lateral_deg"]) >= LEAST_DEG for r in v.values()),
                         "eligible_out_of_sight": sum(abs(r["lateral_deg"]) >= LEAST_DEG and not r["los"] for r in v.values()),
                         "and_audible": sum(abs(r["lateral_deg"]) >= LEAST_DEG and not r["los"] and r["level_dbfs"] + gain > AUDIBLE for r in v.values()),
                         "and_above_noise": sum(abs(r["lateral_deg"]) >= LEAST_DEG and not r["los"] and r["level_dbfs"] + gain > NOISE for r in v.values())}
                     for c, v in first.items()}
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
