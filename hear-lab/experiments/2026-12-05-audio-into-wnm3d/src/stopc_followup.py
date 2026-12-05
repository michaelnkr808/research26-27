#!/usr/bin/env python3
"""Stop C follow-up readings on files already held on the Mac (no render). Written 2026-12-05 for the stop C write-up
(the planning lead's additions). Reads the MAIN checkout's local run folders; prints one JSON object.

  python stopc_followup.py --stopc <main>/.../results/stopc-v1 --step2 <main>/.../step2-audio-check/results/batch1-v1 \
      --main-v1 <main>/.../encoder-check/results/main-v1

Parts: (1) cross-host comparison: Step 2's batch1-v1 per-step records against stop C's indirect_on records of the same 12
episodes, step by step, split by line of sight; the R1 cue table of main-v1 against stop C's indirect_on (100 files);
the free-field preflights (direct sound only) of the three runs. (2) the stop rule's occluded steps per render split
into right / wrong / no cue, by enclosed source or not. (4) the episode-bootstrap half-width and the episodes it would
take to settle each candidate render's share.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import stopc_lib as lib  # noqa: E402
import stopc_paths as sp  # noqa: E402

FIELDS = ("itd_ms", "ild_db", "cue_side", "onset_index", "ir_samples")


def steps(p: Path) -> list:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def paths_crosshost(stopc: Path, step2: Path, min_lat: float) -> dict:
    ids = sorted(p.name for p in (step2 / "render/episodes").iterdir() if p.is_dir())
    out = {"n_episodes": len(ids), "per_episode": {}, "by_los": {}}
    agg = {}
    t2 = {"right": 0, "wrong": 0, "no_cue": 0}
    tc = {"right": 0, "wrong": 0, "no_cue": 0}
    for e in ids:
        a = steps(step2 / "render/episodes" / e / "steps.jsonl")
        b = steps(stopc / "paths/indirect_on/episodes" / e / "steps.jsonl")
        if len(a) != len(b):
            out["per_episode"][e] = {"error": f"steps {len(a)} vs {len(b)}"}
            continue
        first_diff = None
        for s, t in zip(a, b):
            key = "los" if s["los"] else "occluded"
            g = agg.setdefault(key, {"n": 0, **{f"same_{f}": 0 for f in FIELDS}, "itd_abs_diff_ms": []})
            g["n"] += 1
            for f in FIELDS:
                g[f"same_{f}"] += int(s[f] == t[f])
            if s["itd_ms"] is not None and t["itd_ms"] is not None:
                g["itd_abs_diff_ms"].append(abs(s["itd_ms"] - t["itd_ms"]))
            if first_diff is None and any(s[f] != t[f] for f in ("itd_ms", "ild_db", "cue_side")):
                first_diff = s["step"]
        m = lib.unit_mask(a, min_lat)
        for s, t, k in zip(a, b, m):
            if k:
                t2[lib.cue_kind(s)] += 1
                tc[lib.cue_kind(t)] += 1
        out["per_episode"][e] = {"n_steps": len(a), "first_step_with_a_difference": first_diff,
                                 "n_steps_cue_side_same": sum(int(s["cue_side"] == t["cue_side"]) for s, t in zip(a, b))}
    for k, g in agg.items():
        d = g.pop("itd_abs_diff_ms")
        g["itd_abs_diff_ms_median"] = statistics.median(d) if d else None
        g["itd_abs_diff_ms_max"] = max(d) if d else None
        out["by_los"][k] = g
    out["unit_tallies_same_steps"] = {"step2_batch1": t2, "stopc_indirect_on": tc}
    return out


def r1_crosshost(stopc: Path, main_v1: Path) -> dict:
    rd = lambda p: {r["uid"]: r for r in csv.DictReader(open(p, newline="", encoding="utf-8"))}
    on = rd(stopc / "r1/indirect_on/cues/r1_cues.csv")
    off = rd(stopc / "r1/indirect_off/cues/r1_cues.csv")
    mv = rd(main_v1 / "cues/r1_cues.csv")
    cols = ("ild_db_all", "ild_db_lt1k", "ild_db_1k_4k", "ild_db_gt4k", "itd_ms_low", "itd_ms_low_phat", "itd_ms_high_phat")
    out = {"n_files": len(on)}
    for c in cols:
        d = [abs(float(on[u][c]) - float(mv[u][c])) for u in on]
        do = [abs(float(on[u][c]) - float(off[u][c])) for u in on]
        out[c] = {"main_v1_vs_stopc_on": {"median_abs_diff": statistics.median(d), "max_abs_diff": max(d),
                                           "n_equal_4dp": sum(x < 5e-5 for x in d)},
                  "stopc_on_vs_off": {"median_abs_diff": statistics.median(do), "max_abs_diff": max(do)}}
    mm = statistics.median(abs(float(mv[u]["ild_db_all"])) for u in on)
    out["median_abs_ild_all_100"] = {"main_v1": mm, "stopc_on": statistics.median(abs(float(on[u]["ild_db_all"])) for u in on),
                                     "stopc_off": statistics.median(abs(float(off[u]["ild_db_all"])) for u in on)}
    return out


def preflights(paths: dict) -> dict:
    loaded = {k: json.loads(Path(p).read_text(encoding="utf-8")) for k, p in paths.items()}
    ref = loaded[list(loaded)[0]]["cases"]
    out = {}
    for k, v in loaded.items():
        cs = v["cases"]
        out[k] = {"n_cases": len(cs), "max_abs_itd_diff_ms_vs_first": max(abs(a["itd_ms"] - b["itd_ms"]) for a, b in zip(cs, ref)),
                  "max_abs_ild_diff_db_vs_first": max(abs(a["ild_db"] - b["ild_db"]) for a, b in zip(cs, ref)),
                  "indirect_override": v.get("overrides", {}).get("indirect")}
    return out


def table_by_enclosed(stopc: Path, min_lat: float) -> dict:
    sel = json.loads((stopc / "selection.json").read_text(encoding="utf-8"))["selected"]
    out = {}
    for v in ("indirect_on", "indirect_off", "mesh_rule"):
        t = {g: {"right": 0, "wrong": 0, "no_cue": 0} for g in ("enclosed", "not_enclosed")}
        for e in sel:
            ep = json.loads((stopc / "paths/indirect_on/episodes" / e / "episode.json").read_text(encoding="utf-8"))
            g = "enclosed" if ep["source_inside_other_boxes"] else "not_enclosed"
            base = sp.read_steps(stopc / "paths/indirect_on", e)
            st = sp.read_steps(stopc / "paths" / v, e)
            for s, k in zip(st, lib.unit_mask(base, min_lat)):
                if k:
                    t[g][lib.cue_kind(s)] += 1
        t["all"] = {c: t["enclosed"][c] + t["not_enclosed"][c] for c in ("right", "wrong", "no_cue")}
        out[v] = t
    return out


def settle(summary: dict) -> dict:
    out = {}
    for v in ("indirect_on", "mesh_rule"):
        b = summary["paths"]["renders"][v]["plain_mesh"]
        lo, hi = b["ci"]
        hw = (hi - lo) / 2
        need = abs(0.5 - b["share"])
        n = b["n_episodes"]
        out[v] = {"share": b["share"], "half_width": hw, "n_episodes": n, "half_width_needed": need,
                  "episodes_needed_at_this_spread": n * (hw / need) ** 2 if need > 0 else None}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stopc", type=Path, required=True)
    ap.add_argument("--step2", type=Path, required=True)
    ap.add_argument("--main-v1", type=Path, required=True)
    ap.add_argument("--min-lateral-deg", type=float, default=20.0)
    a = ap.parse_args(argv)
    summary = json.loads((a.stopc / "summary.json").read_text(encoding="utf-8"))
    res = {"paths_crosshost": paths_crosshost(a.stopc, a.step2, a.min_lateral_deg),
           "r1_crosshost": r1_crosshost(a.stopc, a.main_v1),
           "preflight_paths": preflights({"step2": a.step2 / "render/preflight.json",
                                          "stopc": a.stopc / "paths/indirect_on/preflight.json"}),
           "preflight_r1": preflights({"main_v1": a.main_v1 / "preflight.json",
                                       "stopc": a.stopc / "r1/indirect_on/preflight.json"}),
           "table_by_enclosed": table_by_enclosed(a.stopc, a.min_lateral_deg),
           "settle": settle(summary)}
    print(json.dumps(res, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
