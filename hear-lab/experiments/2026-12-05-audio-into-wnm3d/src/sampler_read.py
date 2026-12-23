#!/usr/bin/env python3
"""PLAN amendment 2026-12-23, parts A and B, read by the rules written there before any run (bars: config-sampler-diag.yaml
part_a). Ours.

  sampler_read.py a0    --config D --runs DIR --reference SAVED --out F      exit 0 reproduced, 5 not
  sampler_read.py parta --config D --runs DIR --reference SAVED --steps STEPS --out F
  sampler_read.py partb --run NAME=DIR [--run ...] --out F                   descriptive, no bar

DIR holds one folder per sampler (S0, S1, S2) with stopa_measure.py actions' actions.jsonl and actions_summary.json and,
beside them, its output <sampler>.log. An arm is read only if its summary and every logged forward name that sampler, and
its inputs are S0's (input_sha256). parta prints "SAMPLER S0|S1|S2" or "SAMPLER none: <why>" as its last line. No ids in
the output.
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
from pathlib import Path

import numpy as np

import closedloop_gate_rules as G
import closedloop_plumbing_look as L
import sampler_arms as SA
import train_m0 as M

EXIT_FAIL = 5
READS = {"S2": "the sampler is not shown to be the cause: the early stops are the policy or the shift of driving itself (not separated)",
         "S1": "guidance damages train-fs1's actions, open loop",
         "S0": "the server's sampler damages train-fs1's actions, open loop, also without guidance"}


def rows(path, cfg: dict) -> dict:
    p = cfg["part_a"]
    out = {}
    for r in L.rows(Path(path)):
        k = (r["episode"], r["step"], r["condition"])
        if k in out:
            raise SystemExit(f"{path}: a sample and condition twice")
        out[k] = r
    n = collections.Counter(c for _, _, c in out)
    if dict(n) != {c: p["n_samples"] for c in p["conditions"]} or any(r["set"] != p["set"] for r in out.values()):
        raise SystemExit(f"{path}: {dict(n)} rows per condition, expected {p['n_samples']} {p['set']} samples in each of {p['conditions']}")
    return out


def of(rs: dict, cond: str) -> list:
    return [rs[k] for k in sorted(rs) if k[2] == cond]


def moved(a: list, b: list) -> np.ndarray:
    d = np.array([r["actions"] for r in a]) - np.array([r["actions"] for r in b])
    return np.abs(d / (G.Q99 - G.Q01) * 2).mean((1, 2))


def chunk_m(rs: list) -> np.ndarray:
    return np.array([sum(np.hypot(x[0], x[1]) for x in r["actions"]) for r in rs])


def not_finite(rs: dict) -> int:
    return sum(not np.isfinite(np.array(r["actions"], dtype=float)).all() for r in rs.values())


def load_arm(runs: Path, name: str, cfg: dict) -> tuple:
    """(rows, None), or (None, why there are none to read)."""
    if (runs.parent / f"{name}_SKIPPED").exists():
        return None, f"{name} was skipped: too little time before the stop"
    try:
        rs = rows(runs / name / "actions.jsonl", cfg)
    except (OSError, ValueError, KeyError, SystemExit) as exc:
        return None, f"{name}'s rows are missing or incomplete ({exc.__class__.__name__})"
    n = not_finite(rs)
    return (None, f"{n} of {name}'s {len(rs)} predictions are not finite numbers") if n else (rs, None)


def arm_problems(runs: Path, name: str, cfg: dict, rs: dict, base: dict = None) -> list:
    a = SA.arm(cfg, name)
    bad = []
    try:
        s = json.loads((runs / name / "actions_summary.json").read_text(encoding="utf-8"))
        if s.get("sampler") != {k: a[k] for k in ("steps", "model_steps", "cache", "guidance", "guidance_scale")} | {"name": name}:
            bad.append("its summary names another sampler")
        bad += SA.check_log((runs / f"{name}.log").read_text(encoding="utf-8", errors="replace"), a, len(rs))["reasons"]
    except OSError as exc:
        bad.append(f"{exc.__class__.__name__}: its summary or log")
    if base is not None and any(rs[k]["input_sha256"] != base[k]["input_sha256"] for k in rs):
        bad.append("its inputs are not S0's")
    return bad


def read_a0(cfg: dict, runs: Path, saved: dict) -> tuple:
    bars = cfg["part_a"]["bars"]
    a0, why = load_arm(runs, "S0", cfg)
    if a0 is None:
        return {"reproduced": False, "reasons": [why]}, None
    if set(a0) != set(saved):
        return {"reproduced": False, "reasons": ["S0's samples are not the saved ones"]}, None
    bad = arm_problems(runs, "S0", cfg, a0)
    if any(a0[k]["index"] != saved[k]["index"] for k in a0):
        bad.append("a sample has another dataset index than the saved run")
    if max(np.abs(np.array(a0[k]["ref_actions"]) - np.array(saved[k]["ref_actions"])).max() for k in a0) > 1e-6:
        bad.append("a teacher block differs from the saved run's")
    new, old = of(a0, "intact"), of(saved, "intact")
    by = {c: moved(of(a0, c), of(saved, c)) for c in cfg["part_a"]["conditions"]}
    diff, e, e0 = np.concatenate(list(by.values())), G.error(new), G.error(old)
    out = {"difference_from_saved_mean": float(diff.mean()), "difference_from_saved_median": float(np.median(diff)),
           "difference_from_saved_max": float(diff.max()),
           "difference_from_saved_mean_by_condition": {c: float(v.mean()) for c, v in by.items()},
           "intact_error_mean": float(e.mean()), "saved_intact_error_mean": float(e0.mean())}
    if out["difference_from_saved_mean"] > bars["reproduce_prediction_max"]:
        bad.append(f"mean difference from the saved predictions {diff.mean():.4f} above {bars['reproduce_prediction_max']}")
    if abs(e.mean() - e0.mean()) > bars["reproduce_error_max"]:
        bad.append(f"mean intact error {e.mean():.4f} against the saved {e0.mean():.4f}, more than {bars['reproduce_error_max']} apart")
    return dict(out, reproduced=not bad, reasons=bad), a0


def describe(rs: dict, cfg: dict, steps_rows: list) -> dict:
    import targeted_read as T
    p, out = cfg["part_a"], {}
    for c in p["conditions"]:
        x = of(rs, c)
        t = np.degrees([a[2] for r in x for a in r["actions"]])
        m, e = chunk_m(x), G.error(x)
        out[c] = {"error_mean": float(e.mean()), "error_median": float(np.median(e)), "chunk_median_m": float(np.median(m)),
                  "step_median_m": float(np.median([np.hypot(a[0], a[1]) for r in x for a in r["actions"]])),
                  "chunks_below_near_zero": int((m < p["bars"]["near_zero_m"]).sum()), "left_share": float((t > 0).mean())}
    i, s = of(rs, "intact"), of(rs, "swapped")
    scenes = [M.scene_of(r["episode"]) for r in i]
    out["intact_against_swapped_not_used_for_the_choice"] = {
        "error_intact_minus_swapped": M.scene_bootstrap(G.error(i) - G.error(s), scenes, **p["bootstrap"]),
        "predictions_apart_mean": float(moved(i, s).mean()),
        "turning_toward_the_source": T.read_secondary(list(rs.values()), steps_rows, p["bootstrap"], **{
            "min_abs": p["sign_check"]["min_abs_yaw_deg"], "min_agree": p["sign_check"]["min_agreement"]})}
    return out


def breaks(arm: list, a0: list, cfg: dict) -> dict:
    b = cfg["part_a"]["bars"]
    ci = M.scene_bootstrap(G.error(arm) - G.error(a0), [M.scene_of(r["episode"]) for r in arm], **cfg["part_a"]["bootstrap"])
    near = int((chunk_m(arm) < b["near_zero_m"]).sum())
    by_error, by_near = bool(ci["mean"] >= b["error_above_a0_min"] and ci["lo"] > 0), near >= b["near_zero_n"]
    return {"error_minus_s0": ci, "chunks_below_near_zero": near, "breaks_by_error": by_error, "breaks_by_near_zero": by_near,
            "breaks": by_error or by_near}


def choose(a0_ok: bool, s1, s2) -> tuple:
    """s1, s2: True (breaks), False (does not) or None (not read)."""
    if not a0_ok:
        return None, "part A is not readable"
    if s2 is None:
        return None, "S2 was not read"
    if not s2:
        return "S2", READS["S2"]
    if s1 is None:
        return None, "S2 breaks and S1 was not read"
    return ("S0", READS["S0"]) if s1 else ("S1", READS["S1"])


def part_a(cfg: dict, runs: Path, saved: dict, steps_rows: list) -> dict:
    out = {"bars": cfg["part_a"]["bars"]}
    out["S0"], a0 = read_a0(cfg, runs, saved)
    verdict = {"S1": None, "S2": None}
    if out["S0"]["reproduced"]:
        out["S0"].update(describe(a0, cfg, steps_rows))
        for name in ("S1", "S2"):
            rs, why = load_arm(runs, name, cfg)
            if rs is None:
                out[name] = {"read": False, "reasons": [why]}
                continue
            if set(rs) != set(a0):
                out[name] = {"read": False, "reasons": ["its samples are not S0's"]}
                continue
            bad = arm_problems(runs, name, cfg, rs, a0)
            out[name] = {"read": not bad, "reasons": bad}
            if not bad:
                out[name].update(breaks(of(rs, "intact"), of(a0, "intact"), cfg), **describe(rs, cfg, steps_rows))
                verdict[name] = out[name]["breaks"]
    sampler, reads = choose(out["S0"]["reproduced"], verdict["S1"], verdict["S2"])
    return dict(out, sampler=sampler, reads=reads)


def part_b(run: Path) -> dict:
    ep = L.rows(run / "rung1_episodes.jsonl")
    out = {"episodes": len(ep), "ends": dict(collections.Counter(r["stop"] for r in ep)),
           "successes": sum(r["success"] > 0 for r in ep), "path_length_median_m": statistics.median(r["path_length"] for r in ep),
           "path_length_range_m": [min(r["path_length"] for r in ep), max(r["path_length"] for r in ep)], "chunks": L.chunks(run)}
    return dict(out, sampler_lines=L.sampler(sorted(run.glob("launch_*/server.log"))))


def write(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("a0", "parta"):
        p = sub.add_parser(name)
        p.add_argument("--config", type=Path, required=True)
        p.add_argument("--runs", type=Path, required=True)
        p.add_argument("--reference", type=Path, required=True)
        if name == "parta":
            p.add_argument("--steps", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("partb")
    p.add_argument("--run", action="append", required=True, help="NAME=the T folder of a pass (runs/T)")
    p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "partb":
        res = {}
        for x in a.run:
            name, d = x.split("=", 1)
            try:
                res[name] = part_b(Path(d))
            except (OSError, ValueError, KeyError) as exc:
                res[name] = {"error": exc.__class__.__name__}
            print(f"[part B {name}] {json.dumps(res[name])}")
        write(a.out, res)
        return 0
    cfg = SA.load(a.config)
    saved = rows(a.reference, cfg)
    if a.cmd == "a0":
        rep, _ = read_a0(cfg, a.runs, saved)
        write(a.out, rep)
        print("A0 REPRODUCED" if rep["reproduced"] else "A0 NOT REPRODUCED: " + "; ".join(rep["reasons"]))
        return 0 if rep["reproduced"] else EXIT_FAIL
    rep = part_a(cfg, a.runs, saved, L.rows(a.steps))
    write(a.out, rep)
    for name in ("S0", "S1", "S2"):
        print(f"[part A {name}] {json.dumps(rep.get(name, 'not read'))}")
    print(f"PART A: {rep['reads']}")
    print(f"SAMPLER {rep['sampler']}" if rep["sampler"] else f"SAMPLER none: {rep['reads']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
