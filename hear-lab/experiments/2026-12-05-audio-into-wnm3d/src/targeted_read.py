#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import train_m0 as M

LABELS = {
    1: "no effect shown at decision steps",
    2: "the intact audio raises the action loss at decision steps",
    3: "rests on one sample",
    4: "rests on one scene",
    5: "at decision steps the model uses the sound's direction (open loop, held-out scenes of our run, which the "
       "released model trained on)",
}
RULE = ("PLAN amendment 2026-12-10 item 3: intact minus ears exchanged, action loss, mean over samples with a 95 % "
        "scene-bootstrap interval (train_m0.scene_bootstrap). Read in order: 1 the interval contains 0; 2 it lies above "
        "0; 3 it lies below 0 but without the most influential sample its upper end is at or above 0; 4 also below "
        "without it, but some leave-one-scene-out mean is at or above 0; 5 below without it and every "
        "leave-one-scene-out mean below 0.")
CONTROL_RULE = " The control set is read by the same steps, with no consequence."
SECONDARY_RULE = ("PLAN amendment 2026-12-10 item 4: descriptive, no bar. Sign check first: the reference block's "
                  "summed dyaw agrees in sign with the poses' net yaw over the same 8 frames on at least the minimum "
                  "share of decision samples whose |poses' net yaw| is at least the minimum; else not readable.")
NOT_READABLE = "not readable (the sign convention is not confirmed)"
OTHERS = ("off", "feats_zeroed", "t1_zeroed")


def boot_of(cfg: dict) -> dict:
    b = cfg["targeted"]["bootstrap"]
    return {"resamples": int(b["resamples"]), "level": float(b["level"]), "seed": int(b["seed"])}


def interval(diff, scenes, boot: dict):
    diff = np.asarray(diff, dtype=float)
    if diff.size == 0:
        return None
    return M.scene_bootstrap(diff, list(scenes), boot["resamples"], boot["level"], boot["seed"])


def influential(diff, mean: float) -> int:
    diff = np.asarray(diff, dtype=float)
    if mean < 0:
        return int(np.argmin(diff))
    if mean > 0:
        return int(np.argmax(diff))
    return int(np.argmax(np.abs(diff)))


def loso_means(diff, scenes) -> dict:
    diff = np.asarray(diff, dtype=float)
    sc = np.asarray(scenes)
    out = {}
    for s in sorted(set(scenes)):
        keep = sc != s
        out[s] = float(np.mean(diff[keep])) if keep.any() else None
    return out


def describe(diff, scenes) -> dict:
    diff = np.asarray(diff, dtype=float)
    sc = np.asarray(scenes)
    per = {s: float(np.mean(diff[sc == s])) for s in sorted(set(scenes))}
    total = float(diff.sum())
    big = int(np.argmax(np.abs(diff)))
    return {"per_scene_mean": per, "n_scenes": len(per), "n_scenes_below_0": int(sum(v < 0 for v in per.values())),
            "median": float(np.median(diff)), "share_negative": float(np.mean(diff < 0)),
            "largest_sample_diff": float(diff[big]),
            "largest_sample_share_of_sum": None if total == 0 else float(diff[big] / total)}


def step_of(ci: dict, ci_wo, loso: dict) -> int:
    if ci["lo"] <= 0.0 <= ci["hi"]:
        return 1
    if ci["lo"] > 0.0:
        return 2
    if ci_wo is None or ci_wo["hi"] >= 0.0:
        return 3
    if any(v is None or v >= 0.0 for v in loso.values()):
        return 4
    return 5


def read_five(diff, scenes, boot: dict, reading_5: str = None) -> dict:
    diff = np.asarray(diff, dtype=float)
    scenes = list(scenes)
    ci = interval(diff, scenes, boot)
    i = influential(diff, ci["mean"])
    keep = np.ones(len(diff), dtype=bool)
    keep[i] = False
    ci_wo = interval(diff[keep], [s for s, k in zip(scenes, keep) if k], boot)
    loso = loso_means(diff, scenes)
    step = step_of(ci, ci_wo, loso)
    return {"interval": ci, "one_sample": {"position": i, "diff": float(diff[i]), "interval_without": ci_wo},
            "leave_one_scene_out_means": loso, "step": step, "reading": reading_5 if step == 5 and reading_5 else LABELS[step],
            **describe(diff, scenes)}


def split_sets(rows, required=M.REQUIRED) -> dict:
    by, where = {}, {}
    for r in rows:
        if "set" not in r:
            raise ValueError(f"a row without its set: {r}")
        k = (str(r["episode"]), int(r["index"]))
        if where.setdefault(k, r["set"]) != r["set"]:
            raise ValueError(f"sample {k} is in two sets")
        by.setdefault(str(r["set"]), []).append(r)
    return {s: M.pair_rows(v, required) for s, v in by.items()}


def too_few(paired: dict, least: dict):
    """The sentence of a set below its least size, fixed before it was measured, or None."""
    scenes = {M.scene_of(k[0]) for k in paired}
    if len(paired) >= int(least["steps"]) and len(scenes) >= int(least["scenes"]):
        return None
    return f"unreadable: {len(paired)} steps in {len(scenes)} scenes, at least {least['steps']} in {least['scenes']} are needed"


def read_set(paired: dict, boot: dict, reading_5: str = None) -> dict:
    keys = sorted(paired)
    eps, scenes, d = M.differences(paired, "swapped", "action_loss")
    p = read_five(d, scenes, boot, reading_5)
    k = keys[p["one_sample"]["position"]]
    p["one_sample"]["sample"] = {"episode": k[0], "index": k[1], "step": int(paired[k]["intact"]["step"])}
    _, s2, dd = M.differences(paired, "swapped", "dynamics_loss")
    out = {"n_samples": len(keys), "n_episodes": len(set(eps)), "n_scenes": len(set(scenes)),
           "intact_minus_swapped": p, "dynamics_intact_minus_swapped": interval(dd, s2, boot), "beside": {}}
    conds = set(next(iter(paired.values())))
    for c in OTHERS:
        if c in conds:
            _, s3, d3 = M.differences(paired, c, "action_loss")
            out["beside"][f"intact_minus_{c}"] = interval(d3, s3, boot)
    return out


def m0_beside(m0_rows, beside_rows) -> dict:
    paired = M.pair_rows(m0_rows)
    by_step = {}
    for (ep, _), d in paired.items():
        k = (ep, int(d["intact"]["step"]))
        if k in by_step:
            raise ValueError(f"M0 has two samples at {k}")
        by_step[k] = d
    out = {}
    for s in sorted({str(r["set"]) for r in beside_rows}):
        sel = [(str(r["episode"]), int(r["step"])) for r in beside_rows if str(r["set"]) == s]
        missing = [k for k in sel if k not in by_step]
        if missing:
            raise ValueError(f"{len(missing)} beside samples not in M0's losses, e.g. {missing[:3]}")
        d = np.array([float(by_step[k]["intact"]["action_loss"]) - float(by_step[k]["swapped"]["action_loss"])
                      for k in sel])
        out[s] = {"n_samples": len(sel), "n_scenes": len({M.scene_of(k[0]) for k in sel}), "mean": float(d.mean()),
                  "median": float(np.median(d)), "share_negative": float(np.mean(d < 0)),
                  "min": float(d.min()), "max": float(d.max()),
                  "note": "M0's own samples, as scored by M0 (results/train-v1/m0/losses.jsonl), not re-scored"}
    return out


def sgn(x: float) -> int:
    return 1 if x > 0 else (-1 if x < 0 else 0)


def read_secondary(action_rows, steps_rows, boot: dict, min_abs: float, min_agree: float) -> dict:
    geo = {(str(r["episode"]), int(r["step"])): r for r in steps_rows}
    by = {}
    for r in action_rows:
        k = (str(r["episode"]), int(r["step"]))
        d = by.setdefault(k, {})
        if r["condition"] in d:
            raise ValueError(f"condition {r['condition']} twice at {k}")
        d[r["condition"]] = r
    keys = sorted(by)
    for k in keys:
        if set(by[k]) != {"intact", "swapped"}:
            raise ValueError(f"{k} lacks intact or swapped: {sorted(by[k])}")
        if k not in geo:
            raise ValueError(f"{k} is not in the steps file")
        if by[k]["intact"]["ref_net_dyaw_rad"] != by[k]["swapped"]["ref_net_dyaw_rad"]:
            raise ValueError(f"{k}: the reference block differs between conditions")
    elig = [k for k in keys if abs(float(geo[k]["net_yaw_block1_deg"])) >= float(min_abs)]
    agree = [sgn(float(by[k]["intact"]["ref_net_dyaw_rad"])) == sgn(float(geo[k]["net_yaw_block1_deg"])) != 0
             for k in elig]
    share = float(np.mean(agree)) if elig else None
    readable = share is not None and share >= float(min_agree)
    out = {"rule": SECONDARY_RULE, "n_samples": len(keys),
           "sign_check": {"n_eligible": len(elig), "n_agree": int(sum(agree)), "share": share,
                          "min_abs_yaw_deg": float(min_abs), "min_agreement": float(min_agree), "readable": readable}}
    if not readable:
        out["reading"] = NOT_READABLE
        return out
    scenes = [M.scene_of(k[0]) for k in keys]
    side = [sgn(float(geo[k]["azimuth_deg"])) for k in keys]
    hit = {c: np.array([1.0 if s != 0 and sgn(float(by[k][c]["net_dyaw_rad"])) == s else 0.0
                        for k, s in zip(keys, side)]) for c in ("intact", "swapped")}
    out["share_toward_source_intact"] = interval(hit["intact"], scenes, boot)
    out["share_toward_source_exchanged"] = interval(hit["swapped"], scenes, boot)
    out["paired_difference_intact_minus_exchanged"] = interval(hit["intact"] - hit["swapped"], scenes, boot)
    out["reading"] = "readable: descriptive, no bar"
    return out


def analyse(rows, steps_rows, boot: dict, m0_rows=None, beside_rows=None, action_rows=None, sign_check=None,
            primary_set: str = "decision", control_set: str = "control", required=M.REQUIRED, reading_5: str = None, least: dict = None) -> dict:
    """control_set None: the primary set stands alone (PLAN amendment 2026-12-26, the gate on the development walks); reading_5 replaces the
    sentence of reading 5 for the primary set, least is the size below which that set is not read."""
    sets = split_sets(rows, required)
    named = [s for s in (primary_set, control_set) if s is not None]
    for s in named:
        if s not in sets:
            raise ValueError(f"no samples of set {s!r}")
    if control_set is None and set(sets) != {primary_set}:
        raise ValueError(f"samples of {sorted(set(sets) - {primary_set})}, but no control set is configured")
    listed = {(str(r["episode"]), int(r["step"])) for r in steps_rows}
    seen = {(k[0], int(d["intact"]["step"])) for p in sets.values() for k, d in p.items()}
    if seen != listed:
        raise ValueError(f"losses and steps file differ: {len(listed - seen)} listed not measured, "
                         f"{len(seen - listed)} measured not listed")
    out = {"rule": RULE + (CONTROL_RULE if control_set is not None else ""), "bootstrap": dict(boot), "primary_set": primary_set, "control_set": control_set}
    why = too_few(sets[primary_set], least) if least else None
    if why:
        return {**out, "least": dict(least), "unreadable": why}
    out[primary_set] = read_set(sets[primary_set], boot, reading_5)
    if control_set is not None:
        out[control_set] = {**read_set(sets[control_set], boot), "note": "read by the same five steps, reported with no consequence"}
    if m0_rows is not None and beside_rows is not None:
        out["m0_beside"] = m0_beside(m0_rows, beside_rows)
    if action_rows is not None:
        sc = sign_check or {}
        dec = [r for r in steps_rows if r["set"] == primary_set]
        out["secondary"] = read_secondary(action_rows, dec, boot, sc.get("min_abs_yaw_deg", 5.0),
                                          sc.get("min_agreement", 0.95))
    return out


def strip_ids(obj):
    if isinstance(obj, dict):
        res = {}
        for k, v in obj.items():
            if k == "sample":
                continue
            if k in ("per_scene_mean", "leave_one_scene_out_means") and isinstance(v, dict):
                res[k] = sorted(v.values(), key=lambda x: (x is None, x))
            else:
                res[k] = strip_ids(v)
        return res
    if isinstance(obj, list):
        return [strip_ids(x) for x in obj]
    return obj


def lines(res: dict) -> list:
    if "unreadable" in res:
        return [f"[targeted] {res['primary_set']}: {res['unreadable']}"]
    out = []
    for s in (x for x in (res["primary_set"], res["control_set"]) if x is not None):
        r = res[s]["intact_minus_swapped"]
        ci = r["interval"]
        wo = r["one_sample"]["interval_without"]
        out.append(f"[targeted] {s}: intact - swapped action loss mean {ci['mean']:.6g} [{ci['lo']:.6g}, "
                   f"{ci['hi']:.6g}] over {ci['n_samples']} samples, {ci['n_scenes']} scenes; step {r['step']}: "
                   f"{r['reading']}")
        out.append(f"[targeted] {s}: without the most influential sample "
                   + ("(none left)" if wo is None else f"[{wo['lo']:.6g}, {wo['hi']:.6g}]")
                   + f"; leave-one-scene-out means below 0: "
                   f"{sum(1 for v in r['leave_one_scene_out_means'].values() if v is not None and v < 0)} of "
                   f"{len(r['leave_one_scene_out_means'])}; scenes below 0 {r['n_scenes_below_0']} of {r['n_scenes']}; "
                   f"median {r['median']:.6g}; share negative {r['share_negative']:.3f}; largest sample's share of the "
                   f"sum {r['largest_sample_share_of_sum']}")
        for name, v in res[s]["beside"].items():
            if v is not None:
                out.append(f"[targeted] {s} beside, no bar: {name} mean {v['mean']:.6g} [{v['lo']:.6g}, {v['hi']:.6g}]")
    for s, v in (res.get("m0_beside") or {}).items():
        out.append(f"[targeted] M0's own {s} samples (as scored): n {v['n_samples']}, mean {v['mean']:.6g}, "
                   f"median {v['median']:.6g}, share negative {v['share_negative']:.3f}")
    sec = res.get("secondary")
    if sec is not None:
        sc = sec["sign_check"]
        out.append(f"[targeted] secondary sign check: {sc['n_agree']} of {sc['n_eligible']} agree "
                   f"(share {sc['share']}, needs {sc['min_agreement']}); {sec['reading']}")
        if sc["readable"]:
            for name in ("share_toward_source_intact", "share_toward_source_exchanged",
                         "paired_difference_intact_minus_exchanged"):
                v = sec[name]
                out.append(f"[targeted] secondary {name}: {v['mean']:.4f} [{v['lo']:.4f}, {v['hi']:.4f}]")
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Targeted test reading (PLAN amendment 2026-12-10, items 3 and 4).")
    ap.add_argument("--losses", required=True, help="losses.jsonl of stopa_measure.py losses --pick listed")
    ap.add_argument("--steps", required=True, help="the steps file (targeted-sets-v1/steps.jsonl)")
    ap.add_argument("--config", required=True, help="config-targeted.yaml")
    ap.add_argument("--conditions", default=None, help="the conditions the losses must hold (default: the config's targeted.required, else intact,swapped,off)")
    ap.add_argument("--m0-losses", default=None, help="train-v1/m0/losses.jsonl")
    ap.add_argument("--m0-beside", default=None, help="targeted-sets-v1/m0_beside.jsonl")
    ap.add_argument("--m0-note", default=None, help="the label of the M0 beside samples (default: train-v1's M0)")
    ap.add_argument("--actions", default=None, help="actions.jsonl of stopa_measure.py actions (the secondary)")
    ap.add_argument("--out", required=True, help="the reading, json (not overwritten)")
    ap.add_argument("--summary", default=None, help="the reading without ids, json (not overwritten)")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    import stopa_common as C
    cfg = C.load_config(a.config)
    for p in (a.out, a.summary):
        if p and Path(p).exists():
            raise SystemExit(f"{p} exists; not overwritten")
    if (a.m0_losses is None) != (a.m0_beside is None):
        raise SystemExit("give --m0-losses and --m0-beside together")
    if a.m0_note is not None and a.m0_losses is None:
        raise SystemExit("--m0-note needs --m0-losses")
    t = cfg["targeted"]
    res = analyse(M.load_rows(a.losses), M.load_rows(a.steps), boot_of(cfg),
                  M.load_rows(a.m0_losses) if a.m0_losses else None,
                  M.load_rows(a.m0_beside) if a.m0_beside else None,
                  M.load_rows(a.actions) if a.actions else None, t.get("sign_check"),
                  t.get("primary_set", "decision"), t.get("control_set", "control"),
                  tuple(a.conditions.split(",")) if a.conditions else tuple(t.get("required") or M.REQUIRED),
                  t.get("reading_5"), t.get("least"))
    if a.m0_note is not None:
        for v in (res.get("m0_beside") or {}).values():
            v["note"] = a.m0_note
    res["inputs"] = {"losses": str(a.losses), "losses_sha256": C.sha256_file(a.losses),
                     "steps_sha256": C.sha256_file(a.steps),
                     "actions_sha256": C.sha256_file(a.actions) if a.actions else None}
    C.write_json(Path(a.out), res)
    if a.summary:
        C.write_json(Path(a.summary), strip_ids(res))
    print("[targeted] " + res["rule"])
    for line in lines(res):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
