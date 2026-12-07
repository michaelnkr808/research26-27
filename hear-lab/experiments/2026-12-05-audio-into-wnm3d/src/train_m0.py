#!/usr/bin/env python3
"""M0: the held-out loss read-out of the trained model (RUN-train.md section 8; PLAN S3-14). Ours.

Reads the per-sample rows that `stopa_measure.py losses --weights <final>` wrote (losses.jsonl: one row per held-out
sample and condition, every condition on the same batch, noise draw and timestep) and reports, per held-out sample,
the paired differences of the ACTION loss:

  intact - swapped   (the ears exchanged before the encoder, both streams)   the gate of S3-14
  intact - off       (the audio branch zeroed)                                read the same way
  intact - feats_zeroed, intact - t1_zeroed   (A5's two conditions)           reported only, never against a bar

The dynamics loss's differences are reported beside each. The statistic is the mean over samples; its 95 % interval
is a bootstrap over held-out SCENES with stop D's resampling (stopd_lib.lr_block: multinomial scene counts, 10,000
resamples, a fresh numpy default_rng(seed) per contrast, np.quantile with its default interpolation at 0.025 and
0.975), each resample's statistic the count-weighted sum of the scenes' summed differences over the count-weighted
number of samples. The gate (S3-14): if the interval of intact - swapped contains 0 (ends included), "null at this
size: closed-loop evaluation is not asked for"; otherwise the interval says which way. A per-scene table (episodes,
samples, mean difference, sign) and the number of scenes agreeing in sign with the overall mean; with --visibility
(jsonl lines {"episode_id", "visible_start"}) the same split by visible and not-visible start.

Rows that are not fully paired (a sample without every condition, or a condition twice) are refused.

  python train_m0.py --losses <m0 dir>/losses.jsonl --config ../config-train.yaml --out <m0 dir>/m0.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REQUIRED = ("intact", "swapped", "off")
REPORT_ONLY = ("feats_zeroed", "t1_zeroed")
GATED = "swapped"
LOSSES = ("action_loss", "dynamics_loss")
NULL_TEXT = "null at this size: closed-loop evaluation is not asked for"


def scene_of(episode_id: str) -> str:
    """Step 2 id <scene>_<trajectory> -> <scene> (the scene id itself holds one underscore, e.g. 0863_841785)."""
    s = str(episode_id).rsplit("_", 1)
    if len(s) != 2 or not s[0]:
        raise ValueError(f"not a Step 2 id: {episode_id!r}")
    return s[0]


def pair_rows(rows, required=REQUIRED) -> dict:
    """{(episode, index): {condition: row}}. Refuses a duplicate (sample, condition), a sample missing any condition
    that occurs anywhere in the rows, and rows without a required condition."""
    by = {}
    conds = set()
    for r in rows:
        k = (str(r["episode"]), int(r["index"]))
        c = str(r["condition"])
        conds.add(c)
        d = by.setdefault(k, {})
        if c in d:
            raise ValueError(f"condition {c!r} twice for sample {k}")
        d[c] = r
    missing_req = [c for c in required if c not in conds]
    if missing_req:
        raise ValueError(f"no rows for required conditions {missing_req}")
    unpaired = {k: sorted(conds - set(d)) for k, d in by.items() if set(d) != conds}
    if unpaired:
        ex = sorted(unpaired.items())[:3]
        raise ValueError(f"{len(unpaired)} samples are not fully paired (missing conditions), e.g. {ex}")
    for k, d in by.items():
        for c, r in d.items():
            for name in LOSSES:
                v = r.get(name)
                if v is None or not np.isfinite(float(v)):
                    raise ValueError(f"{name} missing or not finite for sample {k} condition {c}")
    return by


def differences(paired: dict, other: str, loss: str = "action_loss"):
    """(episodes, scenes, intact - other) per sample, in sorted sample order."""
    keys = sorted(paired)
    eps = [k[0] for k in keys]
    diff = np.array([float(paired[k]["intact"][loss]) - float(paired[k][other][loss]) for k in keys], dtype=float)
    return eps, [scene_of(e) for e in eps], diff


def scene_bootstrap(diff, scenes, resamples: int, level: float, seed: int) -> dict:
    """Mean of diff over samples with a quantile interval from a bootstrap over scenes (stop D's lr_block resampling)."""
    diff = np.asarray(diff, dtype=float)
    n = len(diff)
    if n == 0:
        raise ValueError("no samples")
    uniq, inv = np.unique(np.asarray(scenes), return_inverse=True)
    S = len(uniq)
    sums = np.bincount(inv, weights=diff, minlength=S)
    ns = np.bincount(inv, minlength=S).astype(float)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(S, np.full(S, 1.0 / S), size=int(resamples)).astype(float)
    a = (1.0 - level) / 2.0
    with np.errstate(invalid="ignore", divide="ignore"):
        boots = (counts @ sums) / (counts @ ns)
    b = boots[~np.isnan(boots)]
    lo, hi = np.quantile(b, [a, 1.0 - a])
    return {"mean": float(diff.mean()), "lo": float(lo), "hi": float(hi), "n_samples": int(n), "n_scenes": int(S),
            "resamples": int(resamples), "level": float(level), "seed": int(seed)}


def reading(ci: dict) -> str:
    """S3-14's reading of an interval of intact minus another condition (lower loss is better, so a negative
    difference means the intact audio helps)."""
    if ci["lo"] <= 0.0 <= ci["hi"]:
        return NULL_TEXT
    if ci["hi"] < 0.0:
        return "intact below: the interval lies below 0 (the action loss is lower with the intact audio)"
    return "intact above: the interval lies above 0 (the action loss is higher with the intact audio)"


def per_scene(eps, scenes, diff, overall_mean: float) -> dict:
    out = {}
    for s in sorted(set(scenes)):
        idx = [i for i, x in enumerate(scenes) if x == s]
        m = float(np.mean(diff[idx]))
        out[s] = {"n_episodes": len({eps[i] for i in idx}), "n_samples": len(idx), "mean_diff": m,
                  "sign": int(np.sign(m))}
    sgn = int(np.sign(overall_mean))
    agree = sum(1 for v in out.values() if v["sign"] == sgn and sgn != 0)
    return {"scenes": out, "overall_sign": sgn, "n_scenes_agreeing_in_sign": agree, "n_scenes": len(out)}


def contrast(paired: dict, other: str, boot: dict, visibility: dict | None = None) -> dict:
    res = {"contrast": f"intact - {other}"}
    for loss in LOSSES:
        eps, scenes, diff = differences(paired, other, loss)
        ci = scene_bootstrap(diff, scenes, boot["resamples"], boot["level"], boot["seed"])
        r = {"interval": ci}
        if loss == "action_loss":
            r["per_scene"] = per_scene(eps, scenes, diff, ci["mean"])
            if visibility is not None:
                miss = sorted({e for e in eps if e not in visibility})
                if miss:
                    raise ValueError(f"no visibility for {miss[:5]}")
                r["by_visibility"] = {}
                for name, flag in (("visible", True), ("not_visible", False)):
                    idx = [i for i, e in enumerate(eps) if visibility[e] is flag]
                    if not idx:
                        r["by_visibility"][name] = {"n_samples": 0}
                        continue
                    sub = scene_bootstrap(diff[idx], [scenes[i] for i in idx], boot["resamples"], boot["level"],
                                          boot["seed"])
                    sub["n_episodes"] = len({eps[i] for i in idx})
                    r["by_visibility"][name] = sub
        res[loss] = r
    return res


def analyse(rows, boot: dict, visibility: dict | None = None) -> dict:
    """The whole M0 read-out from losses.jsonl rows (pure)."""
    paired = pair_rows(rows)
    conds = sorted(set(next(iter(paired.values()))))
    eps = sorted({k[0] for k in paired})
    out = {"n_samples": len(paired), "n_episodes": len(eps), "n_scenes": len({scene_of(e) for e in eps}),
           "conditions": conds, "bootstrap": dict(boot), "statistic": "mean over held-out samples of intact minus the "
           "other condition's loss (per-sample pairs: same batch, noise draw and timestep)",
           "samples_per_episode": sorted({sum(1 for k in paired if k[0] == e) for e in eps})}
    sw = contrast(paired, GATED, boot, visibility)
    sw["reading"] = reading(sw["action_loss"]["interval"])
    sw["gate"] = "S3-14: the action loss's interval of intact - swapped; contains 0 -> " + NULL_TEXT
    off = contrast(paired, "off", boot, visibility)
    off["reading"] = reading(off["action_loss"]["interval"])
    out["intact_minus_swapped"] = sw
    out["intact_minus_off"] = off
    out["report_only"] = {c: dict(contrast(paired, c, boot, visibility), note="A5: reported only, no bar")
                          for c in REPORT_ONLY if c in conds}
    out["closed_loop_asked_for"] = sw["reading"] != NULL_TEXT
    return out


def load_rows(path) -> list:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def load_visibility(path) -> dict:
    return {r["episode_id"]: bool(r["visible_start"]) for r in load_rows(path)}


def boot_from_config(cfg: dict) -> dict:
    b = cfg["m0"]["bootstrap"]
    return {"resamples": int(b["resamples"]), "level": float(b["level"]), "seed": int(b["seed"])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--losses", required=True, help="losses.jsonl of stopa_measure.py losses")
    ap.add_argument("--config", required=True, help="config-train.yaml (m0.bootstrap)")
    ap.add_argument("--out", required=True, help="m0.json (not overwritten)")
    ap.add_argument("--visibility", default=None, help="optional jsonl {episode_id, visible_start}")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import stopa_common as C
    cfg = C.load_config(a.config)
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists; not overwritten")
    res = analyse(load_rows(a.losses), boot_from_config(cfg),
                  load_visibility(a.visibility) if a.visibility else None)
    res["losses_file"] = str(a.losses)
    C.write_json(Path(a.out), res)
    for name in ("intact_minus_swapped", "intact_minus_off"):
        ci = res[name]["action_loss"]["interval"]
        ps = res[name]["action_loss"]["per_scene"]
        print(f"[m0] {name}: mean {ci['mean']:.6g} [{ci['lo']:.6g}, {ci['hi']:.6g}] over {ci['n_samples']} samples, "
              f"{ci['n_scenes']} scenes; {ps['n_scenes_agreeing_in_sign']} of {ps['n_scenes']} scenes agree in sign; "
              f"{res[name]['reading']}")
    for c, r in res["report_only"].items():
        ci = r["action_loss"]["interval"]
        print(f"[m0] intact - {c} (reported only): mean {ci['mean']:.6g} [{ci['lo']:.6g}, {ci['hi']:.6g}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
