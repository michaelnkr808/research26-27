#!/usr/bin/env python3
"""Post hoc, 2026-12-25: what the windows are on which E1's T1 tokens are one constant array, and what earlier readings
are on those windows and on the rest. Ours. Reads saved files only and writes no ids.

  python near_silent_read.py --results RESULTS --out OUT.json [--mlp-predictions P.npz] [--floor --workers N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "2026-12-03-encoder-check" / "src"))

import stopd_lib as lib  # noqa: E402

BOOT = {"resamples": 10000, "level": 0.95, "seed": 20261206}
GATE_BOOT = {"resamples": 10000, "level": 0.95, "seed": 20261207}
AUDIBLE_DBFS = -100.0
LEVEL_EDGES = (-200, -130, -100, -90, -80, -70, -60, -50, -40, -30, -20, 0)
FLOOR = 1e-10
SR, WINDOW_S = 44100, 10.08


def read_jsonl(p) -> list:
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def constant_windows(tokens_by_episode: dict) -> dict:
    h = {(e, k): hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
         for e, t in tokens_by_episode.items() for k, x in enumerate(t)}
    top, n = Counter(h.values()).most_common(1)[0]
    if n < 2:
        raise ValueError("no array of tokens occurs twice")
    return {k: v == top for k, v in h.items()}


def level_table(rows: list, gain_db: float, dead: dict) -> list:
    out = []
    for lo, hi in zip(LEVEL_EDGES[:-1], LEVEL_EDGES[1:]):
        m = [r for r in rows if lo <= r["level_dbfs"] + gain_db < hi]
        o = [r for r in m if not r["los"] and r["true_side"] != 0]
        side = Counter("none" if r["cue_side"] == 0 else "right" if r["cue_side"] == r["true_side"] else "wrong" for r in o)
        out.append({"from_dbfs": lo, "to_dbfs": hi, "windows": len(m), "constant": sum(dead[r["episode_id"], r["k"]] for r in m),
                    "out_of_sight": len(o), **{f"cue_{s}": side[s] / len(o) if o else None for s in ("right", "wrong", "none")}})
    return out


def share(keys, dead: dict, los: dict) -> dict:
    keys = list(keys)
    o = [k for k in keys if not los[k]]
    c = sum(dead[k] for k in keys)
    return {"windows": len(keys), "constant": c, "share": c / len(keys) if keys else None,
            "out_of_sight": len(o), "share_out_of_sight": sum(dead[k] for k in o) / len(o) if o else None}


def groups(keys, dead: dict, level: dict) -> dict:
    d = np.array([dead[k] for k in keys])
    v = np.array([level[k] for k in keys])
    return {"all": np.ones(len(keys), dtype=bool), "constant": d, "live": ~d, "live_above_-100_dbfs": ~d & (v > AUDIBLE_DBFS)}


def split_accuracy(keys, azimuth, preds, scene: dict, dead: dict, level: dict) -> dict:
    az, preds = np.asarray(azimuth, dtype=float), np.asarray(preds, dtype=float)
    out = {}
    for g, m in groups(keys, dead, level).items():
        b = lib.lr_block(az[m], preds[:, m], [scene[k] for k, x in zip(keys, m) if x], **BOOT)
        out[g] = {"n": b["n"], "n_scenes": b.get("n_scenes"), "balanced": b.get("balanced")}
    return out


def split_difference(keys, azimuth, preds_a, preds_b, scene: dict, dead: dict, level: dict) -> dict:
    out = {}
    az = np.asarray(azimuth, dtype=float)
    for g, m in groups(keys, dead, level).items():
        uniq, inv = np.unique([scene[k] for k, x in zip(keys, m) if x], return_inverse=True)
        S = len(uniq)
        counts = np.random.default_rng(BOOT["seed"]).multinomial(S, np.full(S, 1.0 / S), size=BOOT["resamples"]).astype(float)
        t = lib.side_of(az[m])
        side = [(t > 0).astype(float), (t < 0).astype(float)]

        def bal(p):
            c = lib.side_correct(az[m], np.asarray(p, dtype=float)[:, m])
            pt, bs = 0.0, 0.0
            with np.errstate(invalid="ignore", divide="ignore"):
                for s in side:
                    a, n = np.bincount(inv, weights=c * s, minlength=S), np.bincount(inv, weights=s, minlength=S)
                    pt, bs = pt + 0.5 * a.sum() / n.sum(), bs + 0.5 * (counts @ a) / (counts @ n)
            return pt, bs
        (pa, ba), (pb, bb) = bal(preds_a), bal(preds_b)
        d = (ba - bb)[~np.isnan(ba - bb)]
        lo, hi = np.quantile(d, [0.025, 0.975])
        out[g] = {"n": int(m.sum()), "mean": float(pa - pb), "lo": float(lo), "hi": float(hi)}
    return out


def split_gate(rows: list, dead: dict) -> dict:
    import targeted_read as T
    import train_m0 as M
    rows = [r for r in rows if r["set"] == "decision"]
    out = {}
    for g, keep in (("all", lambda d: True), ("constant", lambda d: d), ("live", lambda d: not d)):
        sel = [r for r in rows if keep(dead[r["episode"], int(r["step"])])]
        if not sel:
            out[g] = {"n": 0}
            continue
        paired = T.split_sets(sel)["decision"]
        _, scenes, d = M.differences(paired, "swapped", "action_loss")
        r = T.read_five(d, scenes, GATE_BOOT)
        out[g] = {"n": len(d), "n_scenes": len(set(scenes)), "step": r["step"], "reading": r["reading"],
                  "interval": {k: r["interval"][k] for k in ("mean", "lo", "hi")}}
        for c in ("feats_zeroed", "t1_zeroed", "off"):
            _, s2, d2 = M.differences(paired, c, "action_loss")
            iv = T.interval(d2, s2, GATE_BOOT)
            out[g][f"intact_minus_{c}"] = {k: iv[k] for k in ("mean", "lo", "hi")}
    return out


def mel_power(window: np.ndarray, gain_db: float) -> np.ndarray:
    import features as F
    x = F.ref_resample_16k((window * 10.0 ** (gain_db / 20.0)).astype(np.float32), SR)
    return np.abs(F.stft_frames(x, 512, 160)) ** 2 @ F.mel_fbanks(257, 0.0, 8000.0, 64, 16000)


def floored_episode(job) -> list:
    clip, rows, gain_db = job
    c = np.load(clip)
    n = lib.window_samples(WINDOW_S, SR)
    out = []
    for r in rows:
        p = mel_power(lib.cut_window(c, int(r["window_end_sample"]), n), gain_db)
        out.append((r["episode_id"], r["k"], float((p <= FLOOR).mean()), float((p[:, -100:] <= FLOOR).mean())))
    return out


def floor_summary(cells: list, dead: dict, los: dict, level: dict) -> dict:
    s = {(e, k): (a, b) for e, k, a, b in cells}
    out = {"constant_all_floored": sum(dead[k] and v[0] == 1 for k, v in s.items()),
           "constant_not_all_floored": sum(dead[k] and v[0] < 1 for k, v in s.items()),
           "live_all_floored": sum(not dead[k] and v[0] == 1 for k, v in s.items())}
    for g, f in (("line_of_sight", lambda k: los[k]), ("out_of_sight_live", lambda k: not los[k] and not dead[k]),
                 ("out_of_sight_live_above_-100_dbfs", lambda k: not los[k] and not dead[k] and level[k] > AUDIBLE_DBFS)):
        a = np.array([v for k, v in s.items() if f(k)])
        out[g] = {"n": len(a), "mean_share_floored": float(a[:, 0].mean()), "mean_share_floored_newest_second": float(a[:, 1].mean()),
                  "windows_over_half_floored": float((a[:, 0] > 0.5).mean())}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="the near-silent windows and the earlier readings on them")
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mlp-predictions", default=None)
    ap.add_argument("--floor", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    res = Path(a.results)
    run = res / "stopd-v1"
    gain = float(json.loads((run / "gain.json").read_text(encoding="utf-8"))["gain_db"])
    rows = [r for r in read_jsonl(run / "windows" / "main" / "windows.jsonl") if r["draw"] == "main"]
    tokens = {p.stem: np.load(p)["t1__two_ear"] for p in sorted((run / "features" / "main" / "e1").glob("*.npz"))}
    dead = constant_windows(tokens)
    key = lambda r: (r["episode_id"], r["k"])
    if {key(r) for r in rows} != set(dead):
        raise SystemExit("REFUSED: the windows and the token files do not hold the same windows")
    los, scene, level = ({key(r): r["los"] for r in rows}, {key(r): r["scene"] for r in rows},
                         {key(r): r["level_dbfs"] + gain for r in rows})
    out = {"what": "post hoc, 2026-12-25; stop D's windows, levels after its gain", "gain_db": gain,
           "loudest_constant_dbfs": max(level[k] for k in dead if dead[k]),
           "quietest_live_dbfs": min(level[k] for k in dead if not dead[k]),
           "median_line_of_sight_dbfs": float(np.median([level[k] for k in dead if los[k]])),
           "by_level": level_table(rows, gain, dead), "shares": {"all": share(dead, dead, los)}}
    for name in ("train_ids", "heldout_ids"):
        ids = set((res / "train-split-v2-h20" / f"{name}.txt").read_text(encoding="utf-8").split())
        out["shares"][f"h20_{name}"] = share([k for k in dead if k[0] in ids], dead, los)
    steps = read_jsonl(res / "targeted-sets-v1" / "steps.jsonl")
    for s in ("decision", "control"):
        out["shares"][s] = share([(r["episode"], r["step"]) for r in steps if r["set"] == s], dead, los)
    by = {}
    for r in read_jsonl(run / "predictions.jsonl"):
        if "/occluded/" in r["key"]:
            by.setdefault(r["key"], []).append(r)
    out["stopd_occluded"] = {k: split_accuracy([key(r) for r in v], [r["true_azimuth_deg"] for r in v],
                                               np.array([r["pred_azimuth_deg"] for r in v]).T, scene, dead, level)
                             for k, v in sorted(by.items())}
    x, y = by["ild_ipd/newest/b/occluded/all/two_ear"], by["t1/newest/b/occluded/all/two_ear"]
    if [key(r) for r in x] != [key(r) for r in y]:
        raise SystemExit("REFUSED: the two features' predictions are not on the same steps")
    P = lambda v: np.array([r["pred_azimuth_deg"] for r in v]).T
    out["stopd_ild_ipd_minus_t1"] = split_difference([key(r) for r in x], [r["true_azimuth_deg"] for r in x], P(x), P(y),
                                                     scene, dead, level)
    if a.mlp_predictions:
        z = np.load(a.mlp_predictions)
        ks = list(zip(z["episode_id"].tolist(), z["k"].tolist()))
        out["mlp_occluded"] = {f: split_accuracy(ks, z["azimuth_deg"], z[f"mlp_{f}_newest_b"], scene, dead, level)
                               for f in ("t1", "ild_ipd", "ild")}
        out["mlp_ild_ipd_minus_t1"] = split_difference(ks, z["azimuth_deg"], z["mlp_ild_ipd_newest_b"], z["mlp_t1_newest_b"],
                                                       scene, dead, level)
    out["decision_step_gate"] = {r: split_gate(read_jsonl(res / d / "targeted" / "losses.jsonl"), dead)
                                 for r, d in (("train-v1", "targeted-v1"), ("train-fs1", "train-fs1"))}
    if a.floor:
        by_ep = {}
        for r in rows:
            by_ep.setdefault(r["episode_id"], []).append(r)
        jobs = [(run / "windows" / "main" / "clips" / f"{e}.npy", v, gain) for e, v in by_ep.items()]
        with get_context("spawn").Pool(a.workers) as pool:
            out["floor"] = floor_summary([c for v in pool.imap_unordered(floored_episode, jobs) for c in v], dead, los, level)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("loudest_constant_dbfs", "quietest_live_dbfs", "shares")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
