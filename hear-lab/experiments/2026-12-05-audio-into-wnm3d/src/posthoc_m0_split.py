#!/usr/bin/env python3
"""Post hoc check 1 (PLAN amendment 2026-12-10): M0's per-sample action-loss differences split by line of sight, by
distance from the median plane and by whether the reference action turns. Description only.

  python posthoc_m0_split.py --train-run RUN/train-v1 --stopd-run RUN/stopd-v1 --out OUT_DIR
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import train_m0 as m0  # noqa: E402

OUTLIER = ("0383_840202_348", 3283)
SPAN = 32
BLOCK = 8
TURN_DEG = 15.0
LAT_EDGES = (0.0, 20.0, 45.0, 90.0000001)
BOOT = {"resamples": 10000, "level": 0.95, "seed": 20261207}
CONTRASTS = ("swapped", "off")


def wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def net_yaw(yaw_deg, start: int, end: int) -> float:
    return float(sum(wrap180(yaw_deg[i + 1] - yaw_deg[i]) for i in range(start, end)))


def total_turn(yaw_deg, start: int, end: int) -> float:
    return float(sum(abs(wrap180(yaw_deg[i + 1] - yaw_deg[i])) for i in range(start, end)))


def load_windows(stopd: Path) -> dict:
    out = {}
    with open(stopd / "windows" / "main" / "windows.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[(r["episode_id"], int(r["k"]))] = r
    return out


def n_kept(stopd: Path) -> dict:
    m = json.loads((stopd / "windows" / "main" / "clips_meta.json").read_text(encoding="utf-8"))
    return {e: int(v["n_kept"]) for e, v in m["per_episode"].items()}


def yaw_series(stopd: Path, eid: str) -> list:
    p = json.loads((stopd / "export" / "poses" / f"{eid}.json").read_text(encoding="utf-8"))
    frames = sorted(p["frames"], key=lambda fr: int(fr["frame"]))
    if [int(fr["frame"]) for fr in frames] != list(range(len(frames))):
        raise SystemExit(f"{eid}: pose frames are not 0..n-1")
    return [float(fr["world_yaw_deg"]) for fr in frames]


def sample_fields(paired, win, kept, stopd) -> dict:
    yaws = {}
    fields = {}
    missing = []
    for (eid, idx), d in paired.items():
        step = int(d["intact"]["step"])
        w = win.get((eid, step))
        if w is None:
            missing.append((eid, step))
            continue
        if int(w["frame"]) != 3 * step:
            raise SystemExit(f"{eid} step {step}: window frame {w['frame']} is not 3 * step")
        if eid not in yaws:
            yaws[eid] = yaw_series(stopd, eid)
        y = yaws[eid]
        nk = kept[eid]
        last = nk - 1
        end_full = min(step + SPAN, last)
        end_b1 = min(step + BLOCK, last)
        if 3 * last >= len(y):
            raise SystemExit(f"{eid}: kept frame {last} is past the poses ({len(y)} frames)")
        fields[(eid, idx)] = {
            "step": step, "n_kept": nk, "los": bool(w["los"]), "lateral_deg": float(w["lateral_deg"]),
            "azimuth_deg": float(w["azimuth_deg"]), "distance_m": float(w["distance_m"]), "enclosed": bool(w["enclosed"]),
            "net_yaw_full_deg": net_yaw(y, 3 * step, 3 * end_full), "net_yaw_block1_deg": net_yaw(y, 3 * step, 3 * end_b1),
            "total_turn_full_deg": total_turn(y, 3 * step, 3 * end_full),
            "padded_full": step + SPAN > last, "padded_block1": step + BLOCK > last}
    if missing:
        raise SystemExit(f"{len(missing)} samples do not join to a stop D window, e.g. {missing[:3]}")
    return fields


def lat_bin(x: float) -> str:
    a = abs(x)
    for lo, hi in zip(LAT_EDGES[:-1], LAT_EDGES[1:]):
        if lo <= a < hi:
            return f"[{lo:g}, {min(hi, 90.0):g}{']' if hi > 90 else ')'}"
    raise ValueError(x)


def cell(keys, diff_of, scene_of) -> dict:
    d = np.array([diff_of[k] for k in keys], dtype=float)
    sc = [scene_of[k] for k in keys]
    eps = {k[0] for k in keys}
    out = {"n_samples": len(keys), "n_episodes": len(eps), "n_scenes": len(set(sc))}
    if not keys:
        return out
    out["mean"] = float(d.mean())
    out["median"] = float(np.median(d))
    out["share_negative"] = float((d < 0).mean())
    s = float(d.sum())
    j = int(np.argmax(np.abs(d)))
    out["largest_abs_sample_diff"] = float(d[j])
    out["cell_sum"] = s
    out["largest_sample_share_of_sum"] = float(d[j] / s) if s != 0 else None
    if len(set(sc)) >= 3:
        b = m0.scene_bootstrap(d, sc, BOOT["resamples"], BOOT["level"], BOOT["seed"])
        out["ci95"] = [b["lo"], b["hi"]]
    else:
        out["ci95"] = None
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-run", required=True)
    ap.add_argument("--stopd-run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    train, stopd, out = Path(a.train_run), Path(a.stopd_run), Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"REFUSED: {out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)
    rows = m0.load_rows(train / "m0" / "losses.jsonl")
    paired = m0.pair_rows(rows, required=m0.REQUIRED)
    if len(paired) != 340:
        raise SystemExit(f"expected 340 samples, found {len(paired)}")
    if OUTLIER not in paired:
        raise SystemExit(f"the sample {OUTLIER} is not in losses.jsonl")
    win = load_windows(stopd)
    kept = n_kept(stopd)
    F = sample_fields(paired, win, kept, stopd)
    scene_of = {k: m0.scene_of(k[0]) for k in paired}
    diffs = {c: {k: float(paired[k]["intact"]["action_loss"]) - float(paired[k][c]["action_loss"]) for k in paired}
             for c in CONTRASTS}
    for c in CONTRASTS:
        _, _, ref = m0.differences(paired, c)
        mine = np.array([diffs[c][k] for k in sorted(paired)])
        if not np.array_equal(ref, mine):
            raise SystemExit(f"differences for {c} do not match train_m0.differences")
    groups = {
        "line_of_sight": lambda k: "line of sight" if F[k]["los"] else "out of sight",
        "off_median_plane_abs_lateral_deg": lambda k: lat_bin(F[k]["lateral_deg"]),
        "reference_turns_full_span": lambda k: "turns" if abs(F[k]["net_yaw_full_deg"]) >= TURN_DEG else "does not turn",
        "reference_turns_block1": lambda k: "turns" if abs(F[k]["net_yaw_block1_deg"]) >= TURN_DEG else "does not turn",
    }
    res = {"what": "post hoc check 1, PLAN amendment 2026-12-10; description only, no pass or fail",
           "bootstrap": BOOT, "turn_deg": TURN_DEG, "span_converted_frames": SPAN, "block1_converted_frames": BLOCK,
           "n_samples": len(paired), "n_scenes": len(set(scene_of.values())),
           "n_padded_full_span": int(sum(F[k]["padded_full"] for k in F)),
           "n_padded_block1": int(sum(F[k]["padded_block1"] for k in F)),
           "overall": {}, "splits": {}}
    variants = {"all": lambda k: True, "without_outlier": lambda k: k != OUTLIER}
    for c in CONTRASTS:
        res["overall"][f"intact - {c}"] = {v: cell([k for k in sorted(paired) if f(k)], diffs[c], scene_of)
                                           for v, f in variants.items()}
    for g, fn in groups.items():
        res["splits"][g] = {}
        labels = sorted({fn(k) for k in paired})
        for lab in labels:
            keys = [k for k in sorted(paired) if fn(k) == lab]
            res["splits"][g][lab] = {f"intact - {c}": {v: cell([k for k in keys if f(k)], diffs[c], scene_of)
                                                       for v, f in variants.items()} for c in CONTRASTS}
    o = paired[OUTLIER]
    same_ep = sorted(k for k in paired if k[0] == OUTLIER[0] and k != OUTLIER)
    rank = sorted(paired, key=lambda k: diffs["swapped"][k]).index(OUTLIER) + 1
    res_outlier = {
        "episode": OUTLIER[0], "dataset_index": OUTLIER[1], "scene": scene_of[OUTLIER],
        "losses": {c: {"action_loss": float(o[c]["action_loss"]), "dynamics_loss": float(o[c]["dynamics_loss"])} for c in o},
        "fields": F[OUTLIER], "rank_of_intact_minus_swapped_from_most_negative": rank,
        "share_of_summed_intact_minus_swapped": diffs["swapped"][OUTLIER] / sum(diffs["swapped"].values()),
        "share_of_summed_intact_minus_off": diffs["off"][OUTLIER] / sum(diffs["off"].values()),
        "other_samples_of_episode": [{"step": F[k]["step"], "intact - swapped": diffs["swapped"][k],
                                      "intact - off": diffs["off"][k], "los": F[k]["los"],
                                      "lateral_deg": F[k]["lateral_deg"], "net_yaw_full_deg": F[k]["net_yaw_full_deg"]}
                                     for k in same_ep],
        "visible_start": "not reported (train-split-v2-h20 and stopb-v1 hold only aggregate counts)"}
    (out / "outlier.json").write_text(json.dumps(res_outlier, indent=1) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    with open(out / "per_sample.jsonl", "w", encoding="utf-8") as f:
        for k in sorted(paired):
            f.write(json.dumps({"episode": k[0], "index": k[1], **F[k], "intact - swapped": diffs["swapped"][k],
                                "intact - off": diffs["off"][k]}) + "\n")
    print(json.dumps({"overall": res["overall"], "splits": res["splits"]}, indent=1))
    print(json.dumps(res_outlier, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
