#!/usr/bin/env python3
"""Can the side be read at the new starts? Stop D's probe on their sound (PLAN.md amendment "2026-12-26: the source beside or behind", item 6).

  side_probe.py features --run <results/side-probe-v1> --inputs <results/side-probe-inputs> --out <local dir> --workers 8
  side_probe.py features ... --clean                                       (without the hiss, for the score reported beside; into another folder)
  side_probe.py read     --run ... --inputs ... --out <local dir>         (writes <local dir>/read.json, no ids)

Tested on the window that ends at the start, before anything has moved; trained on the windows of the first 2 m of the other half's walks.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import ear_noise as EN
import repaired_probe as RP
import stopd_lib as lib
from side_walks import WINDOWS

FIRST_M, SEED = 2.0, 20261226
GO, GO_LOW, NO = 0.80, 0.70, 0.65
PART_GO, PART_LOW = 0.65, 0.55
SWAPPED_MAX, ONE_CHANNEL_MAX = 0.30, 0.60
KNOWN = RP.KNOWN
BINS = {"60": (60,), "75 to 105": (75, 90, 105), "120 to 135": (120, 135), "150": (150,)}


def halves(scenes) -> dict:
    """Every scene to one of two halves, at random; all windows of a scene stay together."""
    s = sorted(set(scenes))
    order = np.random.default_rng(SEED).permutation(len(s))
    return {s[k]: int(i % 2) for i, k in enumerate(order)}


def known_answer(b: dict) -> bool:
    """The levels of the probe amendment of 2026-12-25, on the walks' later windows."""
    m = {i: b[i]["balanced"]["mean"] for i in ("two_ear", "swapped", "one_channel")}
    return bool(m["two_ear"] >= KNOWN["two_ear_min"] and m["swapped"] <= KNOWN["swapped_max"] and m["one_channel"] <= KNOWN["one_channel_max"])


def decide(everything: dict, parts: dict, known: bool) -> dict:
    """Item 6's rule. everything: input to score; parts: part to the two-ear score; known: the known answer came out."""
    if not known:
        return {"reading": "not read: the known answer is missed, goes to hear-planning"}
    two = everything["two_ear"]["balanced"]
    controls = bool(everything["swapped"]["balanced"]["mean"] <= SWAPPED_MAX and everything["one_channel"]["balanced"]["mean"] <= ONE_CHANNEL_MAX)
    ok = {p: bool(b["balanced"]["mean"] >= PART_GO and b["balanced"]["lo"] >= PART_LOW) for p, b in parts.items()}
    if two["mean"] < NO:
        reading = "NO"
    elif two["mean"] >= GO and two["lo"] >= GO_LOW and controls and all(ok.values()):
        reading = "GO"
    else:
        reading = "goes to hear-planning"
    return {"reading": reading, "controls_pass": controls, "parts_pass": ok}


def cmd_features(a) -> int:
    from stopd_audio import ref_episode
    cfg, xcfg = RP.config()
    gain = float(json.loads((a.inputs / "inputs.json").read_text(encoding="utf-8"))["gain_db"])
    mine = {json.loads(x)["episode_id"] for x in (a.inputs / "starts.jsonl").read_text(encoding="utf-8").splitlines()}
    by = {}
    for r in RP.load(a.run / WINDOWS):
        if r["episode_id"] in mine:
            by.setdefault(r["episode_id"], []).append(r)
    a.out.mkdir(parents=True)
    audio = {**cfg["audio"], "ear_noise_dbfs": None if a.clean else EN.RAW_DBFS}
    (a.out / "features_meta.json").write_text(json.dumps({"ear_noise_dbfs": audio["ear_noise_dbfs"]}) + "\n", encoding="utf-8")
    os.environ.update({k: "1" for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS")})
    jobs = [{"episode_id": e, "clip": str((a.run / WINDOWS).parent / "clips" / f"{e}.npy"), "rows": v, "audio": audio, "sr": 44100, "gain_db": gain,
             "ref": xcfg["encoders"]["ref"], "inputs": list(cfg["features"]["inputs"]), "ref_rate_hz": float(cfg["features"]["ref_rate_hz"]),
             "out": str(a.out / f"{e}.npz")} for e, v in by.items()]
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=get_context("spawn")) as ex:
        print(f"[features] {len(jobs)} walks, {sum(x['n'] for x in ex.map(ref_episode, jobs))} windows", flush=True)
    return 0


def cmd_read(a) -> int:
    import readout as ro
    import stopd_analyze as SA
    cfg, xcfg = RP.config()
    P, bs = SA.probe_cfg(cfg, xcfg), SA.scoring_cfg(cfg)["bootstrap"]
    start = {r["episode_id"]: r for r in RP.load(a.inputs / "starts.jsonl")}
    rows = [r for r in RP.load(a.run / WINDOWS) if r["episode_id"] in start]
    eps = list(dict.fromkeys(r["episode_id"] for r in rows))
    z = {e: np.load(a.out / f"{e}.npz") for e in eps}
    F = {i: np.concatenate([z[e][f"ild_ipd__{i}"] for e in eps]) for i in cfg["features"]["inputs"]}
    n = F["two_ear"].shape[2] // 3
    cut = {"both": slice(0, 3 * n), "level": slice(0, n), "phase": slice(n, 3 * n)}
    scene = [r["scene"] for r in rows]
    half = halves(scene)
    fold = np.array([half[s] for s in scene])
    az = np.array([float(r["azimuth_deg"]) for r in rows])
    audible = np.array([EN.audible(r) for r in rows])
    first = np.array([r["k"] == 0 for r in rows])
    near = np.array([r["frame"] * 0.05 <= FIRST_M for r in rows])
    part = np.array([start[r["episode_id"]]["part"] for r in rows])
    where = np.array([start[r["episode_id"]]["set"] for r in rows])
    angle = np.array([abs(start[r["episode_id"]]["azimuth"]) for r in rows])
    asked = np.array([start[r["episode_id"]]["azimuth"] for r in rows], dtype=float)
    if np.abs((az - asked + 180) % 360 - 180)[first].max() > 1.0:
        raise SystemExit("a start's rendered azimuth is not the drawn one")

    def fitted(name):
        X = {i: lib.form(F[i][:, :, cut[name]], "newest") for i in F}
        pred = {i: np.zeros((len(P["seeds"]), len(rows))) for i in F}
        for f in (0, 1):
            tr, te = (fold != f) & near & audible, np.flatnonzero(fold == f)
            ms = [ro.AzimuthProbe(P, s, "cpu").fit(X["two_ear"][tr], az[tr]) for s in P["seeds"]]
            for i in F:
                pred[i][:, te] = SA.stack_pred(ms, X[i][te])
        return pred

    def score(pred, mask):
        ix = np.flatnonzero(mask)
        return {i: lib.lr_block(az[ix], pred[i][:, ix], [scene[j] for j in ix], bs["resamples"], bs["level"], bs["seed"]) for i in pred}

    test = first & audible
    later = ~first & near & audible & np.array([bool(r["los"]) and abs(r["lateral_deg"]) >= RP.LEAST_DEG for r in rows])
    out = {"what": "PLAN amendment 2026-12-26, item 6: the side at the new starts, before anything has moved",
           "bars": {"go": [GO, GO_LOW], "no_under": NO, "each_part": [PART_GO, PART_LOW], "swapped_max": SWAPPED_MAX, "one_channel_max": ONE_CHANNEL_MAX, "known": KNOWN},
           "ear_noise_dbfs_before_the_gain": json.loads((a.out / "features_meta.json").read_text(encoding="utf-8"))["ear_noise_dbfs"], "audible_above_dbfs_before_the_gain": EN.RAW_DBFS,
           "starts": int(first.sum()), "audible_starts": int(test.sum()), "scenes": len(set(scene)), "trained_windows": int((near & audible).sum())}
    fits = {"both": fitted("both")}
    out["known_answer"] = {**score(fits["both"], later), "windows": int(later.sum())}
    out["known_answer"]["passes"] = known_answer(out["known_answer"])
    if not out["known_answer"]["passes"]:
        out["decision"] = decide({}, {}, False)
        (a.out / "read.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(out["decision"]))
        return 0
    for name in cut:
        p = fits.get(name) or fitted(name)
        q = {"all": score(p, test), "by_part": {k: score(p, test & (part == k)) for k in sorted(set(part))},
             "by_angle": {k: score(p, test & np.isin(angle, v)) for k, v in BINS.items()}, "by_set": {k: score(p, test & (where == k)) for k in sorted(set(where))}}
        e = np.abs((np.median(p["two_ear"], axis=0) - az + 180) % 360 - 180)[test]
        q["angle_error_deg_50_90"] = np.quantile(e, [0.5, 0.9]).round(1).tolist()
        out[name] = q
        print(name, q["all"]["two_ear"]["balanced"], flush=True)
    out["decision"] = decide(out["both"]["all"], {k: v["two_ear"] for k, v in out["both"]["by_part"].items()}, True)
    (a.out / "read.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out["decision"]))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("features", "read"):
        s = sub.add_parser(c)
        for k in ("run", "inputs", "out"):
            s.add_argument(f"--{k}", required=True, type=Path)
        s.add_argument("--workers", type=int, default=6)
        if c == "features":
            s.add_argument("--clean", action="store_true")
    a = ap.parse_args(argv)
    return {"features": cmd_features, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
