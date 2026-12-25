#!/usr/bin/env python3
"""Stop D's probe on mesh-check-v1's repaired sound (PLAN.md amendment "2026-12-25: a probe on the repaired sound").

  repaired_probe.py features --run <results/mesh-check-v1> --inputs <results/mesh-check-inputs> --out <local dir> --workers 6
  repaired_probe.py read     --run ... --inputs ... --stopd <results/stopd-v1> --out <local dir>     (writes <local dir>/read.json, no ids)
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path[:0] = [str(HERE), str(EXP.parent / "2026-11-26-step2-audio-check" / "src"), str(EXP.parent / "2026-12-03-encoder-check" / "src")]

import stopd_lib as lib  # noqa: E402

RAYS = (500, 5000)
AUDIBLE, LEAST_DEG, AHEAD_M = -100.0, 20.0, 2.0
KNOWN = {"two_ear_min": 0.85, "swapped_max": 0.20, "one_channel_max": 0.60}
GO, GO_LOW, NO = 0.65, 0.55, 0.60


def load(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def config():
    import yaml
    cfg = yaml.safe_load((EXP / "config-stopd.yaml").read_text(encoding="utf-8"))
    return cfg, yaml.safe_load((EXP / cfg["features"]["encoder_check_config"]).read_text(encoding="utf-8"))


def cmd_features(a) -> int:
    from stopd_audio import ref_episode
    cfg, xcfg = config()
    gain = float(json.loads((a.inputs / "inputs.json").read_text(encoding="utf-8"))["gain_db"])
    for rays in RAYS:
        wdir, odir = a.run / "windows" / f"repaired-r{rays}-d1", a.out / f"r{rays}"
        odir.mkdir(parents=True)
        by = {}
        for r in load(wdir / "windows.jsonl"):
            by.setdefault(r["episode_id"], []).append(r)
        jobs = [{"episode_id": e, "clip": str(wdir / "clips" / f"{e}.npy"), "rows": v, "audio": cfg["audio"], "sr": 44100, "gain_db": gain,
                 "ref": xcfg["encoders"]["ref"], "inputs": list(cfg["features"]["inputs"]),
                 "ref_rate_hz": float(cfg["features"]["ref_rate_hz"]), "out": str(odir / f"{e}.npz")} for e, v in by.items()]
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=get_context("spawn")) as ex:
            n = sum(x["n"] for x in ex.map(ref_episode, jobs))
        print(f"[features] {rays} rays: {len(jobs)} episodes, {n} windows", flush=True)
    return 0


def decide(b: dict) -> str:
    m, lo = b["balanced"]["mean"], b["balanced"]["lo"]
    return "GO" if m >= GO and lo >= GO_LOW else "NO" if m < NO else "goes to hear-planning"


def cmd_read(a) -> int:
    import near_silent_why as W
    import readout as ro
    import step2lib as s2
    import stopd_analyze as SA
    cfg, xcfg = config()
    P, bs = SA.probe_cfg(cfg, xcfg), SA.scoring_cfg(cfg)["bootstrap"]
    gain = float(json.loads((a.inputs / "inputs.json").read_text(encoding="utf-8"))["gain_db"])
    folds = json.loads((a.stopd / "split.json").read_text(encoding="utf-8"))["fold_of_scene"]
    old = {(r["episode_id"], r["k"]): r["los"] for r in load(a.run / "windows" / "old-r500-d1" / "windows.jsonl")}
    poses = {}
    out = {"what": "PLAN amendment 2026-12-25, a probe on the repaired sound", "bars": {"known": KNOWN, "go": [GO, GO_LOW], "no_under": NO}}
    for rays in RAYS:
        rows = load(a.run / "windows" / f"repaired-r{rays}-d1" / "windows.jsonl")
        eps = list(dict.fromkeys(r["episode_id"] for r in rows))
        z = {e: np.load(a.out / f"r{rays}" / f"{e}.npz") for e in eps}
        F = {i: np.concatenate([z[e][f"ild_ipd__{i}"] for e in eps]) for i in cfg["features"]["inputs"]}
        n = F["two_ear"].shape[2] // 3
        cut = {"level": slice(0, n), "phase": slice(n, 3 * n), "both": slice(0, 3 * n)}
        scene = [r["scene"] for r in rows]
        fold = np.array([folds[s] for s in scene])
        az = np.array([float(r["azimuth_deg"]) for r in rows])
        way, way_lat = np.zeros(len(rows)), np.zeros(len(rows))
        for i, r in enumerate(rows):
            e = r["episode_id"]
            if e not in poses:
                poses[e] = json.loads((a.inputs / "poses" / "poses" / f"{e}.json").read_text(encoding="utf-8"))["frames"]
            eyes = np.array([f["gs_eye"] for f in poses[e]], dtype=float)
            far = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(eyes[r["frame"]:], axis=0), axis=1))])
            j = min(int(np.searchsorted(far, AHEAD_M)), len(far) - 1)
            if far[j] > 1e-6:
                d = s2.source_direction(eyes[r["frame"]], poses[e][r["frame"]]["gs_forward"], eyes[r["frame"] + j])
                way[i], way_lat[i] = d["azimuth_deg"], d["lateral_deg"]
        los = np.array([bool(r["los"]) for r in rows])
        hidden = np.array([not r["los"] and not old[r["episode_id"], r["k"]] for r in rows])
        audible = np.array([min(r["level_dbfs"], r["newest_dbfs"]) + gain > AUDIBLE for r in rows])
        lateral = np.array([abs(r["lateral_deg"]) >= LEAST_DEG for r in rows])
        first = np.array([r["k"] == 0 for r in rows])
        enclosed = np.array([bool(r["enclosed"]) for r in rows])

        def fitted(name, frm, train, target):
            X = {i: lib.form(F[i][:, :, cut[name]], frm) for i in F}
            pred = {i: np.zeros((len(P["seeds"]), len(rows))) for i in F}
            for f in (0, 1):
                tr, te = (fold != f) & train, np.flatnonzero(fold == f)
                ms = [ro.AzimuthProbe(P, s, "cpu").fit(X["two_ear"][tr], target[tr]) for s in P["seeds"]]
                for i in F:
                    pred[i][:, te] = SA.stack_pred(ms, X[i][te])
            return pred

        def score(pred, mask, target):
            ix = np.flatnonzero(mask)
            return {i: lib.lr_block(target[ix], pred[i][:, ix], [scene[j] for j in ix], bs["resamples"], bs["level"], bs["seed"]) for i in pred}

        test = hidden & audible & lateral
        res = {"windows": len(rows), "tested": int(test.sum()), "trained": int((hidden & audible).sum())}
        k = score(fitted("both", "newest", np.ones(len(rows), bool), az), los & lateral, az)
        res["known_answer"] = {**k, "passes": bool(k["two_ear"]["balanced"]["mean"] >= KNOWN["two_ear_min"]
                                                    and k["swapped"]["balanced"]["mean"] <= KNOWN["swapped_max"]
                                                    and k["one_channel"]["balanced"]["mean"] <= KNOWN["one_channel_max"])}
        if res["known_answer"]["passes"]:
            res["source_side"], res["way_there"] = {}, {}
            kept = {"way": way, "way_lat": way_lat, "tested": test, "hidden": hidden, "audible": audible}
            for frm in ("newest", "mean10"):
                for name in cut:
                    p = fitted(name, frm, hidden & audible, az)
                    q = {"all": score(p, test, az), "first_windows": score(p, test & first, az),
                         "source_inside_another_box": score(p, test & enclosed, az), "source_free": score(p, test & ~enclosed, az)}
                    res["source_side"][f"{name}/{frm}"] = q
                    has = way_lat != 0
                    w = fitted(name, frm, hidden & audible & has, way)
                    kept[f"side__{name}__{frm}"], kept[f"way__{name}__{frm}"] = p["two_ear"], w["two_ear"]
                    res["way_there"][f"{name}/{frm}"] = score(w, hidden & audible & (np.abs(way_lat) >= LEAST_DEG), way)
                    print(rays, name, frm, q["all"]["two_ear"]["balanced"], flush=True)
            np.savez(a.out / f"pred-r{rays}.npz", **kept)
            res["stop_d_way"] = score(fitted("both", "newest", ~los, az), test, az)
            res["reading"] = decide(res["source_side"]["both/newest"]["all"]["two_ear"])
            res["reading_mean_form"] = decide(res["source_side"]["both/mean10"]["all"]["two_ear"])
        else:
            res["reading"] = "not read: the known answer is missed"
        out[f"r{rays}"] = res
        print(rays, res["reading"], flush=True)
    (a.out / "read.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("features", "read"):
        s = sub.add_parser(c)
        for k in ("run", "inputs", "out"):
            s.add_argument(f"--{k}", required=True, type=Path)
        s.add_argument("--workers", type=int, default=6)
        s.add_argument("--stopd", type=Path)
    a = ap.parse_args(argv)
    return {"features": cmd_features, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
