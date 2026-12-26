#!/usr/bin/env python3
"""What a fixed hiss in each ear would cover and what it does to the side probe, on saved sound (PLAN.md amendment "2026-12-26: a hiss in both ears").

  ear_noise_trial.py --results <results> --work <new local folder> --out <results/ear-noise-v1/trial.json> --workers 6

Sound: mesh-check-v1, repaired mesh, 500 rays, draw 1. Hiss: Gaussian, independent per ear, one draw per episode over the whole clip, its level
after the gain. The probe is side_probe.py's, unchanged, on the 70 old starts in acoustic sight; "part" is only how far to the side the source is.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUN = Path("windows") / "repaired-r500-d1"
RAW_DBFS, LEVELS, DRAWS, SEED = -44.0, {"proposed": 0.0, "source 10 dB quieter": 10.0}, 3, 20261226
FAR, NEAR = "20 degrees or more off", "nearer the middle"


def hiss(episode_id: str, n: int, raw_dbfs: float, draw: int = 0) -> np.ndarray:
    """Two independent channels of n samples, the same for the same episode."""
    rng = np.random.default_rng([SEED + draw, zlib.crc32(episode_id.encode("utf-8"))])
    return (rng.standard_normal((n, 2)) * 10 ** (raw_dbfs / 20)).T.astype(np.float32)


def noisy(job) -> None:
    source, target, raw, draw = job
    clip = np.load(source)
    if clip.shape[0] != 2:
        raise SystemExit("a clip is not two channels by samples")
    np.save(target, clip + hiss(source.stem, clip.shape[1], raw, draw))


def shares(rows: list, floor: float) -> dict:
    """Shares of windows above the hiss, by the clean sound's level (the window and its newest second)."""
    sets = {"in acoustic sight": [r for r in rows if r["los"]], "out of it": [r for r in rows if not r["los"]],
            "in sight, 2 m or more away, 60 degrees or more off": [r for r in rows if r["los"] and r["distance_m"] >= 2 and abs(r["azimuth_deg"]) >= 60]}
    return {k: {"windows": len(v), "above": float(np.mean([min(r["level_dbfs"], r["newest_dbfs"]) > floor for r in v]))} for k, v in sets.items()}


def brief(b: dict) -> dict:
    return {i: {k: round(b[i]["balanced"][k], 3) for k in ("mean", "lo", "hi")} for i in ("two_ear", "swapped", "one_channel")}


def probe(run: Path, inputs: Path, out: Path, workers: int) -> dict:
    for c in ("features", "read"):
        subprocess.run([sys.executable, str(HERE / "side_probe.py"), c, "--run", str(run), "--inputs", str(inputs), "--out", str(out), "--workers", str(workers)], check=True,
                       stdout=subprocess.DEVNULL)
    r = json.loads((out / "read.json").read_text(encoding="utf-8"))
    both = r["both"]
    return {"known_answer": {"windows": r["known_answer"]["windows"], **brief(r["known_answer"])},
            "starts": {"n": both["all"]["two_ear"]["n"], **brief(both["all"])}, **{k: {"n": v["two_ear"]["n"], **brief(v)} for k, v in both["by_part"].items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("--results", "--work", "--out"):
        ap.add_argument(k, type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    if a.work.exists() or a.out.exists():
        raise SystemExit("the work folder or the output exists; never overwritten")
    run, inputs = a.results / "mesh-check-v1", a.work / "inputs"
    rows = [json.loads(x) for x in (run / RUN / "windows.jsonl").read_text(encoding="utf-8").splitlines()]
    first = [r for r in rows if r["k"] == 0 and r["los"]]
    inputs.mkdir(parents=True)
    shutil.copy(a.results / "mesh-check-inputs" / "inputs.json", inputs)
    gain = float(json.loads((inputs / "inputs.json").read_text(encoding="utf-8"))["gain_db"])
    (inputs / "starts.jsonl").write_text("".join(json.dumps({"episode_id": r["episode_id"], "azimuth": r["azimuth_deg"], "set": "old", "part": FAR if abs(r["lateral_deg"]) >= 20 else NEAR}) + "\n"
                                                 for r in first), encoding="utf-8")
    raw = np.array([min(r["level_dbfs"], r["newest_dbfs"]) for r in rows if r["los"]]) + gain
    rep = {"what": __doc__.splitlines()[0], "gain_db": gain, "raw_dbfs": RAW_DBFS, "after_the_gain_dbfs": round(RAW_DBFS + gain, 1), "median_level_in_sight_after_the_gain_dbfs": round(float(np.median(raw)), 1),
           "share_above_the_hiss": {k: shares(rows, RAW_DBFS + d) for k, d in LEVELS.items()}, "probe": {"no hiss": probe(run, inputs, a.work / "clean", a.workers)}}
    print("no hiss", json.dumps(rep["probe"]["no hiss"]), flush=True)
    for name, louder in LEVELS.items():
        rep["probe"][name] = []
        for draw in range(DRAWS):
            r = a.work / "run"
            (r / RUN / "clips").mkdir(parents=True)
            shutil.copy(run / RUN / "windows.jsonl", r / RUN)
            with ProcessPoolExecutor(a.workers) as ex:
                list(ex.map(noisy, [(run / RUN / "clips" / f"{x['episode_id']}.npy", r / RUN / "clips" / f"{x['episode_id']}.npy", RAW_DBFS + louder, draw) for x in first]))
            rep["probe"][name].append(probe(r, inputs, a.work / f"{int(louder)}-{draw}", a.workers))
            shutil.rmtree(r)
            print(name, draw, json.dumps(rep["probe"][name][-1]), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
