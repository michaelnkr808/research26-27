#!/usr/bin/env python3
"""Targeted test, sample selection by geometry alone (PLAN amendment 2026-12-10, targeted open-loop test).

  python targeted_sets.py --stopd-run RUN/stopd-v1 --train-run RUN/train-v1 --heldout RUN/train-split-v2-h20/heldout_ids.txt --out OUT_DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import posthoc_m0_split as P  # noqa: E402

DEC_LAT = 45.0
CTL_LAT = 20.0
TURN = 15.0
SPAN = 32
BLOCK = 8


def steps_of(stopd: Path, held: list, m0: set) -> list:
    win = P.load_windows(stopd)
    kept = P.n_kept(stopd)
    rows = []
    for e in held:
        y = P.yaw_series(stopd, e)
        last = kept[e] - 1
        for k in range(kept[e]):
            w = win[(e, k)]
            if int(w["frame"]) != 3 * k:
                raise SystemExit(f"{e} k {k}: frame {w['frame']} is not 3k")
            net = P.net_yaw(y, 3 * k, 3 * min(k + SPAN, last))
            rows.append({"episode": e, "scene": P.m0.scene_of(e), "step": k, "los": bool(w["los"]),
                         "lateral_deg": float(w["lateral_deg"]), "azimuth_deg": float(w["azimuth_deg"]),
                         "net_yaw_32_deg": net, "net_yaw_block1_deg": P.net_yaw(y, 3 * k, 3 * min(k + BLOCK, last)),
                         "block1_padded": k + BLOCK > last, "in_m0": (e, k) in m0})
    return rows


def which_set(r: dict):
    if (not r["los"]) and abs(r["lateral_deg"]) >= DEC_LAT and abs(r["net_yaw_32_deg"]) >= TURN and not r["block1_padded"]:
        return "decision"
    if r["los"] and abs(r["lateral_deg"]) < CTL_LAT and abs(r["net_yaw_32_deg"]) < TURN:
        return "control"
    return None


def count(rows: list) -> dict:
    return {"steps": len(rows), "episodes": len({r["episode"] for r in rows}), "scenes": len({r["scene"] for r in rows})}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stopd-run", required=True)
    ap.add_argument("--train-run", required=True)
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"REFUSED: {out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)
    held = [x for x in Path(a.heldout).read_text(encoding="utf-8").split() if x]
    m0 = {(r["episode"], int(r["step"])) for r in P.m0.load_rows(Path(a.train_run) / "m0" / "losses.jsonl")}
    rows = steps_of(Path(a.stopd_run), held, m0)
    for r in rows:
        r["set"] = which_set(r)
    sel = [r for r in rows if r["set"] and not r["in_m0"]]
    beside = [r for r in rows if r["set"] and r["in_m0"]]
    with open(out / "steps.jsonl", "w", encoding="utf-8") as f:
        for r in sel:
            f.write(json.dumps(r) + "\n")
    with open(out / "m0_beside.jsonl", "w", encoding="utf-8") as f:
        for r in beside:
            f.write(json.dumps(r) + "\n")
    c = {"definitions": {"decision": f"not los, |lateral| >= {DEC_LAT}, |net yaw over {SPAN} kept frames| >= {TURN}, block 1 not padded",
                         "control": f"los, |lateral| < {CTL_LAT}, |net yaw over {SPAN} kept frames| < {TURN}"},
         "heldout_episodes": len(held), "all_steps": count(rows),
         "decision": count([r for r in sel if r["set"] == "decision"]),
         "control": count([r for r in sel if r["set"] == "control"]),
         "m0_beside": {"decision": count([r for r in beside if r["set"] == "decision"]),
                       "control": count([r for r in beside if r["set"] == "control"])},
         "steps_jsonl_sha256": hashlib.sha256((out / "steps.jsonl").read_bytes()).hexdigest()}
    (out / "counts.json").write_text(json.dumps(c, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(c, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
