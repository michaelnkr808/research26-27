#!/usr/bin/env python3
"""Render noise test, post hoc (written 2026-12-05 after noise-v1, at the planning lead's request; descriptive only, no
rule). For the occluded steps of the 12 path episodes, between the two draws of arm B (draw 2 = the 1 mm listener lift)
at each ray count: how the side changes (side -> other side, side -> no cue, no cue -> side), and threshold-free
differences: the step records' ITD lag and window level difference (Step 2's estimate_itd, step2lib.py lines 88 to 124),
and the broadband level difference of each step's 0.1 s segment of the saved two-ear clip (render_audio.py line 221:
one step per step_samples, with crossfades at the joins).

  stopc_noise_posthoc.py --run RUN --out FILE
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import stopc_noise_analyze as na  # noqa: E402

PAIRS = {1: ("a-w21", "b-x1-d2"), 4: ("b-x4-d1", "b-x4-d2"), 16: ("b-x16-d1", "b-x16-d2")}


def transition(a: int, b: int) -> str:
    """Side change between two draws of one step (cue_side: -1, 0 = no cue, +1)."""
    a, b = int(a), int(b)
    if a == b:
        return "same_side" if a else "no_cue_both"
    if a and b:
        return "side_to_other_side"
    return "side_to_no_cue" if a else "no_cue_to_side"


def med(x):
    return statistics.median(x) if x else None


def segment_ild_db(clip, i: int, n: int):
    seg = clip[i * n:(i + 1) * n]
    el, er = float((seg[:, 0].astype("float64") ** 2).sum()), float((seg[:, 1].astype("float64") ** 2).sum())
    return 10.0 * math.log10(el / er) if el > 0 and er > 0 else None


def pair(run: Path, d1: str, d2: str) -> dict:
    from scipy.io import wavfile
    A, B = na.read_steps(run / "paths" / d1), na.read_steps(run / "paths" / d2)
    counts = {k: 0 for k in ("same_side", "no_cue_both", "side_to_other_side", "side_to_no_cue", "no_cue_to_side")}
    diffs = {"agree": {"itd_ms": [], "ild_db_window": [], "ild_db_broadband": []},
             "disagree": {"itd_ms": [], "ild_db_window": [], "ild_db_broadband": []}}
    for e in sorted(set(A) & set(B)):
        a, b = A[e], B[e]
        ca, cb = [wavfile.read(str(run / "paths" / d / "clips" / f"{e}_two_ear.wav"))[1] for d in (d1, d2)]
        n = ca.shape[0] // len(a)
        for i, (s, t) in enumerate(zip(a, b)):
            if s["los"]:
                continue
            k = transition(s["cue_side"], t["cue_side"])
            counts[k] += 1
            g = diffs["agree" if k in ("same_side", "no_cue_both") else "disagree"]
            if s["itd_ms"] is not None and t["itd_ms"] is not None:
                g["itd_ms"].append(abs(s["itd_ms"] - t["itd_ms"]))
            if s["ild_db"] is not None and t["ild_db"] is not None:
                g["ild_db_window"].append(abs(s["ild_db"] - t["ild_db"]))
            x, y = segment_ild_db(ca, i, n), segment_ild_db(cb, i, n)
            if x is not None and y is not None:
                g["ild_db_broadband"].append(abs(x - y))
    return {"pair": [d1, d2], "occluded_transitions": counts,
            "abs_diff_median": {g: {k: med(v) for k, v in d.items()} for g, d in diffs.items()},
            "n": {g: len(d["itd_ms"]) for g, d in diffs.items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; never overwritten")
    res = {"what": "post hoc, descriptive only (no rule); occluded steps by draw 1's ray test", "by_rays": {}}
    for k, (d1, d2) in PAIRS.items():
        r = pair(a.run, d1, d2)
        res["by_rays"][k] = r
        print(f"[posthoc] {k}x: {r['occluded_transitions']}; median |diff| disagreeing steps "
              f"{r['abs_diff_median']['disagree']}, agreeing steps {r['abs_diff_median']['agree']}")
    a.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
