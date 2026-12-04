"""Per-file left/right cues of the R1 renders (PLAN amendment 2026-12-04, "per-file cue measurement"; descriptive, ours).

For every one-source render of the main run (R1, 10 s and 30 s) one row: the ground-truth azimuth (+ left of the
listener's heading, ground_truth/<uid>.json) beside cues measured on audio/<uid>.wav, the two-ear file the encoders are
given (float32, channel 0 left). Whole-clip FFT, the same measures as the rough listening cue check of 2026-12-04
(results/listen-v1/listening/cue_check.txt), with one sign rule for all: positive = the left ear louder or earlier.

  ild_db_<band>     10 log10(left power / right power) in the band
  itd_ms_low        cross-correlation peak lag, 200 to 1,500 Hz, within +-1.2 ms; > 0: left leads
  itd_ms_low_phat   the same with the phase transform (each bin's magnitude set to 1)
  itd_ms_high_phat  1,500 to 6,000 Hz, phase transform
  r0_<band>         zero-lag correlation between the ears in the band (1: the same sound in both ears)

No bar and no reading rule: a table to look at. Runs on the CPU beside the encoders (RUN.md 2h), one process, and
writes cues/r1_cues.csv once at the end (never overwritten)."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ILD_BANDS = {"all": (20.0, None), "lt1k": (20.0, 1000.0), "1k_4k": (1000.0, 4000.0), "gt4k": (4000.0, None)}
R0_BANDS = {"200_800": (200.0, 800.0), "800_2k": (800.0, 2000.0), "2k_6k": (2000.0, 6000.0), "6k_16k": (6000.0, 16000.0)}
MAX_LAG_S = 0.0012
COLUMNS = (["uid", "length_s", "set", "room", "class", "azimuth_deg", "distance_m"]
           + [f"ild_db_{b}" for b in ILD_BANDS] + ["itd_ms_low", "itd_ms_low_phat", "itd_ms_high_phat"]
           + [f"r0_{b}" for b in R0_BANDS])


def _lag_ms(A: np.ndarray, B: np.ndarray, fr: np.ndarray, n: int, sr: int, lo: float, hi: float, phat: bool) -> float:
    """Peak of the band-limited cross-correlation within +-MAX_LAG_S, in ms, > 0 when the left ear leads.
    irfft(A conj(B))[k] = sum_t L[t+k] R[t]: with R[t] = L[t-d] (left earlier by d samples) the peak is at k = -d."""
    G = A * np.conj(B)
    if phat:
        G = G / (np.abs(G) + 1e-30)
    G = np.where((fr >= lo) & (fr <= hi), G, 0)
    cc = np.fft.irfft(G, n)
    m = int(round(MAX_LAG_S * sr))
    c = np.concatenate([cc[-m:], cc[:m + 1]])
    k = int(np.argmax(c)) - m
    return -k / sr * 1e3


def cues(x: np.ndarray, sr: int) -> dict:
    """x: (samples, 2), channel 0 left. The cue columns of one file."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 2:
        raise ValueError(f"two-ear audio expected, got shape {x.shape}")
    L, R = x[:, 0], x[:, 1]
    X = np.fft.rfft(x, axis=0)
    fr = np.fft.rfftfreq(len(x), 1.0 / sr)
    out = {}
    for name, (lo, hi) in ILD_BANDS.items():
        m = (fr >= lo) & (fr < (hi if hi is not None else sr / 2 + 1))
        p = (np.abs(X[m]) ** 2).sum(0)
        out[f"ild_db_{name}"] = float(10 * np.log10(p[0] / p[1])) if p[0] > 0 and p[1] > 0 else float("nan")
    n = 1 << int(np.ceil(np.log2(2 * len(L))))
    A, B = np.fft.rfft(L, n), np.fft.rfft(R, n)
    frn = np.fft.rfftfreq(n, 1.0 / sr)
    out["itd_ms_low"] = _lag_ms(A, B, frn, n, sr, 200.0, 1500.0, False)
    out["itd_ms_low_phat"] = _lag_ms(A, B, frn, n, sr, 200.0, 1500.0, True)
    out["itd_ms_high_phat"] = _lag_ms(A, B, frn, n, sr, 1500.0, 6000.0, True)
    for name, (lo, hi) in R0_BANDS.items():
        m = (fr >= lo) & (fr < hi)
        a, b = X[m, 0], X[m, 1]
        den = np.sqrt((np.abs(a) ** 2).sum() * (np.abs(b) ** 2).sum())
        out[f"r0_{name}"] = float(np.real((a * np.conj(b)).sum()) / den) if den > 0 else float("nan")
    return out


def r1_uids(run: Path) -> list:
    rows = [json.loads(l) for l in (run / "scenes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return sorted(r["uid"] for r in rows if r["level"] == "R1")


def row_for(run: Path, uid: str) -> dict:
    from scipy.io import wavfile
    gt = json.loads((run / "ground_truth" / f"{uid}.json").read_text(encoding="utf-8"))
    if len(gt["sources"]) != 1:
        raise SystemExit(f"STOP: {uid} has {len(gt['sources'])} sources; R1 has one")
    s = gt["sources"][0]
    sr, x = wavfile.read(str(run / "audio" / f"{uid}.wav"))
    return {"uid": uid, "length_s": gt["length_s"], "set": gt["set"], "room": gt["room"], "class": s["class"],
            "azimuth_deg": s["azimuth_deg"], "distance_m": s["distance_m"], **cues(x, int(sr))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None, help="the first N R1 uids in sorted order only (a check)")
    a = ap.parse_args(argv)
    out_dir = a.run / "cues"
    out = out_dir / "r1_cues.csv"
    if out.exists():
        raise SystemExit(f"{out} exists; results are never overwritten")
    uids = r1_uids(a.run)[: a.limit]
    missing = [u for u in uids if not (a.run / "audio" / f"{u}.wav").exists()]
    if missing:
        raise SystemExit(f"STOP: {len(missing)} R1 renders missing, first {missing[0]}")
    t0 = time.perf_counter()
    rows = []
    for i, u in enumerate(uids, 1):
        rows.append(row_for(a.run, u))
        if i % 200 == 0:
            print(f"[cues] {i}/{len(uids)} {time.perf_counter() - t0:.0f} s", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".csv.partial")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    os.replace(tmp, out)
    print(f"[cues] {len(rows)} rows -> {out} in {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
