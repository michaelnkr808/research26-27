#!/usr/bin/env python3
"""PLAN amendment 2026-12-02, part 2: the known-answer check at the scored level, run after the peak check and before the
scored model stage, on the same machine. The 48 known-answer clips of bringup-v2 go through the bring-up's own Part 2
stage (run_model.py --stages ka: the same three inputs, prompt, rotations, scoring and pass bar) with one shared gain on
all 48 that takes their largest two-ear peak (peak_check.bringup_max_two_ear_peak) to the scored batch's largest two-ear
peak after its shared gain (peaks.json). Writes <out>/ka_check.json; run_scored.py refuses without a passing one for the
same gain and the same scenes.jsonl.

Exit 0: PASS. Exit 7: any other verdict (the scored stage is not run at this gain; copy off, destroy, the lead decides).
Exit 2: refused before any model run (config, peak check, clips). Exit 3: the bring-up stage failed.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

import _paths  # noqa: F401
import midasheng_lib as ml  # noqa: E402

BRINGUP_RUN_MODEL = Path(ml.__file__).resolve().parent / "run_model.py"


def ka_peak(clips_dir: Path) -> tuple:
    """(number of clips in clips.csv, largest absolute sample over their two-ear files). Runs in the release's
    environment (soundfile, no scipy); scipy on the Mac. Both read the float32 samples as written."""
    try:
        import soundfile as sf
        read = lambda p: sf.read(str(p), dtype="float32", always_2d=True)[0]
    except ImportError:
        from scipy.io import wavfile
        read = lambda p: wavfile.read(str(p))[1]
    with open(Path(clips_dir) / "clips.csv", encoding="utf-8", newline="") as fh:
        ids = [r["clip_id"] for r in csv.DictReader(fh)]
    top = 0.0
    for c in ids:
        x = read(Path(clips_dir) / "clips" / f"{c}_two_ear.wav")
        top = max(top, float(np.abs(np.asarray(x, dtype=np.float64)).max()))
    return len(ids), top


def plan(cfg: dict, out: Path, gen_dir: Path, clips_dir: Path) -> dict:
    """Checks and the gain; raises ValueError with the reason to refuse."""
    import peak_check
    import run_scored as rs
    kc = cfg.get("known_answer_check") or {}
    gain_db, _ = peak_check.shared_gain(cfg)
    ok, why = rs.peaks_ok(out, gen_dir, gain_db)
    if not ok:
        raise ValueError(why)
    pk = json.loads((out / "peaks.json").read_text(encoding="utf-8"))
    scored_top = float(pk["max_two_ear"])                     # after the shared gain (peak_check.py)
    n, top = ka_peak(clips_dir)
    ref = float(cfg["peak_check"]["bringup_max_two_ear_peak"])
    if n != int(kc["n_clips"]):
        raise ValueError(f"clips.csv lists {n} clips, the config wants {kc['n_clips']} (bringup-v2's known-answer clips)")
    if abs(top - ref) > float(kc["peak_tolerance"]):
        raise ValueError(f"the clips' largest two-ear peak is {top}, not the bring-up's {ref}: not bringup-v2's clips?")
    ka_db = 20 * math.log10(scored_top / top)
    return {"scored_shared_gain_db": gain_db, "scored_max_two_ear_after_gain": scored_top,
            "scenes_jsonl_sha256": pk["scenes_jsonl_sha256"], "ka_n_clips": n, "ka_max_two_ear_peak": top,
            "ka_gain_db": ka_db, "ka_gain_linear": 10 ** (ka_db / 20), "clips_dir": str(Path(clips_dir).resolve())}


def run_bringup_stage(args: list) -> int:
    """The bring-up's run_model.py (its pins, version and CUDA checks), stage ka alone, in its own process."""
    return subprocess.run([sys.executable, str(BRINGUP_RUN_MODEL), *args], env=os.environ.copy()).returncode


def main(argv=None, run_stage=run_bringup_stage) -> int:
    import yaml
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=_paths.EXP / "config.yaml")
    ap.add_argument("--gen-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="the model stage's output folder (holds peaks.json)")
    ap.add_argument("--clips-dir", type=Path, required=True, help="bringup-v2's known_answer folder (clips.csv, clips/)")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--repo-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    bad = ml.gate_problems(cfg)
    if bad:
        print(f"REFUSED: config values not confirmed: {bad}", file=sys.stderr)
        return 2
    res = a.out / "ka_check.json"
    ka_out = a.out / "known_answer_check"
    if res.exists() or ka_out.exists():
        print(f"REFUSED: {res} or {ka_out} exists; results are never overwritten", file=sys.stderr)
        return 2
    try:
        p = plan(cfg, a.out, a.gen_dir, a.clips_dir)
    except (ValueError, KeyError, OSError, RuntimeError, ImportError) as e:   # soundfile raises a RuntimeError subclass
        print(f"REFUSED: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    print(f"[known-answer] {p['ka_n_clips']} clips, largest two-ear {p['ka_max_two_ear_peak']:.4f} to the scored batch's "
          f"{p['scored_max_two_ear_after_gain']:.4f}: gain {p['ka_gain_db']:+.3f} dB (x{p['ka_gain_linear']:.4f})", flush=True)
    bcfg = (a.config.parent / cfg["model"]["bringup_config"]).resolve()
    rc = run_stage(["--config", str(bcfg), "--model-dir", str(a.model_dir), "--repo-dir", str(a.repo_dir),
                    "--clips-dir", str(a.clips_dir), "--out", str(ka_out), "--stages", "ka",
                    "--ka-gain-db", repr(p["ka_gain_db"])])
    if rc != 0:
        print(f"[stop] the bring-up's known-answer stage exited {rc}; no verdict", file=sys.stderr)
        return 3
    s = json.loads((ka_out / "known_answer" / "ka_summary.json").read_text(encoding="utf-8"))
    if s.get("shared_gain_db") is None or not math.isclose(float(s["shared_gain_db"]), p["ka_gain_db"], rel_tol=1e-9):
        print(f"[stop] the stage ran with gain {s.get('shared_gain_db')}, not {p['ka_gain_db']}", file=sys.stderr)
        return 3
    v = s["verdict"]
    out = {**p, "verdict": v["verdict"], "pass": v["verdict"] == "PASS", "bring_up_verdict_detail": v,
           "shares": {k: t["share_correct"] for k, t in s["tally"].items()}, "n_runs": s["n_runs"],
           "parser_check": s["parser_check"]}
    res.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(f"[known-answer] verdict {out['verdict']}; shares of runs correct {out['shares']}", flush=True)
    if not out["pass"]:
        print("[stop] the known-answer check did not pass at the scored level: the scored model stage is not run at "
              "this gain; copy off, destroy, the lead decides (PLAN amendment 2026-12-02).", file=sys.stderr)
        return 7
    return 0


if __name__ == "__main__":
    sys.exit(main())
