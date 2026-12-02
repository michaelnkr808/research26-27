#!/usr/bin/env python3
"""PLAN S3 peak check, after the render and before any model run: the largest absolute sample over every scored clip
(two-ear and one-channel files of the rendered scenes of complete pairs). Stop (exit 4) if it is more than
peak_check.max_db_above (6 dB) above the bring-up's largest two-ear peak (peak_check.bringup_max_two_ear_peak, 3.4894,
the 48 bring-up clips, measured 2026-12-01); then the lead decides on one shared gain (never a per-clip gain).
Writes <out>/peaks.json (every file's peak, and the sha256 of the generator's scenes.jsonl, which run_scored.py checks);
run_scored.py refuses without a passing one. It also builds every question of the rendered scenes (questions.build_all),
so a truth that cannot be computed stops the run here (exit 5), right after the render. numpy, scipy, pyyaml.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

import _paths  # noqa: F401
import questions as qs  # noqa: E402


def peaks(gen_dir: Path, scene_uids) -> dict:
    from scipy.io import wavfile
    out = {}
    for uid in scene_uids:
        for kind in ("two_ear", "one_channel"):
            _sr, x = wavfile.read(str(Path(gen_dir) / "clips" / f"{uid}_{kind}.wav"))
            out[f"{uid}_{kind}"] = float(np.abs(np.asarray(x, dtype=np.float64)).max())
    return out


def shared_gain(cfg: dict) -> tuple:
    """PLAN S3's one shared gain: (gain in dB or None, linear factor). None (the default) is no gain."""
    g = (cfg.get("peak_check") or {}).get("shared_gain_db")
    if g is None:
        return None, 1.0
    if isinstance(g, bool) or not isinstance(g, (int, float)) or not math.isfinite(float(g)):
        raise ValueError(f"peak_check.shared_gain_db must be a number of dB or null, not {g!r}")
    return float(g), 10 ** (float(g) / 20)


def scenes_sha256(gen_dir: Path) -> str:
    import hashlib
    return hashlib.sha256((Path(gen_dir) / "scenes.jsonl").read_bytes()).hexdigest()


def verdict(pk: dict, ref: float, max_db: float) -> dict:
    two = [v for k, v in pk.items() if k.endswith("_two_ear")]
    one = [v for k, v in pk.items() if k.endswith("_one_channel")]
    top = max(pk.values()) if pk else None
    db = 20 * math.log10(top / ref) if top else None
    return {"n_files": len(pk), "max_two_ear": max(two) if two else None, "max_one_channel": max(one) if one else None,
            "max_all": top, "bringup_max_two_ear_peak": ref, "db_above_bringup": db, "max_db_above": max_db,
            "limit": ref * 10 ** (max_db / 20), "pass": top is not None and db <= max_db}


def main(argv=None) -> int:
    import yaml
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=_paths.EXP / "config.yaml")
    ap.add_argument("--gen-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="the model stage's output folder (peaks.json goes there)")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    gts = qs.load_scenes(a.gen_dir)
    try:
        built = qs.build_all(gts, cfg)
    except qs.TruthError as e:
        print(f"[stop] a question's truth cannot be computed from the ground truth: {e}", file=sys.stderr)
        return 5
    print(f"[questions] {len(gts)} scenes, {built['n_instances_asked']} questions asked, {built['n_runs']} runs; "
          f"not asked: {built['not_asked']}")
    uids = sorted(g["scene_uid"] for g in gts)
    pc = cfg["peak_check"]
    gain_db, gain = shared_gain(cfg)
    raw = peaks(a.gen_dir, uids)
    pk = {k: p * gain for k, p in raw.items()}          # the files as the model will get them (run_scored.py applies it)
    v = verdict(pk, float(pc["bringup_max_two_ear_peak"]), float(pc["max_db_above"]))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "peaks.json").write_text(json.dumps({"gen_dir": str(a.gen_dir.resolve()),
                                                  "scenes_jsonl_sha256": scenes_sha256(a.gen_dir),
                                                  "shared_gain_db": gain_db, "shared_gain_linear": gain, **v, "peaks": pk,
                                                  **({"peaks_before_gain": raw} if gain_db is not None else {})}, indent=1),
                                      encoding="utf-8")
    if gain_db is not None:
        print(f"[peaks] shared gain {gain_db:+.2f} dB (x{gain:.4f}) applied to every file (PLAN S3)")
    print(f"[peaks] {v['n_files']} files; largest two-ear {v['max_two_ear']}, one-channel {v['max_one_channel']}; "
          f"{v['db_above_bringup']:+.2f} dB against the bring-up's {v['bringup_max_two_ear_peak']} (limit {v['max_db_above']} dB): "
          f"{'PASS' if v['pass'] else 'STOP'}")
    if not v["pass"]:
        print("[stop] the scored batch peaks more than 6 dB above the bring-up clips: no model run; the lead decides on "
              "one shared gain (PLAN S3).", file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
