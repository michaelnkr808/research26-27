"""Mac check of the closed-loop decoding fix (CODE.md "Closed-loop decoding of trained weights (audit 2026-12-20)"):
train-fs1's saved open-loop predictions decoded with the statistics the fixed server serves. Ours.

Rows of results/train-fs1/actions/actions.jsonl with condition intact hold physical deltas decoded with train-fs1's
statistics (actions: the model, ref_actions: the teacher). Each prediction is encoded back to the model's normalised
output with the trainer's action_normalization.json (its encode formula), then decoded twice by the release's q99
inverse (gammanav/vln/data/transform/state_action.py 32 to 35) and division by nav_action_scale (wnm_3d_server.py 277):
with the statistics the fixed server serves (stope_ckpt.MetadataSwap.served() on the files the evaluation config names,
sha256 checked) and with the release's (the release's action_normalization.json). Each step scale is set beside the
teacher's. Counts only, no ids.

Pass rule (written before the first run): the fixed decode equals the saved predictions to 1e-9; its median step length
is within 10 % of the teacher's; its share of near-zero steps and its left share are each within 0.05 of the teacher's.
A near-zero step is shorter than 0.15 m / 8, so a chunk of them travels less than the client's 0.15 m low-translation
stop (LOG 2026-12-20; the threshold is ours).
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

import stope_ckpt as CK

CHUNK = 8
LOW_TRANSLATION_M = 0.15
NEAR_ZERO_M = LOW_TRANSLATION_M / CHUNK
ROUND_TRIP_TOL = 1e-9
MEDIAN_REL_TOL = 0.10
SHARE_TOL = 0.05


def q99_inverse(z, stats):
    q01, q99 = np.asarray(stats["q01"], float), np.asarray(stats["q99"], float)
    return (np.asarray(z, float) + 1) / 2 * (q99 - q01) + q01


def encode(delta, stats, scale):
    q01, q99 = np.asarray(stats["q01"], float), np.asarray(stats["q99"], float)
    return 2 * ((np.asarray(delta, float) * scale) - q01) / (q99 - q01) - 1


def scale_summary(x) -> dict:
    x = np.asarray(x, float)
    steps = x.reshape(-1, 3)
    length = np.hypot(steps[:, 0], steps[:, 1])
    chunk_path = np.hypot(x[..., 0], x[..., 1]).sum(axis=-1)
    return {"n_steps": int(len(steps)), "step_m_median": float(np.median(length)),
            "near_zero_share": float((length < NEAR_ZERO_M).mean()), "left_share": float((steps[:, 2] > 0).mean()),
            "chunk_path_m_median": float(np.median(chunk_path)),
            "chunk_below_low_translation_share": float((chunk_path < LOW_TRANSLATION_M).mean())}


def verdict(fixed: dict, teacher: dict, round_trip: float) -> dict:
    checks = {"round_trip": round_trip <= ROUND_TRIP_TOL,
              "step_m_median": abs(fixed["step_m_median"] - teacher["step_m_median"]) <= MEDIAN_REL_TOL * teacher["step_m_median"],
              "near_zero_share": abs(fixed["near_zero_share"] - teacher["near_zero_share"]) <= SHARE_TOL,
              "left_share": abs(fixed["left_share"] - teacher["left_share"]) <= SHARE_TOL}
    return {"passed": all(checks.values()), "checks": checks,
            "rule": {"round_trip_tol": ROUND_TRIP_TOL, "median_rel_tol": MEDIAN_REL_TOL, "share_tol": SHARE_TOL,
                     "near_zero_m": NEAR_ZERO_M}}


def run(cfg_path: Path, actions: Path, trained_norm: Path, release_norm: Path, files_base: Path = None) -> dict:
    import yaml
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    files = CK.trained_files((cfg.get("server") or {}).get("trained_weights"), files_base or cfg_path.parent)
    swap = CK.MetadataSwap(files, tempfile.mkdtemp())
    served = CK.action_stats(swap.served())
    scale = float(CK.dig(swap.trained_conf, CK.NAV_SCALE_PATH, 1.0))
    tn = json.loads(trained_norm.read_text(encoding="utf-8"))
    rn = json.loads(release_norm.read_text(encoding="utf-8"))
    if {k: tn[k] for k in ("q01", "q99")} != served or float(tn["nav_action_scale"]) != scale:
        raise SystemExit("the trainer's action_normalization.json and its metadata.json or conf.yaml disagree")
    if float(rn["nav_action_scale"]) != scale:
        raise SystemExit("the release's nav_action_scale differs from the training run's")
    rows = [json.loads(x) for x in actions.read_text(encoding="utf-8").splitlines() if x.strip()]
    intact = [r for r in rows if r.get("condition") == "intact"]
    pred = np.array([r["actions"] for r in intact], float)
    ref = np.array([r["ref_actions"] for r in intact], float)
    z = encode(pred, tn, scale)
    fixed = q99_inverse(z, served) / scale
    old = q99_inverse(z, rn) / scale
    round_trip = float(np.abs(fixed - pred).max())
    teacher, fx = scale_summary(ref), scale_summary(fixed)
    return {"rows": {"all": len(rows), "intact": len(intact)}, "nav_action_scale": scale,
            "trained_files_sha256": {k: v["sha256"] for k, v in files.items()},
            "release_norm_sha256": CK.sha256_bytes(release_norm.read_bytes()),
            "served_action_stats": served, "release_action_stats": {k: rn[k] for k in ("q01", "q99")},
            "round_trip_max_abs": round_trip,
            "zero_output_decoded": {"fixed": (q99_inverse(encode(np.zeros(3), tn, scale), served) / scale).tolist(),
                                    "release": (q99_inverse(encode(np.zeros(3), tn, scale), rn) / scale).tolist()},
            "teacher": teacher, "fixed_decode": fx, "release_decode": scale_summary(old),
            "verdict": verdict(fx, teacher, round_trip)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="decode train-fs1's open-loop predictions with the fixed server's statistics")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--actions", type=Path, required=True)
    ap.add_argument("--trained-norm", type=Path, required=True)
    ap.add_argument("--release-norm", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--files-base", type=Path, default=None,
                    help="the folder the config's relative file names start from (default: the config's folder)")
    a = ap.parse_args(argv)
    rep = run(a.config, a.actions, a.trained_norm, a.release_norm, a.files_base)
    rep["command"] = " ".join(["closedloop_decode_fixcheck.py"] + list(sys.argv[1:] if argv is None else argv))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=1))
    return 0 if rep["verdict"]["passed"] else 5


if __name__ == "__main__":
    sys.exit(main())
