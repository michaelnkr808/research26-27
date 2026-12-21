import argparse
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evalfs1_read as ER

NAV_SCALE = 4.0
CHUNK = 8
STILL_M = 1e-3


def decode(norm_action, stats):
    q01, q99 = np.asarray(stats["q01"], float), np.asarray(stats["q99"], float)
    return (((np.asarray(norm_action, float) + 1) * 0.5) * (q99 - q01) + q01) / NAV_SCALE


def encode(delta, stats):
    q01, q99 = np.asarray(stats["q01"], float), np.asarray(stats["q99"], float)
    return 2 * ((np.asarray(delta, float) * NAV_SCALE) - q01) / (q99 - q01) - 1


def redecode(delta, trained, served):
    return decode(encode(delta, trained), served)


def step_summary(x):
    x = np.asarray(x, float).reshape(-1, 3)
    return {"step_m_median": float(np.median(np.hypot(x[:, 0], x[:, 1]))),
            "dyaw_deg_mean": float(np.degrees(x[:, 2].mean())),
            "left_share": float((x[:, 2] > 0).mean())}


def open_loop(actions_path, trained, served):
    rows = [json.loads(l) for l in open(actions_path) if json.loads(l)["condition"] == "intact"]
    pred = np.array([r["actions"] for r in rows], float)
    ref = np.array([r["ref_actions"] for r in rows], float)
    shown = redecode(pred.reshape(-1, 3), trained, served).reshape(pred.shape)
    zero = redecode(np.zeros(3), trained, served)
    return {"samples": len(rows),
            "teacher": step_summary(ref), "model_own_stats": step_summary(pred),
            "model_release_stats": step_summary(shown),
            "block_left_share_own": float((pred[:, :, 2].sum(1) > 0).mean()),
            "block_left_share_release": float((shown[:, :, 2].sum(1) > 0).mean()),
            "zero_action_decoded": [float(v) for v in zero],
            "zero_action_dyaw_deg": math.degrees(float(zero[2])),
            "zero_action_chunk_m": CHUNK * float(np.hypot(zero[0], zero[1]))}


def frames(path):
    d = defaultdict(dict)
    for l in open(path):
        r = json.loads(l)
        d[r["episode_id"]][r["frame"]] = r
    move, yaw = [], []
    for f in d.values():
        for k in range(1, max(f) + 1):
            a, b = f[k - 1], f[k]
            move.append(math.hypot(b["eye"][0] - a["eye"][0], b["eye"][1] - a["eye"][1]))
            ya = math.atan2(a["forward"][1], a["forward"][0])
            yb = math.atan2(b["forward"][1], b["forward"][0])
            yaw.append(math.degrees((yb - ya + math.pi) % (2 * math.pi) - math.pi))
    first = [math.hypot(f[1]["eye"][0] - f[0]["eye"][0], f[1]["eye"][1] - f[0]["eye"][1]) for f in d.values() if 1 in f]
    block = [math.hypot(f[CHUNK]["eye"][0] - f[0]["eye"][0], f[CHUNK]["eye"][1] - f[0]["eye"][1]) for f in d.values() if CHUNK in f]
    moving = [m for m in move if m >= STILL_M]
    return {"episodes": len(d), "frames": len(move),
            "still_share": sum(m < STILL_M for m in move) / len(move),
            "moving_step_m_median": statistics.median(moving),
            "yaw_deg_per_frame_mean": statistics.mean(yaw),
            "left_share": sum(y > 0 for y in yaw) / len(yaw),
            "first_step_m_median": statistics.median(first),
            "first_chunk_m_median": statistics.median(block)}


def ends(path):
    return dict(Counter(json.loads(l)["stop"] for l in open(path)))


def against_release(ids, step1, cond_path):
    s1 = {json.loads(l)["id"]: json.loads(l) for l in open(step1)}
    fs = {json.loads(l)["id"]: json.loads(l) for l in open(cond_path)}
    a = [round(s1[e]["success"]) for e in ids]
    b = [round(fs[e]["success"]) for e in ids]
    rel_only = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    own_only = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    boot = ER.scene_boot([y - x for x, y in zip(a, b)], [ER.scene_of(e) for e in ids])
    return {"n": len(ids), "released": sum(a), "model": sum(b), "released_only": rel_only, "model_only": own_only,
            "mcnemar_p": ER.mcnemar_exact(rel_only, own_only), "diff": (sum(b) - sum(a)) / len(ids),
            "boot_lo": boot["lo"], "boot_hi": boot["hi"]}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    p.add_argument("--release-norm", required=True)
    p.add_argument("--step1-episodes", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    R = Path(a.results)
    trained = json.load(open(R / "train-fs1/runs/train/action_normalization.json"))
    served = json.load(open(a.release_norm))
    ids = [x.strip() for x in open(R / "eval-fs1-r2/ids.txt") if x.strip()]
    out = {"stats": {"trained": {k: trained[k] for k in ("q01", "q99")}, "release": {k: served[k] for k in ("q01", "q99")}},
           "open_loop": open_loop(R / "train-fs1/actions/actions.jsonl", trained, served),
           "closed_loop": {c: frames(R / f"eval-fs1-r2/{c}/runs/T/stope_client_frames.jsonl") for c in ("intact", "swapped", "off")},
           "released_stope": {v: frames(R / f"stope-v1/runs/{v}/stope_client_frames.jsonl") for v in ("Z0", "Z")},
           "ends": {"train_fs1_intact": ends(R / "eval-fs1-r2/intact/runs/T/rung1_episodes.jsonl"),
                    "step1": ends(a.step1_episodes)},
           "against_release_descriptive": {c: against_release(ids, a.step1_episodes, R / f"eval-fs1-r2/{c}/runs/T/rung1_episodes.jsonl")
                                           for c in ("intact", "swapped", "off")}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
