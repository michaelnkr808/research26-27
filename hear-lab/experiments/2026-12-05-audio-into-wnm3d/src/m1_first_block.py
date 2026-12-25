#!/usr/bin/env python3
"""PLAN amendment 2026-12-25: M1 of train-fs1 recovered from eval-fs1-r2's first blocks. Ours. Checks items 2 and 3 of the
amendment first and reads nothing if one fails. Writes counts, shares and intervals, no ids.

  python m1_first_block.py --results RESULTS --out OUT.json [--checks-only]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import closedloop_decode_check as DC  # noqa: E402
import evalfs1_read as ER  # noqa: E402

IDS_SHA256 = "96d18eec956a514db4337590a9145433a59df5f968c10062d0945f8ba2cdc3c1"
WEIGHTS_SHA256 = "61378d677b2721abe67b9141a31cad33e9f43169f8776882cf2006d7405119da"
PRESENT = {"intact": 1.0, "swapped": 1.0, "off": 0.0}
KNOWN = ("eval-fs1-r3/plumbing", "sampler-diag-v1/B1")
GAP_DEG = 0.1
AT_EDGE, AT_EDGE_SHARE = 1e-4, 0.01
TEACHER = {"toward": 149, "of": 208, "from": "results/teacher-turns-v1, the teacher's first turn on the same ids"}
AUDIO = "rendered in the acoustic mesh found faulty on 2026-12-25: door leaves in open doorways, boxes closed around the source"
STOP_COMMANDED_M, STILL_RAD, STILL_M = 0.73, 0.001, 0.055
BLOCK = ER.BLOCK
LOGGED = re.compile(r"Reset Complete for Episode: (\S+)|\[RemoteNav\] step=0 .*?chunk_translation=([\d.]+)m")


def sha256(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def stats_of(p) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))["interiorgs"]["statistics"]["action"]["nav_delta"]


def one(rows, key, name) -> dict:
    out = {}
    for r in rows:
        if r[key] in out:
            raise SystemExit(f"REFUSED: {name}: an id occurs twice")
        out[r[key]] = r
    return out


def load_run(T: Path) -> dict:
    fr = {}
    for r in ER.jsonl(T / "stope_client_frames.jsonl"):
        fr.setdefault(r["episode_id"], {})[int(r["frame"])] = r
    q = ER.jsonl(T / "stope_client_queries.jsonl")
    launch = sorted(T.glob("launch*"))
    commanded, e = {}, None
    for d in launch:
        for m in LOGGED.finditer((d / "client.log").read_text(encoding="utf-8", errors="replace")):
            if m[1]:
                e = m[1]
            else:
                commanded[e] = float(m[2])
    return {"frames": fr, "q0": one([r for r in q if r["query_index"] == 0], "episode_id", "first queries"),
            "q1": one([r for r in q if r["query_index"] == 1], "episode_id", "second queries"),
            "s0": one([r for r in ER.jsonl(T / "stope_server_queries.jsonl") if r["query_index"] == 0], "session_id", "server queries"),
            "render0": one([r for r in ER.jsonl(T / "stope_render_frames.jsonl") if r["frame"] == 0], "episode_id", "render frames"),
            "outcomes": [r["id"] for r in ER.jsonl(T / "rung1_episodes.jsonl")], "commanded": commanded,
            "weights": json.loads((T / "stope_server_install.json").read_text(encoding="utf-8"))["install"]["trained_weights"]["sha256"],
            "served": sorted({((d / "server_argv.txt").read_text(encoding="utf-8"), (d / "src.sha256").read_text(encoding="utf-8"),
                               "\n".join(x for x in (d / "configs.sha256").read_text(encoding="utf-8").splitlines() if not x.endswith("ids.txt")))
                              for d in launch})}


def yaw_steps(frames: dict) -> np.ndarray:
    y = [math.atan2(frames[k]["forward"][1], frames[k]["forward"][0]) for k in range(BLOCK + 1)]
    return np.array([math.remainder(y[k + 1] - y[k], 2 * math.pi) for k in range(BLOCK)])


def moves(frames: dict) -> np.ndarray:
    return np.array([math.dist(frames[k]["eye"], frames[k + 1]["eye"]) for k in range(BLOCK)])


def recover(steps_rad: np.ndarray, release: dict, trained: dict) -> np.ndarray:
    d = np.zeros((len(steps_rad), 3))
    d[:, 2] = steps_rad
    return DC.redecode(d, release, trained)[:, 2]


def normalised(steps_rad: np.ndarray, release: dict) -> np.ndarray:
    d = np.zeros((len(steps_rad), 3))
    d[:, 2] = steps_rad
    return DC.encode(d, release)[:, 2]


def assumptions(ids: list, D: dict, release: dict) -> tuple:
    bad, seen = [], {}
    need = lambda ok, text: None if ok else bad.append(text)
    for c, d in D.items():
        need(sorted(d["outcomes"]) == sorted(ids), f"{c}: not one outcome for each id")
        need(set(d["q0"]) == set(d["q1"]) == set(d["s0"]) == set(d["render0"]) == set(d["frames"]) == set(ids), f"{c}: not every id has its rows")
        need(d["weights"] == WEIGHTS_SHA256, f"{c}: other weights")
        need(all(set(range(BLOCK + 1)) <= set(f) for f in d["frames"].values()), f"{c}: a frame of the first block is missing")
    need(len({json.dumps(d["served"]) for d in D.values()}) == 1 and len(D["intact"]["served"]) == 1, "the server's arguments or code differ")
    if bad:
        return bad, seen
    A = D["intact"]
    for c, d in D.items():
        q = [d["q0"][e] for e in ids]
        need(all(r["frame_index"] == 0 and r["step_idx"] == 0 and r["condition"] == c for r in q), f"{c}: a first query is not at the start")
        need(all(r["present"] == PRESENT[c] == d["s0"][r["episode_id"]]["present"] for r in q), f"{c}: present mark")
        need(all(r["tokens_sha256"] == d["s0"][r["episode_id"]]["sha_received"] and r["feats_sha256"] == d["s0"][r["episode_id"]]["feats_sha_received"]
                 for r in q), f"{c}: tokens or features not received as sent")
        need(all(d["q1"][e]["frame_index"] == BLOCK for e in ids), f"{c}: a second query is not at frame {BLOCK}")
        need(all(d["frames"][e][0]["eye"] == A["frames"][e][0]["eye"] and d["frames"][e][0]["forward"] == A["frames"][e][0]["forward"] for e in ids),
             f"{c}: a start pose differs")
        need(all(abs(d["render0"][e]["lateral_deg"] - A["render0"][e]["lateral_deg"]) <= 1e-6 and d["render0"][e]["los"] == A["render0"][e]["los"]
                 for e in ids), f"{c}: a source angle or line of sight differs")
        need(all(d["q0"][e]["window_sha256"] == A["q0"][e]["window_sha256"] for e in ids), f"{c}: an audio window differs")
        need(set(d["commanded"]) == set(ids), f"{c}: not every first block's length is logged")
    need(all(D["swapped"]["q0"][e]["feats_sha256"] != A["q0"][e]["feats_sha256"] for e in ids), "exchanging the ears did not change the features")
    if bad:
        return bad, seen
    for c, d in D.items():
        still = sum(d["frames"][e][k]["forward"] == d["frames"][e][k + 1]["forward"] for e in ids for k in range(BLOCK))
        a = np.concatenate([normalised(yaw_steps(d["frames"][e]), release) for e in ids])
        edge = float((np.abs(np.abs(a) - 1) <= AT_EDGE).mean())
        seen[c] = {"frames": len(a), "not_moved": int(sum((moves(d["frames"][e]) == 0).sum() for e in ids)), "not_turned": int(still),
                   "beyond_1": int((np.abs(a) > 1).sum()), "furthest": float(a[np.argmax(np.abs(a))]), "at_the_edge_share": edge}
        need(still == 0, f"{c}: {still} frames without a turn")
        need(edge <= AT_EDGE_SHARE, f"{c}: {edge:.3f} of the values lie at the edge")
    return bad, seen


def known_answer(intact: dict, driven: dict, release: dict, trained: dict) -> dict:
    gaps, signs = [], []
    for e, fr in driven.items():
        a, b = recover(yaw_steps(intact[e]), release, trained), yaw_steps(fr)
        gaps += np.degrees(np.abs(a - b)).tolist()
        signs.append(np.sign(a.sum()) == np.sign(b.sum()))
    return {"ids": len(driven), "frames": len(gaps), "largest_gap_deg": max(gaps), "same_net_sign": int(sum(signs)),
            "passes": bool(len(driven) == 10 and max(gaps) <= GAP_DEG and all(signs))}


def m1_block(sub: list, toward: dict) -> dict:
    r = {"n": len(sub), "n_scenes": len({ER.scene_of(e) for e in sub})}
    if not sub:
        return r
    for c in ER.CONDS:
        k = sum(toward[c][e] for e in sub)
        r[c] = {"toward": int(k), "fraction": k / len(sub)}
    for o in ("swapped", "off"):
        r[f"intact_minus_{o}"] = ER.scene_boot([toward["intact"][e] - toward[o][e] for e in sub], [ER.scene_of(e) for e in sub])
    return r


def shown(block: dict) -> str:
    d = block["intact_minus_swapped"]
    return f"{d['mean']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}] of {block['n']}"


def sentence(all_: dict, live: dict, constant: dict) -> str:
    d, v = all_["intact_minus_swapped"], live["intact_minus_swapped"]
    not_live = "" if v["lo"] > 0 else ", and this is not shown where the sound is loud enough for the encoder"
    wide = "; an effect of the bar's size is not excluded" if d["hi"] >= ER.M1_BAR else ""
    if d["mean"] >= ER.M1_BAR and d["lo"] > 0:
        return ("passes: at the first turn, in rooms it never saw, train-fs1 turns toward the source's side more often with the ears "
                f"as they are than exchanged (encoder live: {shown(live)}; encoder constant: {shown(constant)})" + not_live)
    if d["hi"] < 0:
        return ("does not pass: at the first turn the model turns away from the source's side more often with the ears as they are; "
                "not a use of the sound as meant")
    if d["lo"] > 0:
        return "does not pass: a small difference, below the bar" + not_live + wide
    return "does not pass: no sign at the first turn that the model uses the sound's direction" + wide


def read(ids: list, D: dict, release: dict, trained: dict) -> dict:
    A = D["intact"]
    lat = {e: float(A["render0"][e]["lateral_deg"]) for e in ids}
    elig = [e for e in ids if abs(lat[e]) >= ER.MIN_LAT]
    constant = Counter(A["q0"][e]["tokens_sha256"] for e in ids).most_common(1)[0][0]
    dead = {e: A["q0"][e]["tokens_sha256"] == constant for e in ids}
    net, stop = {}, {}
    for c, d in D.items():
        net[c], stop[c] = {}, {}
        for e in ids:
            s = recover(yaw_steps(d["frames"][e]), release, trained)
            net[c][e] = float(s.sum())
            stop[c][e] = bool(d["commanded"][e] <= STOP_COMMANDED_M or np.any((np.abs(s) <= STILL_RAD) & (moves(d["frames"][e]) <= STILL_M)))
    toward = {c: {e: int(net[c][e] != 0 and (net[c][e] > 0) == (lat[e] > 0)) for e in ids} for c in D}
    kept = {c: {e: 0 if stop[c][e] else toward[c][e] for e in ids} for c in D}
    all_, live, still = (m1_block(x, toward) for x in (elig, [e for e in elig if not dead[e]], [e for e in elig if dead[e]]))
    return {"m1": all_, "sentence": sentence(all_, live, still), "audio": AUDIO, "teacher_toward": TEACHER, "live": live, "constant": still,
            "line_of_sight": m1_block([e for e in elig if A["render0"][e]["los"]], toward),
            "no_line_of_sight": m1_block([e for e in elig if not A["render0"][e]["los"]], toward),
            "possible_stops": {c: {"all": sum(stop[c].values()), "eligible": sum(stop[c][e] for e in elig)} for c in D},
            "m1_possible_stops_not_toward": m1_block(elig, kept),
            "left_share": {c: {"all": float(np.mean([net[c][e] > 0 for e in ids])), "eligible": float(np.mean([net[c][e] > 0 for e in elig]))} for c in D}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="M1 of train-fs1 from eval-fs1-r2's first blocks")
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--checks-only", action="store_true")
    a = ap.parse_args(argv)
    res = Path(a.results)
    run = res / "eval-fs1-r2"
    if sha256(run / "ids.txt") != IDS_SHA256:
        raise SystemExit("REFUSED: ids.txt is not the frozen list of 279")
    ids = (run / "ids.txt").read_text(encoding="utf-8").split()
    release = stats_of(res / "wnm3d-release-5b8c08dd" / "experiment_cfg" / "metadata.json")
    trained = stats_of(res / "train-fs1" / "runs" / "train" / "experiment_cfg" / "metadata.json")
    D = {c: load_run(run / c / "runs" / "T") for c in ER.CONDS}
    bad, seen = assumptions(ids, D, release)
    out = {"what": "PLAN amendment 2026-12-25: M1 of train-fs1 recovered from eval-fs1-r2's first blocks", "assumptions_failed": bad, "seen": seen}
    if not bad:
        out["known_answer"] = {}
        for k in KNOWN:
            fr = {}
            for r in ER.jsonl(res / k / "runs" / "T" / "stope_client_frames.jsonl"):
                fr.setdefault(r["episode_id"], {})[int(r["frame"])] = r
            out["known_answer"][k] = known_answer(D["intact"]["frames"], fr, release, trained)
        if not all(v["passes"] for v in out["known_answer"].values()):
            bad.append("the known answer is missed")
    if bad:
        out["reading"] = "nothing is read, M1 stays void: " + "; ".join(bad)
    elif not a.checks_only:
        out["reading"] = read(ids, D, release, trained)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
