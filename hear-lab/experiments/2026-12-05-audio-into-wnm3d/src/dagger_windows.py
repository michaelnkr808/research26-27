#!/usr/bin/env python3
"""The collection's inputs and its check (PLAN amendment 2026-12-24, fix (d), items 5 and 6). Ours. Values:
config-train-dagger.yaml "windows".

  dagger_windows.py order --config C --out IDS                 the 377 training ids in the seeded order round the scenes
  dagger_windows.py longest --config C --gn-train P --n 30 --out IDS      A0's and A1's ids: the longest held-out routes
  dagger_windows.py exp-config --base YAML --out YAML          GN-Bench's test_unseen.yaml with train_seen's routes, unshuffled
  dagger_windows.py step1-config --base YAML --exp-config YAML --out YAML  Step 1's settings with that file as the client's
  dagger_windows.py check --config C --root R [--forbid IDS] [--client-exit N] --out J      the collected windows (every video opened,
        every label a number, how the pass ended); the last line printed is
        COLLECTION PASS (exit 0), COLLECTION MISS: ... (exit 5, too few) or COLLECTION BROKEN: ... (exit 6)
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import dagger_client as DC
import dagger_data as DD
import stopa_common as C
import stope_lib as L

EXIT_MISS, EXIT_BROKEN = 5, 6
TRAIN_PARQUET = "data/datasets/GN_Matrix/InteriorGS/InteriorGS_train_seen.parquet"
RECIPE = {"past_frames": 33, "future_frames": 33, "oracle": "astar_world_resampled", "stop_aware": True, "stop_radius_m": 1.5,
          "history_sampling": "uniform", "history_end": "current"}
STAND_STILL_M = 0.15


def scene_of(eid: str) -> str:
    return eid.rsplit("_", 1)[0]


def round_the_scenes(ids, seed: int) -> list:
    """Every scene's first episode, then every scene's second, and so on; the scenes' order and the order inside a scene
    are drawn once from the seed, so a collection cut short has been in as many scenes as it could."""
    rng = np.random.default_rng(int(seed))
    by = collections.defaultdict(list)
    for e in sorted(ids):
        by[scene_of(e)].append(e)
    scenes = [sorted(by)[i] for i in rng.permutation(len(by))]
    queues = [[by[s][i] for i in rng.permutation(len(by[s]))] for s in scenes]
    return [q[k] for k in range(max(map(len, queues))) for q in queues if k < len(q)]


def longest(ids, lengths: dict, n: int) -> list:
    return sorted(ids, key=lambda e: (-lengths[e], e))[:n]


def exp_config(base: dict) -> dict:
    t = base["TASK_CONFIG"]
    t["DATASET"]["DATA_PATH"] = TRAIN_PARQUET
    t["ENVIRONMENT"]["ITERATOR_OPTIONS"]["SHUFFLE"] = False
    return base


def label_actions(parquet) -> np.ndarray:
    """The 32 action labels of a window as the loader makes them, before its normalisation (metres and radians x 4)."""
    import pandas as pd
    import teacher_turns as TT
    ext = np.stack([np.asarray(np.stack(v), dtype=np.float32).reshape(4, 4)
                    for v in pd.read_parquet(parquet)["observation.camera_extrinsic"]])
    if len(ext) != DD.LENGTH:
        raise ValueError(f"{len(ext)} rows")
    return TT.nav_actions(ext, DD.START)


def video_frames(path) -> int:
    """How many frames can be read from a video, 0 if it cannot be opened (the loader would stop the training there)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.isOpened() and n <= DD.LENGTH and cap.grab():
        n += 1
    cap.release()
    return n


def ended_by(root: Path, client_exit) -> str:
    p = root / DC.END_FILE
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))["ended_by"]
    return "not said" if client_exit is None else "all routes done" if client_exit == 0 else f"neither the cap nor the last route: the pass exited {client_exit}"


def outside(actions: np.ndarray, stats: dict, scale: float) -> np.ndarray:
    a = actions * scale
    return (a < np.asarray(stats["q01"])) | (a > np.asarray(stats["q99"]))


def read_windows(root: Path, train: set, forbid: set) -> tuple:
    """(rows, problems): every window with its video, its poses, its one start and its audio, of a training episode."""
    bad = []
    rows = DD.window_rows(root)
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    differ = {k: info["conversion"].get(k) for k, v in RECIPE.items() if info["conversion"].get(k) != v}
    if differ:
        bad.append(f"collected with other settings than the recipe's: {differ}")
    audio = C.read_jsonl(root / DC.AUDIO_ROWS)
    blocked = {int(r["episode_index"]): r["step_indices"] for r in C.read_jsonl(root / "meta" / "step_filter.jsonl")}
    if [r["episode_index"] for r in audio] != list(range(len(rows))):
        return rows, bad + [f"{len(rows)} windows, {len(audio)} rows of audio, not one for one"]
    videos = []
    start_only = [i for i in range(DD.LENGTH) if i != DD.START]
    for i, (r, a) in enumerate(zip(rows, audio)):
        at = f"chunk-{i // 1000:03d}"
        if (a["episode_id"], a["query_step"]) != (r["key"], r["query_step"]) or r["length"] != DD.LENGTH or blocked.get(i) != start_only:
            bad.append(f"window {i}: its rows disagree")
        if r["key"] not in train or r["key"] in forbid:
            bad.append(f"window {i}: not of a training episode")
        for f in (root / "data" / at / f"episode_{i:06d}.parquet", root / "videos" / at / "observation.images.rgb" / f"episode_{i:06d}.mp4"):
            if not f.is_file() or not f.stat().st_size:
                bad.append(f"window {i}: no {f.suffix[1:]}")
            elif f.suffix == ".mp4":
                videos.append((i, f))
        try:
            z = DD.load_audio(root, i)
            if (L.array_sha256(z["tokens"]), L.array_sha256(z["feats"])) != (a["tokens_sha256"], a["feats_sha256"]):
                bad.append(f"window {i}: the audio is not what the model was given")
        except (OSError, RuntimeError, KeyError, ValueError) as exc:
            bad.append(f"window {i}: {exc}")
    with ThreadPoolExecutor(16) as pool:
        for (i, _), n in zip(videos, pool.map(video_frames, [f for _, f in videos])):
            if n != DD.LENGTH:
                bad.append(f"window {i}: {n} readable video frames, not {DD.LENGTH}")
    return rows, bad


def check(cfg: dict, root: Path, forbid: set, client_exit=None) -> dict:
    w = cfg["windows"]
    train, held = C.train_heldout_ids(cfg)
    try:
        rows, bad = read_windows(root, train, forbid | held)
        meta = C.exp_path(w["statistics_file"])
        if C.sha256_file(meta) != w["statistics_sha256"]:
            raise RuntimeError("statistics_file is not the metadata.json the config names")
        stats = json.loads(meta.read_text(encoding="utf-8"))["interiorgs"]["statistics"]["action"]["nav_delta"]
        acts = np.stack([label_actions(root / "data" / f"chunk-{i // 1000:03d}" / f"episode_{i:06d}.parquet")
                         for i in range(len(rows))]) if rows and not bad else None
        if acts is not None and not np.isfinite(acts).all():
            bad.append(f"{int((~np.isfinite(acts).all((1, 2))).sum())} windows with a label that is not a number")
    except (OSError, RuntimeError, KeyError, ValueError) as exc:
        rows, bad, acts = [], [f"{exc.__class__.__name__}: {exc}"], None
    scenes = {scene_of(r["key"]) for r in rows}
    rep = {"windows": len(rows), "episodes": len({r["key"] for r in rows}), "scenes": len(scenes),
           "training_scenes": len({scene_of(e) for e in train}), "bars": {k: w[k] for k in ("min_windows", "min_scenes")},
           "ended_by": ended_by(root, client_exit), "broken": bad[:20], "n_broken": len(bad)}
    if acts is not None and not bad:
        out = outside(acts, stats, float(w["nav_action_scale"]))
        still = np.hypot(acts[:, :8, 0], acts[:, :8, 1]).sum(1) < STAND_STILL_M
        rep["labels"] = {
            "outside_train_fs1_limits": {"share_by_channel": dict(zip(("forward", "left", "turn"), out.mean((0, 1)).round(4).tolist())),
                                         "share_of_labels": round(float(out.mean()), 4),
                                         "share_of_windows_first_block": round(float(out[:, :8].any((1, 2)).mean()), 4)},
            "teacher_first_block_under_0.15_m": int(still.sum())}
    miss = [f"{rep[k]} {k}, at least {w['min_' + k]} are needed" for k in ("windows", "scenes") if rep[k] < int(w["min_" + k])]
    rep["result"] = ("COLLECTION BROKEN: " + "; ".join(bad[:3]) if bad else "COLLECTION MISS: " + "; ".join(miss) if miss
                     else "COLLECTION PASS")
    return rep


def write_ids(path: Path, ids) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(e + "\n" for e in ids), encoding="utf-8")
    print(f"{len(ids)} ids, {len({scene_of(e) for e in ids})} scenes, sha256 {C.sha256_file(path)}")


def main(argv=None) -> int:
    import yaml
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, args in (("order", ("config",)), ("longest", ("config", "gn-train", "n")), ("exp-config", ("base",)),
                       ("step1-config", ("base", "exp-config")), ("check", ("config", "root", "forbid", "client-exit"))):
        p = sub.add_parser(name)
        for a in args + ("out",):
            p.add_argument("--" + a, type=int if a in ("n", "client-exit") else Path, required=a not in ("forbid", "client-exit"))
    a = ap.parse_args(argv)
    if a.cmd in ("exp-config", "step1-config"):
        base = yaml.safe_load(a.base.read_text(encoding="utf-8"))
        if a.cmd == "exp-config":
            exp_config(base)
        else:
            base["client"]["exp_config"] = str(a.exp_config)
        a.out.write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")
        return 0
    cfg = C.load_config(a.config, allow_pending=a.cmd != "check")
    train, held = C.train_heldout_ids(cfg)
    if a.cmd == "order":
        write_ids(a.out, round_the_scenes(train, cfg["windows"]["order_seed"]))
    elif a.cmd == "longest":
        import teacher_turns as TT
        gn = TT.gn_matrix_rows(a.gn_train)
        write_ids(a.out, longest(held, {e: TT.raster_length(gn[e]) for e in held}, a.n))
    else:
        rep = check(cfg, a.root, set(a.forbid.read_text(encoding="utf-8").split()) if a.forbid else set(), a.client_exit)
        a.out.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
        print(json.dumps({k: rep[k] for k in ("windows", "episodes", "scenes", "ended_by", "labels") if k in rep}))
        print(rep["result"])
        return EXIT_BROKEN if rep["n_broken"] else 0 if rep["result"] == "COLLECTION PASS" else EXIT_MISS
    return 0


if __name__ == "__main__":
    sys.exit(main())
