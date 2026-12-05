#!/usr/bin/env python3
"""Stop A's audio: the telephone along route A check 2's 46 converted reference paths, a 10.08 s two-ear window per
frame the converter kept, and T1 tokens of each window (PLAN.md S3-4 to S3-8, stop A).

Three commands, three environments on the rented machine (RUN-stopa.md):

  python stopa_audio.py order --meta <converted dataset>/meta --out ../stopa_episode_order.txt   (any Python)
  python stopa_audio.py render --order ... --poses-dir ... --scenes-root ... --rlr-root ... --hrtf ... --sound ... --out ...
        (Step 2's audio environment; Step 2's render_episode, unchanged, imported)
  python stopa_audio.py features --render-dir ... --sound ... --meta ... --e1-model-dir ... --out ...
        (the encoder check's midasheng environment; the encoder check's E1Runner, unchanged, imported)

Released / reused (imported, not copied): Step 2's render_audio.render_episode, load_source, preflight and
step2lib.synthesize (one step per 10 fps video frame, SoundSpaces 2.0's crossfade, the seeded start offset);
the encoder check's run_features.E1Runner and features.make_input (E1 at the pinned revision, T1 hook, ears exchanged).
Ours: the pre-roll at the start pose (S3-4), the window per kept frame and its end rule, the provisional fixed gain
(S3-6 applied to stop A's own windows, because stop D comes later), the 10 one-second bins (S3-5), the file layout.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

import stopa_common as C


# ============================================================================================ pure helpers (tested)
def order_ids(meta_dir) -> list:
    """Step 2 episode ids (<scene>_<trajectory>) of a converted dataset, in its episode_index order."""
    return [r["key"] for r in C.converted_episodes(meta_dir)]


def kept_frames(n_poses: int, stride: int) -> list:
    """Source (10 fps) frame index of each frame the converter keeps: range(0, n, stride) (convert script)."""
    return list(range(0, int(n_poses), int(stride)))


def preroll_steps(window_s: float, fps: float) -> int:
    """Steps of the start pose before step 0, so the window of frame 0 is all audio (S3-4: the 10.08 s before step 0
    rendered at the start pose). With the end rule frame_step_end the window of frame 0 ends one step after 0, so
    ceil(window * fps) steps are always enough."""
    return int(math.ceil(float(window_s) * float(fps) - 1e-9))


def window_end_sample(frame: int, preroll: int, step_samples: int, rule: str) -> int:
    """End (exclusive) of the window of source frame 'frame' in the pre-rolled clip.
    frame_step_end: after the frame's own 0.1 s step (the audio heard at the pose the frame shows);
    frame_start: at the frame's start (only audio heard at earlier poses)."""
    if rule == "frame_step_end":
        return (int(preroll) + int(frame) + 1) * int(step_samples)
    if rule == "frame_start":
        return (int(preroll) + int(frame)) * int(step_samples)
    raise ValueError(f"unknown window end rule {rule!r}")


def window_samples(window_s: float, sr: int) -> int:
    n = float(window_s) * int(sr)
    if abs(n - round(n)) > 1e-6:
        raise ValueError(f"window {window_s} s is not a whole number of samples at {sr} Hz")
    return int(round(n))


def cut_window(clip: np.ndarray, end: int, n: int) -> np.ndarray:
    if end - n < 0 or end > clip.shape[1]:
        raise ValueError(f"window [{end - n}, {end}) outside the clip of {clip.shape[1]} samples")
    return clip[:, end - n: end]


def preroll_clip(source, irs, step_samples: int, start_offset: int, crossfade: int, preroll: int):
    """Step 2's synthesize with 'preroll' copies of the start pose's response before step 0. The source keeps
    playing from the same sample as Step 2's clip: sample preroll * N + j of this clip is sample j of Step 2's."""
    import step2lib as s2
    irs = list(irs)
    return s2.synthesize(source, [irs[0]] * int(preroll) + irs, int(step_samples),
                         int(start_offset) - int(preroll) * int(step_samples), int(crossfade))


def rms_both_dbfs(x: np.ndarray) -> float:
    """RMS over both channels and the whole window, in dB re full scale 1.0 (the encoder check's rms_both)."""
    x = np.asarray(x, dtype=np.float64)
    r = float(np.sqrt(np.mean(x * x)))
    return 20.0 * math.log10(r) if r > 0 else float("-inf")


def fixed_gain_db(window_dbfs, target_dbfs: float, percentile: float) -> dict:
    """S3-6's rule: one gain for every window, putting the given percentile of the windows' two-ear RMS at target."""
    v = np.asarray([w for w in window_dbfs if np.isfinite(w)], dtype=np.float64)
    if len(v) == 0:
        raise ValueError("no finite window level")
    p = float(np.percentile(v, float(percentile)))
    return {"gain_db": float(target_dbfs) - p, "percentile": float(percentile), "level_at_percentile_dbfs": p,
            "target_dbfs": float(target_dbfs), "n_windows": int(len(v)), "n_silent": int(len(window_dbfs) - len(v)),
            "min_dbfs": float(v.min()), "median_dbfs": float(np.median(v)), "max_dbfs": float(v.max())}


def bin_frames(t1: np.ndarray, n_bins: int, frames_per_bin: int) -> np.ndarray:
    """S3-5: (T, D) per-frame T1 -> (n_bins, D): the oldest T - n_bins * frames_per_bin frames dropped, then the mean
    of each run of frames_per_bin frames, oldest bin first (newest last)."""
    t1 = np.asarray(t1)
    need = int(n_bins) * int(frames_per_bin)
    if t1.ndim != 2 or t1.shape[0] < need:
        raise ValueError(f"T1 of shape {t1.shape} has fewer than {need} frames")
    kept = t1[t1.shape[0] - need:]
    return kept.reshape(int(n_bins), int(frames_per_bin), t1.shape[1]).mean(axis=1)


def swap_ears(x: np.ndarray) -> np.ndarray:
    """Ears exchanged before the encoder (the encoder check's make_input 'swapped': channel 0 <-> 1)."""
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[0] != 2:
        raise ValueError(f"two-ear audio must be (2, T), got {x.shape}")
    return x[::-1].copy()


# ============================================================================================ order
def cmd_order(a) -> int:
    ids = order_ids(a.meta)
    if len(set(ids)) != len(ids):
        raise SystemExit("an episode id appears twice")
    text = "\n".join(ids) + "\n"
    Path(a.out).write_text(text, encoding="utf-8")
    import hashlib
    print(f"{len(ids)} ids, sha256 {hashlib.sha256(text.encode()).hexdigest()}")
    return 0


# ============================================================================================ render
def cmd_render(a) -> int:
    """Step 2's render, on stop A's order. Same refusals as Step 2's main() (pending values, library, HRTF and sound
    hashes, struct sizes, free-field preflight), the order checked against config-stopa.yaml instead of Step 2's."""
    import yaml
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    cfg = C.load_config(a.config)
    C.add_path(C.STEP2_SRC)
    import render_audio as ra   # Step 2's (also puts hear-lab/src on sys.path)
    import step2lib as s2

    s2cfg = yaml.safe_load(C.STEP2_CONFIG.read_text(encoding="utf-8"))
    if ra.pending_values(s2cfg):
        raise SystemExit(f"Step 2 config has pending values {ra.pending_values(s2cfg)}")
    order_txt = Path(a.order).read_text(encoding="utf-8")
    if s2.sha256_text(order_txt) != cfg["audio"]["order_sha256"]:
        raise SystemExit("REFUSED: the order file's sha256 differs from config-stopa.yaml audio.order_sha256")
    ids = [x for x in order_txt.split() if x]
    if a.out.exists():
        raise SystemExit(f"--out {a.out} exists; results are never overwritten")
    lib_path = a.rlr_root / "RLRAudioPropagationPkg/libs/linux/x64/libRLRAudioPropagation.so"
    hashes = {"library": s2.sha256_file(lib_path), "hrtf": s2.sha256_file(a.hrtf), "sound_wav": s2.sha256_file(a.sound)}
    want = {"library": s2cfg["pins"]["rlr_library_sha256"], "hrtf": s2cfg["rlr"]["hrtf"]["sha256"],
            "sound_wav": s2cfg["sound"]["wav_sha256"]}
    bad = {k: (hashes[k], want[k]) for k in hashes if hashes[k] != want[k]}
    if bad:
        raise SystemExit(f"REFUSED: sha256 mismatch {bad}")
    import rlr_binding as rlr
    if rlr.struct_sizes() != rlr.EXPECTED_SIZES:
        raise SystemExit(f"REFUSED: ctypes struct sizes {rlr.struct_sizes()}")
    a.out.mkdir(parents=True)
    sr = int(s2cfg["rlr"]["sample_rate_hz"])
    source, src_info = ra.load_source(a.sound, sr, float(s2cfg["sound"]["loudness"]["target_dbfs"]))
    pf = ra.preflight(s2cfg, a.rlr_root, a.hrtf)
    C.write_json(a.out / "preflight.json", pf)
    if not pf["pass"]:
        print("[preflight] FAIL: side sign wrong in free field; nothing rendered. Stop and tell the lead.")
        return 3
    jobs = [{"cfg": s2cfg, "episode_id": eid, "order_position": i, "out": str(a.out),
             "poses_file": str(a.poses_dir / "poses" / f"{eid}.json"), "scenes_root": str(a.scenes_root),
             "rlr_root": str(a.rlr_root), "hrtf": str(a.hrtf), "source": source} for i, eid in enumerate(ids)]
    workers = int(a.workers or cfg["audio"]["render_workers"])
    C.write_json(a.out / "run_config.json", {
        "argv": sys.argv, "n": len(ids), "episode_ids": ids, "hashes": hashes, "source": src_info,
        "step2_config_sha256": s2.sha256_file(C.STEP2_CONFIG), "order_sha256": s2.sha256_text(order_txt),
        "workers": workers, "repo_commit": os.environ.get("REPO_COMMIT", "not set"),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    t0 = time.perf_counter()
    records, failed = [], {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as ex:
        futs = {ex.submit(ra.render_episode, j): j["episode_id"] for j in jobs}
        for f in as_completed(futs):
            eid = futs[f]
            try:
                records.append(f.result())
                print(f"[render] {eid}: {records[-1]['n_steps']} steps", flush=True)
            except Exception as exc:  # noqa: BLE001 - recorded; any failure fails the command
                failed[eid] = repr(exc)
                print(f"[render] {eid}: FAILED {exc!r}", flush=True)
    records.sort(key=lambda r: r["order_position"])
    with open(a.out / "episode_records.jsonl", "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, default=float) + "\n")
    C.write_json(a.out / "timing.json", {"wall_s": time.perf_counter() - t0, "workers": workers,
                                          "n_done": len(records), "failed": failed})
    print(f"[done] {len(records)} rendered, {len(failed)} failed")
    return 0 if not failed else 1


# ============================================================================================ features
def episode_windows(render_dir: Path, eid: str, source, s2cfg: dict, acfg: dict, length: int):
    """Two-ear windows (44.1 kHz) of every frame the converter kept for one episode, before the gain."""
    edir = render_dir / "episodes" / eid
    ep = json.loads((edir / "episode.json").read_text(encoding="utf-8"))
    padded = np.load(edir / "brirs.npy")
    lens = np.load(edir / "brir_lengths.npy")
    irs = [padded[i, :, : int(lens[i])].astype(np.float64) for i in range(len(lens))]
    sr = int(s2cfg["rlr"]["sample_rate_hz"])
    fps = float(acfg["video_fps"])
    N = int(ep["step_samples"])
    if N != int(round(sr / fps)):
        raise RuntimeError(f"{eid}: step of {N} samples, expected {sr / fps}")
    n_poses = len(irs)
    kept = kept_frames(n_poses, int(acfg["source_frame_stride"]))
    if len(kept) != int(length):
        raise RuntimeError(f"{eid}: {n_poses} poses keep {len(kept)} frames, the converted episode has {length}")
    P = preroll_steps(float(acfg["window_s"]), fps)
    clip = preroll_clip(source, irs, N, int(ep["start_offset_samples"]),
                        int(round(float(s2cfg["clips"]["crossfade_s"]) * sr)), P)
    n = window_samples(float(acfg["window_s"]), sr)
    wins = [cut_window(clip, window_end_sample(k, P, N, acfg["window_end"]), n).astype(np.float32) for k in kept]
    return wins, {"episode_id": eid, "n_poses": n_poses, "n_kept": len(kept), "preroll_steps": P,
                  "step_samples": N, "start_offset_samples": int(ep["start_offset_samples"]),
                  "clip_samples": int(clip.shape[1])}


def cmd_features(a) -> int:
    import yaml

    cfg = C.load_config(a.config)
    acfg = cfg["audio"]
    C.add_path(C.STEP2_SRC)
    C.add_path(C.ENCODER_CHECK_SRC)
    import render_audio as ra
    s2cfg = yaml.safe_load(C.STEP2_CONFIG.read_text(encoding="utf-8"))
    import step2lib as s2
    if s2.sha256_file(a.sound) != s2cfg["sound"]["wav_sha256"]:
        raise SystemExit("REFUSED: the sound's sha256 differs from Step 2's config")
    sr = int(s2cfg["rlr"]["sample_rate_hz"])
    source, _ = ra.load_source(a.sound, sr, float(s2cfg["sound"]["loudness"]["target_dbfs"]))
    eps = C.converted_episodes(a.meta)
    if a.out.exists():
        raise SystemExit(f"--out {a.out} exists")
    a.out.mkdir(parents=True)
    t0 = time.perf_counter()
    all_w, info, levels = {}, [], []
    for r in eps:
        wins, inf = episode_windows(a.render_dir, r["key"], source, s2cfg, acfg, int(r["length"]))
        all_w[r["key"]] = wins
        inf["window_dbfs"] = [rms_both_dbfs(w) for w in wins]
        levels += inf["window_dbfs"]
        info.append(inf)
    gain = fixed_gain_db(levels, float(acfg["gain"]["target_dbfs"]), float(acfg["gain"]["percentile"]))
    t_windows = time.perf_counter() - t0
    print(f"[features] {len(levels)} windows; gain {gain['gain_db']:+.2f} dB", flush=True)

    import common as ec_common      # the encoder check's
    import run_features as rf
    ec_cfg = ec_common.load_config()
    import torch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    runner = rf.E1Runner(ec_cfg, a.e1_model_dir, device)
    g = 10.0 ** (gain["gain_db"] / 20.0)
    nb, fpb, bs = int(acfg["n_tokens"]), int(acfg["frames_per_token"]), int(a.batch_size)
    t1_frames = int(acfg["t1_frames"])
    t0 = time.perf_counter()
    with torch.inference_mode():
        for r in eps:
            wins = [w * g for w in all_w[r["key"]]]
            out = {"intact": [], "swapped": []}
            for cond in ("intact", "swapped"):
                xs = wins if cond == "intact" else [swap_ears(w) for w in wins]
                for i in range(0, len(xs), bs):
                    for o in runner.run(xs[i: i + bs], sr):
                        t1 = o["t1"]
                        if t1.shape[0] != t1_frames:
                            raise RuntimeError(f"{r['key']}: T1 has {t1.shape[0]} frames, config says {t1_frames}")
                        out[cond].append(bin_frames(t1, nb, fpb))
            np.savez(a.out / f"{r['key']}.npz", tokens=np.stack(out["intact"]).astype(np.float32),
                     tokens_swapped=np.stack(out["swapped"]).astype(np.float32))
            print(f"[features] {r['key']}: {len(wins)} windows", flush=True)
    t_enc = time.perf_counter() - t0
    C.write_json(a.out / "features_meta.json", {
        "argv": sys.argv, "config": cfg["_path"], "gain": gain, "episodes": info, "e1": runner.meta(),
        "device": str(device), "gpu": torch.cuda.get_device_name(0) if str(device).startswith("cuda") else None,
        "timing_s": {"windows_and_levels": t_windows, "encode": t_enc,
                     "encode_per_window": t_enc / max(1, 2 * len(levels))},
        "repo_commit": os.environ.get("REPO_COMMIT", "not set")})
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("order")
    o.add_argument("--meta", type=Path, required=True)
    o.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("render")
    r.add_argument("--config", type=Path, default=None)
    r.add_argument("--order", type=Path, required=True)
    r.add_argument("--poses-dir", type=Path, required=True)
    r.add_argument("--scenes-root", type=Path, required=True)
    r.add_argument("--rlr-root", type=Path, required=True)
    r.add_argument("--hrtf", type=Path, required=True)
    r.add_argument("--sound", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--workers", type=int, default=None)
    f = sub.add_parser("features")
    f.add_argument("--config", type=Path, default=None)
    f.add_argument("--render-dir", type=Path, required=True)
    f.add_argument("--sound", type=Path, required=True)
    f.add_argument("--meta", type=Path, required=True, help="converted dataset meta/ (episodes.jsonl)")
    f.add_argument("--e1-model-dir", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--device", default=None)
    f.add_argument("--batch-size", type=int, default=16)
    a = ap.parse_args(argv)
    return {"order": cmd_order, "render": cmd_render, "features": cmd_features}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
