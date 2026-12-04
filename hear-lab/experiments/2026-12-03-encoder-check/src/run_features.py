#!/usr/bin/env python3
"""Extract the encoder check's features for one encoder (e1, e2 or ref) from a list of two-ear files.

Design: ../PLAN.md sections 2 to 4 and section 7 item 5 (timing batch); values: ../config.yaml; file formats: ../CODE.md;
the steps themselves: features.py. Runs on the GPU machine (e1, e2) or anywhere (ref). Refuses unless config.yaml holds
the date the PROPOSED choices were confirmed (common.load_config).

  python run_features.py --run <run dir> --file-list list.jsonl --encoder e1 --e1-model-dir <snapshot> --device cuda
  ... --timing-batch            first config features.timing_batch files only, timing.json "timing_batch"
  ... --offsets=-10,10 --inputs two_ear --readout-subset    level readout (config level_rule.readout_n)
  ... --frames                  also write per-frame features of two_ear at offset 0

Each file list line is {"uid": ..., "wav": ...} (wav relative to the list's folder or absolute). Finished
(uid, input, offset) are skipped (features/<encoder>/progress.jsonl), so a stopped run is resumed by running it again.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import _paths  # noqa: F401  (sys.path)
import common
import features as F


def read_list(path: Path) -> list:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            w = Path(r["wav"])
            out.append({"uid": r["uid"], "wav": w if w.is_absolute() else (path.parent / w)})
    uids = [r["uid"] for r in out]
    if len(set(uids)) != len(uids):
        raise SystemExit("file list: a uid appears twice")
    return out


def parse_offsets(s: str, cfg: dict) -> list:
    allowed = {0.0} | {float(v) for v in cfg["level_rule"]["readout_offsets_db"]}
    offs = [float(v) for v in s.split(",") if v.strip()]
    bad = [v for v in offs if v not in allowed]
    if bad:
        raise SystemExit(f"offsets {bad} dB are not 0 or config level_rule.readout_offsets_db")
    return offs


class Sync:
    def __init__(self, device):
        self.device = str(device)

    def __call__(self):
        if self.device.startswith("cuda"):
            import torch
            torch.cuda.synchronize()


# ----------------------------------------------------------------------------- encoders
class E1Runner:
    def __init__(self, cfg, model_dir: Path, device):
        import torch
        e1 = cfg["encoders"]["e1"]
        self.cfg, self.device = cfg, device
        self.rel = F.import_e1_release(model_dir, e1["code_sha256"])        # refuses on a code or config hash mismatch
        self.config = F.e1_config(self.rel, model_dir / "config.json")
        bring = (_paths.EXP / e1["shard_sha256"]).resolve()
        import yaml
        pins = yaml.safe_load(bring.read_text(encoding="utf-8"))["pins"]
        if pins["model"]["revision"] != e1["revision"]:
            raise SystemExit("the bring-up config pins another revision than encoders.e1.revision")
        self.enc = F.build_e1_encoder(self.rel, self.config)
        self.load_info = F.load_e1_weights(self.enc, model_dir, pins["model"]["safetensors_sha256"])
        self.index_sha256 = F.sha256_file(model_dir / "model.safetensors.index.json")    # not pinned in config; recorded
        dtype = getattr(torch, e1["dtype"])
        self.enc = self.enc.to(device=device, dtype=dtype).eval()
        self.sr = int(e1["sample_rate_hz"])

    def meta(self):
        return {"load": self.load_info, "index_sha256": self.index_sha256}

    def run(self, xs, sr):
        arr = [F.e1_resample_16k(x, sr, self.sr) for x in xs]
        iv, al = F.e1_batch(self.rel, arr, self.config.audio_channels, self.config.min_audio_duration, self.sr)
        iv = iv.to(self.device, dtype=next(self.enc.parameters()).dtype)
        al = al.to(self.device)
        taps = F.e1_forward_taps(self.enc, iv, al)
        out = []
        for b in range(len(xs)):
            out.append({t: taps[t][b].float().cpu().numpy() for t in ("t1", "t2", "t3")})
        return out


class E2Runner:
    def __init__(self, cfg, repo_dir: Path, ckpt: Path, device):
        import torch
        e2 = cfg["encoders"]["e2"]
        self.cfg, self.device = cfg, device
        try:
            head = subprocess.run(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], capture_output=True, text=True,
                                  check=True).stdout.strip()
        except Exception as e:                                   # noqa: BLE001
            raise SystemExit(f"cannot read the Spatial-AST clone's commit ({e}); it must be a git clone at {e2['commit']}")
        if head != e2["commit"]:
            raise SystemExit(f"Spatial-AST clone is at {head}, config pins {e2['commit']}")
        self.ckpt_sha256 = F.sha256_file(ckpt)
        sast = F.import_spatial_ast(repo_dir)
        self.model = F.build_e2(sast)
        self.load_info = F.load_e2_checkpoint(self.model, ckpt)
        self.model = self.model.to(device).eval()
        self.window_s = float(e2["chunk_s"])
        self.impulse_check = None

    def meta(self):
        return {"load": self.load_info, "checkpoint_sha256": self.ckpt_sha256, "unit_impulse_check": self.impulse_check}

    def run(self, xs, sr):
        import torch
        x32 = [F.e2_resample(x, sr) for x in xs]
        if self.impulse_check is None:                           # once per run: post-RIR path == release forward with a unit impulse
            n_time, _ = F.e2_check_layout(self.model)
            w, _ = F.e2_windows(x32[0], self.window_s, n_time)
            W = torch.from_numpy(w[:1]).to(self.device)
            a_tok, a_dir = F.e2_forward_post_rir(self.model, W)
            b_tok, b_dir = F.e2_forward_unit_impulse(self.model, W)
            self.impulse_check = {"max_abs_diff_patches": float((a_tok - b_tok).abs().max()),
                                  "max_abs_diff_dirtoken": float((a_dir - b_dir).abs().max()),
                                  "max_abs_patches": float(a_tok.abs().max())}
            print(f"[e2] unit-impulse check: {self.impulse_check}", flush=True)
            c = self.impulse_check
            if not (c["max_abs_diff_patches"] <= 1e-3 * c["max_abs_patches"]):      # the tolerance of test_features.py
                raise SystemExit(f"E2: the post-RIR path and the release forward with a unit impulse disagree: {c}")
        res = F.e2_files(self.model, x32, self.window_s, self.device)
        return [{"patches": r["patches"], "dirtoken": r["dirtoken"][None, :]} for r in res]


class RefRunner:
    def __init__(self, cfg):
        r = cfg["encoders"]["ref"]
        self.sr, self.n_fft, self.hop, self.n_mels = int(r["sample_rate_hz"]), int(r["n_fft"]), int(r["hop"]), int(r["n_mels"])

    def meta(self):
        return {}

    def run(self, xs, sr):
        return [F.ref_frames(F.ref_resample_16k(x, sr, self.sr), self.n_fft, self.hop, self.n_mels, self.sr) for x in xs]


# ----------------------------------------------------------------------------- main loop
def process_batch(runner, store, batch, inputs, offsets, cfg, frames, rates, encoder, sync):
    """One batch of files: per input and offset, the level rule then the encoder; parts, frames, gains, progress."""
    loaded = []
    for r in batch:
        x, sr = F.read_wav(r["wav"])
        if x.shape[0] != 2:
            raise SystemExit(f"{r['wav']}: {x.shape[0]} channels, expected 2")
        loaded.append((r["uid"], x, sr))
    target = float(cfg["level_rule"]["target_rms_dbfs"])
    t_model = 0.0
    for inp in inputs:
        for off in offsets:
            todo = [(u, x, sr) for (u, x, sr) in loaded if (u, inp, F.offset_label(off)) not in store.done_cache]
            if not todo:
                continue
            groups = {}
            for u, x, sr in todo:                                # one length and rate per encoder call
                groups.setdefault((x.shape[-1], sr), []).append((u, x))
            for (_, sr), items in groups.items():
                xs, gains = [], []
                for u, x in items:
                    y, g = F.apply_level_rule(F.make_input(x, inp), target, off)
                    xs.append(y)
                    gains.append({"uid": u, "input": inp, "sample_rate_hz": sr, **g})
                sync()
                t0 = time.perf_counter()
                outs = runner.run(xs, sr)
                sync()
                t_model += time.perf_counter() - t0
                uids = [u for u, _ in items]
                for tap in F.TAPS[encoder]:
                    X = np.stack([F.time_mean(o[tap]) for o in outs])
                    store.write_part(tap, inp, off, uids, X)
                    if frames and inp == "two_ear" and off == 0.0 and tap in F.FRAME_TAPS[encoder]:
                        for u, o in zip(uids, outs):
                            store.write_frames(tap, u, o[tap], rates[(encoder, tap)])
                store.append_jsonl("gains.jsonl", gains)
                prog = [{"uid": u, "input": inp, "offset_db": off} for u in uids]
                store.append_jsonl("progress.jsonl", prog)
                store.done_cache |= {(u, inp, F.offset_label(off)) for u in uids}
    return t_model


def stats(v):
    return {"n": len(v), "mean_s": statistics.fmean(v), "median_s": statistics.median(v), "min_s": min(v), "max_s": max(v)} if v else {"n": 0}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--run", type=Path, required=True, help="run folder; features go to <run>/features/<encoder>/")
    ap.add_argument("--file-list", type=Path, required=True)
    ap.add_argument("--encoder", choices=F.ENCODERS, required=True)
    ap.add_argument("--inputs", default=None, help="comma list; default config inputs")
    ap.add_argument("--offsets", default="0", help="dB around the level rule, comma list (0 and config readout offsets)")
    ap.add_argument("--readout-subset", action="store_true", help="only the level readout files (config level_rule.readout_n)")
    ap.add_argument("--frames", action="store_true", help="also write per-frame features of two_ear at offset 0")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default=None, help="cuda, cpu or mps; default cuda when present")
    ap.add_argument("--timing-batch", action="store_true", help="only the first config features.timing_batch files of the list")
    ap.add_argument("--e1-model-dir", type=Path, help="snapshot of the pinned revision with shards 1 and 7")
    ap.add_argument("--e2-repo-dir", type=Path, help="git clone of Spatial-AST at the pinned commit")
    ap.add_argument("--e2-checkpoint", type=Path, help="SpatialAST/finetuned.pth at the pinned dataset revision")
    a = ap.parse_args(argv)

    cfg = common.load_config(a.config)
    inputs = [s for s in (a.inputs.split(",") if a.inputs else cfg["inputs"]) if s]
    bad = [s for s in inputs if s not in cfg["inputs"] or s not in F.INPUTS]
    if bad:
        raise SystemExit(f"inputs {bad} are not in config inputs")
    offsets = parse_offsets(a.offsets, cfg)
    files = read_list(a.file_list)
    if a.readout_subset:
        keep = set(F.readout_subset([r["uid"] for r in files], cfg))
        files = [r for r in files if r["uid"] in keep]
    if a.timing_batch:
        files = files[: int(cfg["features"]["timing_batch"])]
    import torch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")

    t_load = time.perf_counter()
    if a.encoder == "e1":
        if not a.e1_model_dir:
            raise SystemExit("--e1-model-dir is needed")
        runner = E1Runner(cfg, a.e1_model_dir, device)
    elif a.encoder == "e2":
        if not (a.e2_repo_dir and a.e2_checkpoint):
            raise SystemExit("--e2-repo-dir and --e2-checkpoint are needed")
        runner = E2Runner(cfg, a.e2_repo_dir, a.e2_checkpoint, device)
    else:
        runner = RefRunner(cfg)
    t_load = time.perf_counter() - t_load

    store = F.FeatureStore(a.run, a.encoder)
    store.done_cache = store.done()
    want = [(r["uid"], i, F.offset_label(o)) for r in files for i in inputs for o in offsets]
    todo_files = [r for r in files if any((r["uid"], i, F.offset_label(o)) not in store.done_cache for i in inputs for o in offsets)]
    print(f"[{a.encoder}] {len(files)} files, {len(inputs)} inputs x {len(offsets)} offsets; "
          f"{len(want) - sum(1 for w in want if w not in store.done_cache)} already done, {len(todo_files)} files to run", flush=True)
    rates = F.frame_rates(cfg)
    sync = Sync(device)
    per_file, model_s = {}, 0.0
    t_pass = time.perf_counter()
    for i in range(0, len(todo_files), a.batch_size):
        batch = todo_files[i: i + a.batch_size]
        sync()
        t0 = time.perf_counter()
        model_s += process_batch(runner, store, batch, inputs, offsets, cfg, a.frames, rates, a.encoder, sync)
        dt = time.perf_counter() - t0
        for r in batch:
            per_file[r["uid"]] = dt / len(batch)
        print(f"[{a.encoder}] {min(i + a.batch_size, len(todo_files))}/{len(todo_files)} files, {dt / len(batch):.3f} s per file", flush=True)
    t_pass = time.perf_counter() - t_pass
    counts = store.merge([r["uid"] for r in read_list(a.file_list)])

    gpu = torch.cuda.get_device_name(0) if str(device).startswith("cuda") else None
    timing_p = store.root / "timing.json"
    timing = json.loads(timing_p.read_text(encoding="utf-8")) if timing_p.exists() else {}
    key = "timing_batch" if a.timing_batch else "pass"
    timing.setdefault(key, []).append({
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - t_pass)), "n_files": len(per_file),
        "inputs": inputs, "offsets_db": offsets, "batch_size": a.batch_size, "device": str(device), "gpu": gpu,
        "model_load_s": t_load, "wall_s": t_pass, "encoder_s": model_s, "seconds_per_file": stats(list(per_file.values())),
        "per_file_s": per_file, "note": "seconds per file = a batch's wall time (read, inputs, level rule, encoder, writes) / its files"})
    timing_p.write_text(json.dumps(timing, indent=2), encoding="utf-8")
    meta = {"argv": sys.argv, "encoder": a.encoder, "device": str(device), "gpu": gpu, "versions": {
        "python": sys.version, "numpy": np.__version__, "torch": torch.__version__, "platform": platform.platform()},
        "pooled_rows": counts, **runner.meta()}
    store.append_jsonl("run_meta.jsonl", [meta])
    print(f"[{a.encoder}] done: {len(per_file)} files in {t_pass:.1f} s; pooled files: {len(counts)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
