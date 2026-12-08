"""Inference cost of one policy call of the full-depth model (experiments/2026-12-02-full-depth-sizing/PLAN.md,
Question 3; the experiment's RUN.md runs it on Modal after the training measurement, with the time left).

What it measures: peak GPU memory and seconds per call of rollout.py's own policy path (rollout.Policy.act: the
Featurizer's VAE latent and encoder grids of the current frame, then proxy_wam.infer_actions under bf16 autocast, 10
denoising steps), with no simulator. One call = one observation per request in the batch, as the eval Jobs batch them.

Per (config in --configs) x (weights in --weights), one fresh Python process (the 'launch' mode starts them in order):
  - Featurizer first: rollout.Featurizer(sources, --vae-path, device), so the Wan 2.2 VAE and, for dinov3, the DINOv3
    encoder sit on the same GPU and are inside every memory figure, as in the eval Jobs.
  - model: pretrained_sizing.build(in_dim, device, --layers, model_kw, --seed), FastWAMJoint at the Wan 2.2 TI2V-5B width
    (pretrained_sizing.WAN_KW) with --layers blocks in both experts. Its VALUES ARE RANDOM (seeded init, no checkpoint):
    the cost of a call does not depend on the values, so no trained or Wan weights are loaded. weights 'fp32' keeps the
    built fp32 parameters (the 8-layer evaluations' setting); 'bf16' casts them with model.to(torch.bfloat16) for
    inference only, and runs through the same Policy.act as fp32: on CUDA under torch.autocast(bf16) with the fp32
    inputs Policy builds, which is what a bf16-cast rollout would do (inputs are not cast). On CPU Policy.act turns
    autocast off, so there a bf16 model fails on the fp32/bf16 dtype mismatch; test_full_depth_infer.py checks that
    the bf16 model runs under CPU autocast with fp32 inputs. A bf16 model that raises is recorded as an error with its
    message, not fixed.
  - policy config: PLACEHOLDERS that do not change cost: action_norm and state_norm lo = -1, hi = 1, and for an encoder
    feature_stats mean 0, std 1 (rollout's normalization is a few element-wise ops whatever the values).
  - requests: uint8 zero frames 224 x 224 x 3 for both cameras, state zeros(8), one instruction whose T5 file is in the
    slice's T5 cache (--instruction, or the first such task of the slice's meta in sorted order), eval seed 41.
  - rows: for each path in --paths ('eager', then 'cuda_graph' = rollout.GraphedInfer, what the eval Jobs use with
    --cuda-graph) and each batch size in --batches: a fresh rollout.Policy (so CUDA graphs of other rows are freed),
    torch.cuda.empty_cache() and reset_peak_memory_stats(), 1 warm-up call (for cuda_graph it includes the capture),
    then --timed calls, each between torch.cuda.synchronize() calls. Reported: outcome ok / oom / error
    (pretrained_sizing.classify: only torch.cuda.OutOfMemoryError is oom), peak max_memory_reserved and
    max_memory_allocated over the warm-up and timed calls, allocated bytes just before the warm-up (VAE, encoder, model,
    nothing else), median and all seconds per call, parameter count and bytes, card name and total memory.
Each row is appended to <out>/rows.jsonl as it ends (one JSON object per line, flushed); the launcher adds a
ProcessDied error row for every planned row a process did not write, and rewrites <out>/summary.json after each process
(and once more at the end) with every planned row, 'not run' for those whose process never started.

Depth: --layers (default 30, every 30-layer default unchanged). The 16-layer check (PLAN amendment 2026-12-08) runs
--layers 16, the model with Wan blocks 0 to 15 (the first 16 positions; values are random here, so which Wan blocks
would fill them does not change a cost), with --batches 1,4,8,16 (8 added: the eval Jobs' default --envs) and
--keep-tag "first 16 (mentor 2026-12-07)", which only adds keep_tag and blocks ("0-15") to every row. Without --keep-tag
the rows are as before.

Example (Modal, with the time RUN.md leaves after training, at least 420 s):
  timeout --signal=TERM --kill-after=30 420 python full_depth_infer.py launch --slice /vol/data/sizing-slice \
      --vae-path /vol/data/sizing-slice/models/Wan2.2_VAE.safetensors --out /vol/results/full-depth/fd-run1/infer --device cuda
"""

import argparse
import gc
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

import pretrained_sizing as PS
import proxy_wam as PW
import rollout as R
import t5_cache

LAYERS = 30                        # all 30 Wan 2.2 TI2V-5B blocks (PLAN Question)
SOURCE_DIMS = {"dinov3": 1024}     # DINOv3 ViT-L/16 channels (the slice's dims, 2026-11-12 LOG step 5)
CONFIGS = ("none", "dinov3")
WEIGHTS = ("fp32", "bf16")
PATHS = ("eager", "cuda_graph")
BATCHES = (1, 4, 16)
EVAL_SEED = 41
WARMUP, TIMED = 1, 5
NOTES = {
    "values": "model values are random (seeded init, no checkpoint loaded); the cost of a call does not depend on them",
    "placeholders": "action_norm / state_norm lo=-1 hi=1 and feature_stats mean 0 std 1 are placeholders; they do not "
                    "change the cost",
    "memory": "peaks include the Wan 2.2 VAE and, for an encoder config, the encoder, loaded on the same GPU as in the "
              "eval Jobs; reset (empty_cache + reset_peak_memory_stats) before each row's warm-up call",
    "bf16": "weights 'bf16' = model.to(torch.bfloat16) for inference only, not the 8-layer evaluations' setting "
            "(they keep fp32 weights under bf16 autocast)",
}


def placeholder_cfg(sources, dims):
    """The cfg rollout.Policy reads, with cost-neutral placeholders (see NOTES)."""
    in_dim = PW.VAE_DIM + sum(dims[s] for s in sources)
    return {"sources": [PW.VAE] + list(sources), "in_dim": in_dim,
            "action_norm": {"lo": [-1.0] * 7, "hi": [1.0] * 7},
            "state_norm": {"lo": [-1.0] * 8, "hi": [1.0] * 8},
            "feature_stats": {s: [[0.0] * dims[s], [1.0] * dims[s]] for s in sources},
            "placeholders": NOTES["placeholders"]}


def pick_instruction(slice_dir, t5_dir):
    """First task (sorted) of the slice's meta whose T5 file is in t5_dir."""
    tasks = set()
    for f in sorted(Path(slice_dir, "meta").glob("*.npz")):
        tasks |= {str(t) for t in np.load(f)["tasks"]}
    for t in sorted(tasks):
        if t5_cache.cache_path(t5_dir, t5_cache.prompt_of(t)).exists():
            return t
    raise FileNotFoundError(f"no task of {slice_dir}/meta has a T5 file in {t5_dir}")


def requests(batch, instruction, eval_seed=EVAL_SEED):
    zero = np.zeros((R.SIZE, R.SIZE, 3), np.uint8)
    return [{"agent": zero, "wrist": zero, "state": np.zeros(8, np.float32), "instruction": instruction,
             "eval_seed": eval_seed} for _ in range(batch)]


def _cuda(device):
    return torch.device(device).type == "cuda"


def _sync(device):
    if _cuda(device):
        torch.cuda.synchronize()


def _reset(device):
    gc.collect()
    if _cuda(device):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def resolve(spec):
    """'module:function' -> the function (as rollout.resolve)."""
    return R.resolve(spec)


def measure_one(policy_factory, batch, path, instruction, device, warmup=WARMUP, timed=TIMED):
    """One row's measurement; raises on failure (the caller classifies). Returns the measured fields."""
    _reset(device)
    before = torch.cuda.memory_allocated() if _cuda(device) else None
    pol = policy_factory(path == "cuda_graph")
    reqs = requests(batch, instruction)
    warm = []
    for _ in range(warmup):
        _sync(device)
        t = time.perf_counter()
        out = pol.act(reqs)
        _sync(device)
        warm.append(time.perf_counter() - t)
    times = []
    for _ in range(timed):
        _sync(device)
        t = time.perf_counter()
        out = pol.act(reqs)
        _sync(device)
        times.append(time.perf_counter() - t)
    res = {"allocated_before_bytes": before, "warmup_s": warm,
           "sec_per_call": {"median": float(np.median(times)), "min": float(min(times)), "max": float(max(times)),
                            "all": times},
           "action_shape": list(out.shape), "action_finite": bool(np.isfinite(out).all())}
    if _cuda(device):
        res.update(peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                   peak_allocated_bytes=torch.cuda.max_memory_allocated())
    else:
        res.update(peak_reserved_bytes=None, peak_allocated_bytes=None)
    del pol, out
    return res


def _append(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())


def measure_process(config, weights, *, slice_dir, t5_dir, vae_path, device, rows_file, layers=LAYERS, model_kw=None,
                    seed=0, batches=BATCHES, paths=PATHS, instruction=None, dims=None, featurizer_spec=None,
                    warmup=WARMUP, timed=TIMED, keep_tag=None, log=print):
    """Every row of one (config, weights) process, each appended to rows_file as it ends. A failure while setting up
    (featurizer, model, cast) is written as an error row for every planned row; a failure in a row is that row's error."""
    t0 = time.time()
    model_kw = dict(model_kw or {k: PS.WAN_KW[k] for k in ("hidden", "action_hidden", "heads", "head_dim")})
    dims = dict(dims or SOURCE_DIMS)
    sources = PW.config_sources(config)
    base = {"config": config, "weights": weights, "layers": layers, "model_kw": model_kw, "seed": seed,
            "eval_seed": EVAL_SEED, "warmup_calls": warmup, "timed_calls": timed, "notes": NOTES, "pid": os.getpid()}
    if keep_tag:            # only with --keep-tag (16-layer check); rows without it are as before
        base.update(keep_tag=keep_tag, blocks=f"0-{layers - 1}")
    base.update(PS.device_info(device))
    setup, err, model = {}, None, None
    try:
        if weights not in WEIGHTS:
            raise ValueError(f"weights {weights!r}: expected one of {WEIGHTS}")
        instruction = instruction or pick_instruction(slice_dir, t5_dir)
        setup["instruction"] = instruction
        cfg = placeholder_cfg(sources, dims)
        t = time.time()
        make_feat = resolve(featurizer_spec) if featurizer_spec else R.Featurizer
        featurize = make_feat(sources, vae_path, device)
        setup["featurizer_load_s"] = time.time() - t
        setup["featurizer"] = featurizer_spec or "rollout.Featurizer"
        setup["allocated_after_featurizer_bytes"] = torch.cuda.memory_allocated() if _cuda(device) else None
        t = time.time()
        model = PS.build(cfg["in_dim"], device, layers, model_kw, seed)
        if weights == "bf16":
            model = model.to(torch.bfloat16)
        model.eval()
        setup["build_s"] = time.time() - t
        setup.update(in_dim=cfg["in_dim"], params=sum(p.numel() for p in model.parameters()),
                     param_bytes=sum(p.numel() * p.element_size() for p in model.parameters()),
                     param_dtypes=sorted({str(p.dtype).replace("torch.", "") for p in model.parameters()}))
        setup["allocated_after_model_bytes"] = torch.cuda.memory_allocated() if _cuda(device) else None
        log(f"[{config} {weights}] setup {setup}")
    except BaseException as e:      # noqa: BLE001 - recorded as error rows, never raised
        err = e
    for path in paths:
        for b in batches:
            row = {**base, **setup, "batch": b, "path": path}
            if err is not None:
                row.update(PS.classify(err), stage="setup")
            else:
                t = time.time()
                try:
                    factory = lambda graph: R.Policy(model, cfg, featurize, t5_dir, device, cuda_graph=graph)
                    row.update(measure_one(factory, b, path, instruction, device, warmup, timed))
                    row.update(PS.classify(None))
                except BaseException as e:      # noqa: BLE001 - every ending is classified and written
                    row.update(PS.classify(e), peak_reserved_bytes=torch.cuda.max_memory_reserved() if _cuda(device)
                               else None, peak_allocated_bytes=torch.cuda.max_memory_allocated() if _cuda(device)
                               else None, peak_note="peaks up to the failure")
                row.update(stage="call", row_wall_s=time.time() - t)
                _reset(device)
            row["process_elapsed_s"] = time.time() - t0
            _append(rows_file, row)
            log(f"[{config} {weights} {path} B={b}] {row['outcome']}"
                + (f" median {row['sec_per_call']['median']:.3f} s/call" if row["outcome"] == "ok" else
                   f": {row.get('error_type')}: {row.get('error_message', '')[:300]}")
                + (f", peak reserved {row['peak_reserved_bytes'] / 2**30:.2f} GiB"
                   if row.get("peak_reserved_bytes") is not None else ""))
    return 0 if err is None else 4


# ---------------------------------------------------------------------------
# Launcher (one process per config x weights)
# ---------------------------------------------------------------------------

_current = {"proc": None, "stop": False}


def _on_term(signum, frame):
    _current["stop"] = True
    if _current["proc"] is not None and _current["proc"].poll() is None:
        _current["proc"].terminate()


def _rows(path):
    p = Path(path)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def summarize(rows, planned):
    """Rows grouped by (config, weights, path, batch), in the planned order. A planned row with no row in the file
    (its process never started, e.g. after the time limit stopped the launcher) is an explicit 'not run' row."""
    by = {(r["config"], r["weights"], r["path"], r["batch"]): r for r in rows}
    out = []
    for k in planned:
        r = by.get(k)
        out.append({"config": k[0], "weights": k[1], "path": k[2], "batch": k[3],
                    "outcome": r["outcome"] if r else "not run",
                    "sec_per_call_median": (r.get("sec_per_call") or {}).get("median") if r else None,
                    "peak_reserved_bytes": r.get("peak_reserved_bytes") if r else None,
                    "peak_allocated_bytes": r.get("peak_allocated_bytes") if r else None,
                    "params": r.get("params") if r else None,
                    "error": (f"{r.get('error_type')}: {r.get('error_message', '')[:300]}"
                              if r["outcome"] != "ok" else None) if r else
                    "not run: its process never started (the launcher stopped first, e.g. at the time limit)"})
    return out


def launch(args):
    signal.signal(signal.SIGTERM, _on_term)
    out = Path(args.out)
    rows_file, summary = out / "rows.jsonl", out / "summary.json"
    for f in (rows_file, summary):
        if f.exists():      # never overwrite results (_standards/03)
            raise FileExistsError(f"{f} exists; use a new --out")
    out.mkdir(parents=True, exist_ok=True)
    configs, weights = args.configs.split(","), args.weights.split(",")
    paths, batches = args.paths.split(","), [int(b) for b in args.batches.split(",")]
    planned = [(c, w, p, b) for c in configs for w in weights for p in paths for b in batches]
    t_all = time.time()
    for c in configs:
        for w in weights:
            if _current["stop"]:
                break
            cmd = [sys.executable, str(Path(__file__).resolve()), "measure", "--config", c, "--weights", w,
                   "--rows-file", str(rows_file)]
            for k in ("slice", "t5", "vae_path", "device", "layers", "hidden", "action_hidden", "heads", "head_dim",
                      "seed", "batches", "paths", "instruction", "featurizer_spec", "dims", "warmup", "timed",
                      "keep_tag"):
                v = getattr(args, k)
                if v is not None:
                    cmd += [f"--{k.replace('_', '-')}", str(v)]
            print(f"=== infer launcher: config={c} weights={w}", flush=True)
            t = time.time()
            proc = subprocess.Popen(cmd)
            _current["proc"] = proc
            rc = proc.wait()
            _current["proc"] = None
            done = {(r["config"], r["weights"], r["path"], r["batch"]) for r in _rows(rows_file)}
            for p in paths:
                for b in batches:
                    if (c, w, p, b) not in done:
                        _append(rows_file, {"config": c, "weights": w, "path": p, "batch": b, "outcome": "error",
                                            "error_type": "ProcessDied", "stage": "process",
                                            "error_message": f"exit code {rc} without writing this row"
                                            + (" (stopped by the time limit)" if _current["stop"] else ""),
                                            "returncode": rc, "process_wall_s": time.time() - t})
            PS._write_json(summary, {"rows": summarize(_rows(rows_file), planned), "notes": NOTES,
                                     "repo_commit": PS.git_commit(), "elapsed_s": time.time() - t_all,
                                     "stopped_by_time_limit": _current["stop"]})
    PS._write_json(summary, {"rows": summarize(_rows(rows_file), planned), "notes": NOTES,
                             "repo_commit": PS.git_commit(), "elapsed_s": time.time() - t_all,
                             "stopped_by_time_limit": _current["stop"]})
    print(f"=== infer launcher done in {time.time() - t_all:.0f}s", flush=True)
    return 124 if _current["stop"] else 0


def parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("mode", choices=["launch", "measure"])
    p.add_argument("--slice", required=True, help="data slice root (meta/, t5/), as pretrained_sizing's --feats")
    p.add_argument("--t5", default=None, help="T5 cache dir (default <slice>/t5)")
    p.add_argument("--vae-path", required=True, help="Wan2.2_VAE.safetensors")
    p.add_argument("--out", default=None, help="launch: results folder (rows.jsonl, summary.json)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--layers", type=int, default=LAYERS)
    p.add_argument("--hidden", type=int, default=PS.WAN_KW["hidden"])
    p.add_argument("--action-hidden", type=int, default=PS.WAN_KW["action_hidden"])
    p.add_argument("--heads", type=int, default=PS.WAN_KW["heads"])
    p.add_argument("--head-dim", type=int, default=PS.WAN_KW["head_dim"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--configs", default=",".join(CONFIGS))
    p.add_argument("--weights", default=",".join(WEIGHTS), help="launch: comma-separated; measure: one")
    p.add_argument("--paths", default=",".join(PATHS))
    p.add_argument("--batches", default=",".join(map(str, BATCHES)))
    p.add_argument("--instruction", default=None, help="default: first task of the slice's meta with a T5 file")
    p.add_argument("--featurizer-spec", default=None, help="module:function in place of rollout.Featurizer (tests)")
    p.add_argument("--dims", default=None, help="JSON {source: channels}, default " + json.dumps(SOURCE_DIMS))
    p.add_argument("--warmup", type=int, default=WARMUP)
    p.add_argument("--timed", type=int, default=TIMED)
    p.add_argument("--keep-tag", default=None,
                   help="tag written into every row with blocks 0-(layers-1), e.g. 'first 16 (mentor 2026-12-07)'")
    p.add_argument("--config", default=None, help="measure: one config")
    p.add_argument("--rows-file", default=None, help="measure: JSONL file the rows are appended to")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.mode == "launch":
        if not args.out:
            raise SystemExit("launch needs --out")
        return launch(args)
    return measure_process(
        args.config, args.weights, slice_dir=args.slice, t5_dir=args.t5 or str(Path(args.slice) / "t5"),
        vae_path=args.vae_path, device=args.device, rows_file=args.rows_file, layers=args.layers,
        model_kw={"hidden": args.hidden, "action_hidden": args.action_hidden, "heads": args.heads,
                  "head_dim": args.head_dim},
        seed=args.seed, batches=[int(b) for b in args.batches.split(",")], paths=args.paths.split(","),
        instruction=args.instruction, dims=json.loads(args.dims) if args.dims else None,
        featurizer_spec=args.featurizer_spec, warmup=args.warmup, timed=args.timed, keep_tag=args.keep_tag)


if __name__ == "__main__":
    sys.exit(main())
