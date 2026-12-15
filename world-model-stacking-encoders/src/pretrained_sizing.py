"""Sizing check for a pretrained-start world action model (experiments/2026-11-12-pretrained-start-sizing/PLAN.md,
Steps 4-6; loading facts from step2-reading.md in the same folder, which overrides the PLAN where they differ).

What it does: builds proxy_wam's FastWAMJoint (Fast-WAM 7faa711) at the full Wan 2.2 TI2V-5B width (video expert 3072
wide, FFN 14336, 24 heads of 128; action expert 1024 wide, FFN 4096) with only the kept blocks (default 0-7, the
user's choice, tagged "first 8, user's choice"), loads the Wan 2.2 DiT weights by name with its own safetensors
reader (only the shards that hold the kept blocks; Fast-WAM's loader can't take a subset or widen the input), widens
the patch embedding and the output head for an extra encoder's channels, and measures peak GPU memory and seconds per
step on real cached batches, under the proxy's recipe (fp32 weights, bf16 autocast, fp32 AdamW, grad clip 1.0).

Parts not loaded from Wan (Open item 5, the user's choice 2026-11-12; cost does not depend on it):
  - extra-channel slice of the widened patch embedding (input columns) and head (output rows, weight and bias): zero,
    so the widened model starts as the pretrained one on the VAE channels and predicts 0 for the extra channels;
  - action expert (blocks, embeddings, action encoder and head) and proprio encoder: fresh, as proxy_wam.build_model
    builds them (each module's own init, seeded). Fast-WAM itself derives its action expert from the Wan DiT by
    interpolation (step2-reading.md Q4); that is not done here.

Process layout (PLAN Step 6): every micro-batch size and the full-optimizer-step run is its own Python process. The
`launch` mode runs them in order and rewrites results/measure-<config>.json after each one ends:
  sweep m=1 (--from-wan): build, load Wan, write load-<config>.json and sanity-<config>.json, one optimizer step,
      save model + AdamW state to --state-dir (local disk), then measure;
  sweep m=2, 4, ... 128: load the saved state, one optimizer step at m, measure; stop at the first oom or error;
  optstep at m*: global batch 128 as 128/m* accumulated micro-batches, 1 warm-up + 2 timed optimizer steps;
      repeated once at m*/2 in a fresh process if it ends in oom or its peak is above 0.9 x total memory.
      m* is picked from the larger of each m's sweep peak and that process's own full-optimizer-step peak.
Each process ends as ok, oom (only torch.cuda.OutOfMemoryError) or error (type and message), never confused.

Options added for the 16-layer check (experiments/2026-12-02-full-depth-sizing/PLAN.md, amendment 2026-12-08). All are off by
default; with all of them off the launcher runs the same processes with the same command lines and writes the same
files as before (test_pretrained_sizing.py check 11 compares with the file before the change, loaded from git):
  --optstep-every-ok      the global-batch optimizer steps run at EVERY swept m that ended ok, divides the global batch
                          and is >= --optstep-min-m (default 2), largest first, in place of the m* / m*/2 rule
                          (measurement 2: step time at 8, 4 and 2, not only at m*);
  --sweep-stop-above-line the sweep also stops after an ok m >= 8 whose peak (larger of micro-step and full-step) is
                          above 0.9 x the total memory torch reports, so m = 16 runs only if m = 8 is under the line;
                          it never stops the sweep before m = 8 has run (1, 2, 4 and 8 always run, unless one ends in
                          oom or error, which stops the sweep as before);
  --long-steps N          after the optimizer steps, one more process ('longrun') at the largest m that fits (the fit
                          summary's largest_m_that_fits; on CPU the largest m with an ok optimizer-step row): 1 warm-up
                          + N timed optimizer steps of the global batch, with the peak reserved read after every step
                          (measurement 6). --long-budget-s T (0 = none) bounds it: after each timed step, if the time
                          since the warm-up step began plus that step's time would pass T, it stops there and reports
                          the count actually run (long_steps_run, stopped_by_budget); at least 1 timed step runs. Its micro-batches are assembled step by step outside the timed window (the
                          step itself calls the same micro_step and opt_update as 'optstep');
  --ckpt-dir DIR          the 'longrun' process then writes the checkpoint as pretrained_train.py does (proxy_wam.save_ckpt:
                          model, AdamW state with both moments, step, RNG, and the trainer's extra keys) and model.pt
                          ({"model", "config"}, fsync'ed, renamed), each timed, sizes read from disk, then deletes both
                          (--keep-ckpt keeps them) (measurement 3);
  --report-extras         measure-<config>.json gets 'extras': the parameter count from load-<config>.json, the 0.9
                          line from the total memory torch reports (the verdict's) with nvidia-smi's total beside it,
                          and the frame counts of the slice (per suite and in all).

Two-card split (off by default; two_card_split.py): --split-devices cuda:0,cuda:1 --split-layer K measures the same
model with layer pairs K.. of both experts and both output heads on the second card, the embeddings and layer pairs
0..K-1 on the first (--device); K = layers / 2 is the even split. Every child process gets both flags; the two cards
must have the same name (checked at the start of every process). The optstep and longrun rows also get placement
(a counter per block of both experts and per head, read after the first global-batch step: each must have run once per
forward, only on its planned card) and params_per_card (parameter elements on each card by the plan). Each row then
has the per-card figures beside the usual ones: peak_reserved_bytes_by_device and
peak_allocated_bytes_by_device ([first, second]), static_allocated_bytes_by_device, the per-step list
peak_reserved_after_each_step_by_device and reserved_after_last_step_bytes_by_device (longrun), nvidia_smi_used_mib_by_gpu
(every GPU nvidia-smi lists, in its order) and split_cards (name and total memory of each card). The single-number
fields keep their names and hold the larger of the two cards (the card that binds), total_memory_bytes the smaller
card's total, so the one-number fit verdict reads the fuller card against the smaller card; measure-<config>.json
also gets fit_per_card (each card's peak against 0.9 x its own torch total). Seconds per step are timed after
synchronizing both cards. GPU utilization is not sampled by this script (it never was). With the option off no child
command line, row or file changes.

--record-dir DIR (longrun only, off by default, one-card or split): the steps run as pretrained_train.optimizer_step runs
them (host draws from (seed, step), forward_backward, the clip, AdamW) and step_records.Recorder writes into
DIR/<config>-longrun-m<m> the hash of the starting parameters, each step's loss, parts, pre-clip gradient norm, clip
flag and batch and draw hashes, the first step's gradients and the final update as full fp32 tensors (about 14 GB per
run at 8 layers); step_records.py compares such records offline. The start hash is taken after the state is loaded and
before the first step; batch and draw hashes are taken before each step's timed window, and the gradient write falls
in the warm-up step, which the timed statistics leave out. Several recorded runs start from ONE state file made once,
by one sweep process, and each run is a longrun process started directly (not through the launcher, which would make
a new state), with or without the split flags:
  python pretrained_sizing.py sweep --config dinov3 --m 1 --from-wan --row-file O/rows/state.json --feats F \
      --wan-dir W --keep 0-7 --out O --state-dir SD
  python pretrained_sizing.py longrun --config dinov3 --m 4 --long-steps 4 --record-dir REC/A1 \
      --row-file O/rows/A1.json --feats F --wan-dir W --keep 0-7 --out O --state-dir SD \
      [--split-devices cuda:0,cuda:1 --split-layer 4]
--long-steps 4 records 5 optimizer steps (the warm-up step and 4 timed ones) at a constant learning rate of 1e-4 (the
loaded AdamW state's). If the state file is missing, the process stops before anything is recorded (an error row).

Re-check of 2026-12-14 (experiments/2026-12-02-full-depth-sizing/PLAN.md, that amendment's section 4; off by default,
and with them off no setting is touched and every child command line, row and recorded quantity is as before,
test_pretrained_sizing.py check 13):
  --deterministic strict|warn-only  first thing in the process: torch.use_deterministic_algorithms(True) (warn-only:
                          warn_only=True), torch.backends.cudnn.deterministic = True, torch.backends.cudnn.benchmark =
                          False, nothing else; the process stops before any CUDA work unless CUBLAS_WORKSPACE_CONFIG is
                          exactly :4096:8 in its environment; the settings in force go into the row ("deterministic")
                          and record.json's meta (deterministic_setup);
  --det-warnings FILE     with --deterministic (required with warn-only): every warning the process raises, each
                          distinct one once and a count of each at the end (WarningLog);
  --attn-probe            longrun with --record-dir: which attention backend ran for the first micro-batch, written
                          into the row and record.json ("attention_backend"); it changes nothing computed or drawn
                          (AttentionProbe; on a CPU only its plumbing runs).
The launcher passes the first two to every child and --attn-probe to the recorded long run, only when they are set.
  CUBLAS_WORKSPACE_CONFIG=:4096:8 python pretrained_sizing.py longrun ... --record-dir REC/A1 --deterministic strict \
      --attn-probe

Example (inside the 3,600 s inner limit, as the Modal app runs it):
  timeout --signal=TERM --kill-after=60 3600 python pretrained_sizing.py launch --feats /vol/data/sizing-slice \
      --wan-dir /vol/wan/Wan2.2-TI2V-5B --configs none,dinov3 --out /vol/results/run1 --state-dir /tmp/sizing-state
"""

import argparse
import atexit
import contextlib
import json
import math
import os
import signal
import subprocess
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import torch

import proxy_wam as P
import two_card_split as TCS
from diagnostics import git_commit

FASTWAM_COMMIT = "7faa71108368fbb3b6885649f112af607427a2d4"
WAN_ID = "Wan-AI/Wan2.2-TI2V-5B"
WAN_INDEX = "diffusion_pytorch_model.safetensors.index.json"
WAN_CONFIG = "config.json"
WAN_LAYERS = 30
WAN_KW = {"hidden": 3072, "action_hidden": 1024, "heads": 24, "head_dim": 128}   # step2-reading.md Q3
KEEP_DEFAULT = "0-7"
KEEP_TAG = "first 8, user's choice"
SWEEP_MS = (1, 2, 4, 8, 16, 32, 64, 128)
GLOBAL_BATCH = 128            # proxy_wam.py --batch-size
BUFFER_EPISODES = 16          # proxy_wam.py --buffer-episodes
WARMUP, TIMED = 3, 10         # sweep micro-steps
OPT_WARMUP, OPT_TIMED = 1, 2  # full optimizer steps
FIT_FRACTION = 0.9            # PLAN "Decision rule": fits if peak reserved <= 0.9 x reported total memory
WIDENED = ("patch_embedding.weight", "head.head.weight", "head.head.bias")
EXPECTED_NEW = ("action_expert.", "proprio_encoder.")
INIT_NOTE = {
    "partly loaded": "VAE-channel slice (first 48 input channels of patch_embedding, first 48 output channels per "
                     "patch position of head.head) copied from Wan 2.2; extra-channel slice set to zero (user's "
                     "choice 2026-11-12, PLAN Open item 5)",
    "new": "fresh, as proxy_wam.build_model builds them (each module's own PyTorch init, after torch.manual_seed(seed)); "
           "Fast-WAM itself derives the action expert from the Wan DiT by linear interpolation with alpha scaling "
           "(step2-reading.md Q4), not done here; the cost does not depend on it",
}


DETERMINISTIC_MODES = ("off", "strict", "warn-only")
CUBLAS_WORKSPACE = ":4096:8"


class DeterministicSetupError(RuntimeError):
    """--deterministic cannot be applied as asked (the process stops before any CUDA work)."""


class WarningLog:
    """--det-warnings FILE: every warning the process raises (Python's and torch's, which reach Python's warnings) is
    shown every time (warnings.simplefilter("always")); the first occurrence of each distinct warning (category,
    message, file, line) is appended to FILE at once and printed as before, and at the end of the process FILE gets one
    COUNT line per distinct warning with the number of times it was raised. The file is appended to, so several
    processes may share it."""

    def __init__(self, path, mode):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.counts = {}
        self._show_orig = warnings.showwarning
        self._write(f"# det-warnings: pid {os.getpid()}, --deterministic {mode}, argv {' '.join(sys.argv)}")
        warnings.simplefilter("always")
        warnings.showwarning = self._show
        atexit.register(self.close)

    @staticmethod
    def _line(key):
        cat, msg, fname, lineno = key
        return f"{cat}: {' | '.join(msg.splitlines())} ({fname}:{lineno})"

    def _write(self, text):
        with open(self.path, "a") as f:
            f.write(text + "\n")
            f.flush()

    def _show(self, message, category, filename, lineno, file=None, line=None):
        key = (category.__name__, str(message), str(filename), int(lineno))
        n = self.counts.get(key, 0)
        self.counts[key] = n + 1
        if n == 0:
            self._write("WARNING " + self._line(key))
            self._show_orig(message, category, filename, lineno, file, line)

    def close(self):
        for key, n in self.counts.items():
            self._write(f"COUNT {n} " + self._line(key))
        self._write(f"# end pid {os.getpid()}: {len(self.counts)} distinct warnings, {sum(self.counts.values())} in all")


def deterministic_settings(mode, warnings_file=None):
    """The settings in force, read back from torch and the environment (written into rows, record.json and config)."""
    bc = torch.backends.cuda
    return {"mode": mode, "use_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "fill_uninitialized_memory": bool(torch.utils.deterministic.fill_uninitialized_memory),
            "allow_tf32": {"matmul": bool(bc.matmul.allow_tf32), "cudnn": bool(torch.backends.cudnn.allow_tf32)},
            "sdp_enabled": {"flash": bc.flash_sdp_enabled(), "efficient": bc.mem_efficient_sdp_enabled(),
                            "math": bc.math_sdp_enabled(), "cudnn": bc.cudnn_sdp_enabled()},
            "det_warnings_file": str(warnings_file) if warnings_file else None,
            "set": "first thing in the process: use_deterministic_algorithms(True"
                   + (", warn_only=True" if mode == "warn-only" else "") + "), cudnn.deterministic = True, "
                   "cudnn.benchmark = False; nothing else (no SDPA backend switch, TF32 and fill_uninitialized_memory "
                   "left at their defaults)"}


def deterministic_setup(mode, warnings_file=None):
    """--deterministic (PLAN.md amendment of 2026-12-14, section 4, for the re-check only). off: touches nothing and
    returns None. strict / warn-only: stops with DeterministicSetupError unless CUBLAS_WORKSPACE_CONFIG is exactly
    :4096:8 in the process environment (torch reads it once, so it is set before the process starts); then
    torch.use_deterministic_algorithms(True) (warn-only: warn_only=True), torch.backends.cudnn.deterministic = True,
    torch.backends.cudnn.benchmark = False, and nothing else; warnings_file starts a WarningLog (required for
    warn-only). Returns deterministic_settings."""
    if mode not in DETERMINISTIC_MODES:
        raise DeterministicSetupError(f"--deterministic {mode!r}: expected one of {DETERMINISTIC_MODES}")
    if mode == "off":
        if warnings_file:
            raise DeterministicSetupError("--det-warnings needs --deterministic strict or warn-only")
        return None
    env = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if env != CUBLAS_WORKSPACE:
        raise DeterministicSetupError(
            f"--deterministic {mode} needs CUBLAS_WORKSPACE_CONFIG={CUBLAS_WORKSPACE} in the process environment, set "
            f"before the process starts (torch reads it once); it is {env!r}. Stopped before any CUDA work.")
    if mode == "warn-only" and not warnings_file:
        raise DeterministicSetupError("--deterministic warn-only needs --det-warnings FILE")
    torch.use_deterministic_algorithms(True, warn_only=mode == "warn-only")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if warnings_file:
        WarningLog(warnings_file, mode)
    return deterministic_settings(mode, warnings_file)


_SDP_NAMES = {0: "math", 1: "flash", 2: "efficient", 3: "cudnn"}
SELECTED_HOW = ("inferred, not observed: the backend torch's selection rule picks for this call's inputs (the first in "
                "its priority order that is enabled and passes can_use_*); no kernel name was read")


def _sdpa_args(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    return query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa


class AttentionProbe:
    """--attn-probe: which attention backend runs. While watch() is active, torch.nn.functional.scaled_dot_product_attention
    (the one call Fast-WAM's attention makes, wan_video_dit.flash_attention) is replaced by a function that reads each
    call's inputs and then calls the original with the same arguments, so nothing it computes changes and no random
    number is drawn. For each distinct call (shapes, dtypes, mask, device) it casts the inputs as autocast casts them
    and asks torch.backends.cuda.can_use_flash_attention / can_use_efficient_attention / can_use_cudnn_attention with
    debug=True (their reasons are kept), and names the backend torch picks: the first, in torch's priority order, that is
    enabled and usable (math if none is). On a CPU the three checks are CUDA's and no backend is named: there only the
    plumbing is tested."""

    def __init__(self):
        self.calls = 0
        self.seen = {}

    @contextlib.contextmanager
    def watch(self):
        fn = torch.nn.functional
        orig = fn.scaled_dot_product_attention

        def sdpa(*a, **kw):
            self._look(*a, **kw)
            return orig(*a, **kw)

        fn.scaled_dot_product_attention = sdpa
        try:
            yield self
        finally:
            fn.scaled_dot_product_attention = orig

    def _look(self, *a, **kw):
        self.calls += 1
        try:
            q, k, v, mask, dropout_p, is_causal, scale, gqa = _sdpa_args(*a, **kw)
            dev = q.device.type
            sig = json.dumps([dev, [list(x.shape) for x in (q, k, v)], [str(x.dtype) for x in (q, k, v)],
                              None if mask is None else [list(mask.shape), str(mask.dtype)], float(dropout_p),
                              bool(is_causal), scale, bool(gqa)])
        except Exception as e:
            self.seen.setdefault("unreadable", {"calls": 0, "probe_error": f"{type(e).__name__}: {e}"})["calls"] += 1
            return
        if sig in self.seen:
            self.seen[sig]["calls"] += 1
            return
        e = {"calls": 1, "call": json.loads(sig)}
        self.seen[sig] = e
        try:
            with torch.no_grad():
                cast = torch.is_autocast_enabled(dev)
                dt = torch.get_autocast_dtype(dev) if cast else None
                qc, kc, vc = (x.to(dt) if cast and x.is_floating_point() else x for x in (q, k, v))
                mc = mask.to(dt) if cast and mask is not None and mask.is_floating_point() else mask
                e["autocast"] = {"enabled": cast, "dtype": str(dt) if cast else None,
                                 "inputs_as_cast": [str(x.dtype) for x in (qc, kc, vc)]}
                bc = torch.backends.cuda
                params = bc.SDPAParams(qc, kc, vc, mc, float(dropout_p), bool(is_causal), bool(gqa))
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    can = {"flash": bool(bc.can_use_flash_attention(params, True)),
                           "efficient": bool(bc.can_use_efficient_attention(params, True)),
                           "cudnn": bool(bc.can_use_cudnn_attention(params, True))}
                e["can_use"] = can
                e["debug_messages"] = [str(x.message) for x in w]
                del qc, kc, vc, mc, params
            enabled = {"flash": bc.flash_sdp_enabled(), "efficient": bc.mem_efficient_sdp_enabled(),
                       "math": bc.math_sdp_enabled(), "cudnn": bc.cudnn_sdp_enabled()}
            order = [_SDP_NAMES.get(int(i), str(i)) for i in torch._C._get_sdp_priority_order()]
            e["enabled"], e["priority_order"] = enabled, order
            if dev != "cuda":
                e["selected"] = None
                e["selected_note"] = f"{dev}: the can_use_* checks are CUDA's; no backend named (plumbing only)"
            else:
                e["selected"] = next((b for b in order if enabled.get(b) and (b == "math" or can.get(b))), None)
            e["selected_how"] = SELECTED_HOW
        except Exception as ex:
            e["probe_error"] = f"{type(ex).__name__}: {ex}"

    def report(self):
        dist = list(self.seen.values())
        return {"method": "torch.backends.cuda.can_use_flash_attention / can_use_efficient_attention / "
                          "can_use_cudnn_attention with debug=True on each distinct scaled_dot_product_attention call's "
                          "inputs, cast as autocast casts them; the backend named is the first in torch's priority "
                          "order that is enabled and usable (math if none); the backward runs the same backend",
                "watched": "the first micro-batch of the first optimizer step of this process (its forward and "
                           "backward)",
                "sdpa_calls": self.calls, "distinct_calls": dist,
                "selected": sorted({str(x.get("selected")) for x in dist}), "selected_how": SELECTED_HOW}


class LoadError(RuntimeError):
    """The Wan weights did not load as intended (PLAN Step 4 stops here)."""


class SanityError(RuntimeError):
    """A sanity item failed (non-finite loss at start; PLAN Step 5 stops here)."""


# ---------------------------------------------------------------------------
# Model and loading (Step 4)
# ---------------------------------------------------------------------------

def parse_keep(s):
    """'0-7' -> [0..7]; '0,4,8' -> [0, 4, 8]."""
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    if len(set(out)) != len(out) or any(i < 0 for i in out):
        raise ValueError(f"bad --keep {s!r}")
    return out


def build(in_dim, device, n_layers, model_kw, seed):
    """proxy_wam.build_model at the given width with n_layers in both experts, parameters created on `device`."""
    torch.manual_seed(seed)
    with torch.device(device):
        return P.build_model(in_dim, device, layers=n_layers, **model_kw)


def source_name_map(ckpt_names, keep):
    """{checkpoint name: model name under video_expert, or None for a block that is not kept}. Wan's names equal
    WanVideoDiT's (step2-reading.md Q2); the only mapping is block index src -> position in `keep`."""
    pos = {src: dst for dst, src in enumerate(keep)}
    out = {}
    for n in ckpt_names:
        if n.startswith("blocks."):
            _, i, rest = n.split(".", 2)
            out[n] = f"blocks.{pos[int(i)]}.{rest}" if int(i) in pos else None
        else:
            out[n] = n
    return out


def _check_config(cfg, video, n_vae):
    want = {"dim": video.hidden_dim, "ffn_dim": video.blocks[0].ffn_dim, "freq_dim": video.freq_dim,
            "num_heads": video.num_heads, "in_dim": n_vae, "out_dim": n_vae}
    bad = {k: (cfg.get(k), v) for k, v in want.items() if cfg.get(k) != v}
    if bad:
        raise LoadError(f"checkpoint config.json differs from the built model (checkpoint, model): {bad}")


def _widened_views(p, name, src_shape, n_vae, patch):
    """(loaded slice of p, extra slice of p, shape to view the 48-channel source as) for a widened parameter.
    patch_embedding.weight: (H, C_in, 1, 2, 2), input channels on dim 1. head.head: rows ordered (x y z c), c innermost
    (WanVideoDiT.unpatchify), so rows view as (patch positions, C_out)."""
    src_shape = tuple(src_shape)
    if name == "patch_embedding.weight":
        if src_shape[1] != n_vae or p.shape[0] != src_shape[0] or tuple(p.shape[2:]) != src_shape[2:] \
                or p.shape[1] <= n_vae:
            raise LoadError(f"{name}: cannot widen source {src_shape} into {tuple(p.shape)}")
        return p[:, :n_vae], p[:, n_vae:], src_shape
    k = math.prod(patch)
    rest = tuple(p.shape[1:])
    if src_shape[0] != n_vae * k or p.shape[0] % k or p.shape[0] // k <= n_vae or src_shape[1:] != rest:
        raise LoadError(f"{name}: cannot widen source {src_shape} into {tuple(p.shape)}")
    pv = p.view((k, p.shape[0] // k) + rest)
    return pv[:, :n_vae], pv[:, n_vae:], (k, n_vae) + rest


@torch.no_grad()
def verify_against_file(model, wan_dir, entries, n_vae=P.VAE_DIM):
    """Re-read every loaded or partly loaded tensor from its safetensors file, cast as Fast-WAM's loader casts on read
    (value.to(torch_dtype), helpers/io.py:131-135, torch_dtype = the parameter's dtype), and compare with the parameter
    as it now is: max |difference| on the loaded part, max |value| on a widened parameter's extra slice. Writes both
    into `entries`; raises LoadError if any is nonzero."""
    from safetensors import safe_open
    wan_dir = Path(wan_dir)
    index = json.loads((wan_dir / WAN_INDEX).read_text())["weight_map"]
    params = dict(model.named_parameters())
    patch = tuple(model.video_expert.patch_size)
    by_shard = {}
    for n, e in entries.items():
        if e["tag"] in ("loaded", "partly loaded"):
            by_shard.setdefault(index[e["source"]], []).append(n)
    for sh, ns in sorted(by_shard.items()):
        with safe_open(str(wan_dir / sh), framework="pt", device="cpu") as f:
            for n in ns:
                e, p = entries[n], params[n].detach()
                ref = f.get_tensor(e["source"]).to(p.dtype)
                if e["tag"] == "loaded":
                    e["max_abs_diff"] = float((p - ref.to(p.device)).abs().max())
                else:
                    lv, xv, shape = _widened_views(p, n[len("video_expert."):], ref.shape, n_vae, patch)
                    e["max_abs_diff"] = float((lv - ref.view(shape).to(p.device)).abs().max())
                    e["extra_slice_max_abs"] = float(xv.abs().max())
                e["checked_against"] = "tensor re-read from the safetensors file, cast to the parameter dtype"
    bad = {n: e for n, e in entries.items() if e["tag"] != "new"
           and (e.get("max_abs_diff") != 0 or e.get("extra_slice_max_abs", 0) != 0)}
    if bad:
        raise LoadError(f"nonzero difference after loading: {list(bad.items())[:10]}")


@torch.no_grad()
def load_wan(model, wan_dir, keep, n_vae=P.VAE_DIM, log=print):
    """Load the Wan 2.2 DiT into model.video_expert by name, reading only the shards that hold the kept blocks and
    the non-block tensors. Returns the Step 4 report. Raises LoadError on: a checkpoint tensor (kept block or
    non-block) with no model parameter, a video-expert parameter with no checkpoint tensor, a shape mismatch other
    than the planned widening, a nonzero difference after copying, or an unexpected new parameter."""
    from safetensors import safe_open
    wan_dir = Path(wan_dir)
    index = json.loads((wan_dir / WAN_INDEX).read_text())["weight_map"]
    video = model.video_expert
    _check_config(json.loads((wan_dir / WAN_CONFIG).read_text()), video, n_vae)
    if len(keep) != len(video.blocks):
        raise LoadError(f"keep {keep} has {len(keep)} blocks, model has {len(video.blocks)}")
    n_src_blocks = 1 + max(int(n.split(".")[1]) for n in index if n.startswith("blocks."))
    if max(keep) >= n_src_blocks:
        raise LoadError(f"keep {keep} reaches past the checkpoint's {n_src_blocks} blocks")
    if dict(video.named_buffers()):
        raise LoadError(f"video expert has buffers the report does not cover: {list(dict(video.named_buffers()))}")
    params = dict(video.named_parameters())
    names = source_name_map(index, keep)
    used = {s: d for s, d in names.items() if d is not None}
    unexpected = sorted(s for s, d in used.items() if d not in params)
    if unexpected:
        raise LoadError(f"{len(unexpected)} checkpoint tensors have no model parameter: {unexpected[:20]}")
    missing = sorted(set(params) - set(used.values()))
    if missing:
        raise LoadError(f"{len(missing)} video-expert parameters have no checkpoint tensor: {missing[:20]}")
    shards = sorted({index[s] for s in used})
    for sh in shards:
        if not (wan_dir / sh).exists():
            raise LoadError(f"shard {sh} is needed for the kept blocks but is not in {wan_dir}")
    patch = tuple(video.patch_size)
    entries = {}
    for sh in shards:
        t0 = time.time()
        with safe_open(str(wan_dir / sh), framework="pt", device="cpu") as f:
            in_file = set(f.keys())
            for s in sorted(s for s in used if index[s] == sh):
                if s not in in_file:
                    raise LoadError(f"{s} is listed in the index for {sh} but is not in the file")
                src = f.get_tensor(s)
                d = used[s]
                p = params[d]
                # Fast-WAM's loader casts every tensor to the requested dtype on read (io.py:131-135); fp32 -> fp32
                # here, so this is an exact copy
                src_c = src.to(device=p.device, dtype=p.dtype)
                e = {"source": s, "shape": list(p.shape), "source_shape": list(src.shape),
                     "source_dtype": str(src.dtype).replace("torch.", ""), "dtype": str(p.dtype).replace("torch.", "")}
                if tuple(p.shape) == tuple(src.shape):
                    p.copy_(src_c)
                    e.update(tag="loaded")
                elif d in WIDENED:
                    lv, xv, shape = _widened_views(p, d, src.shape, n_vae, patch)
                    xv.zero_()
                    lv.copy_(src_c.view(shape))
                    e.update(tag="partly loaded", loaded_elements=src.numel(), new_elements=p.numel() - src.numel(),
                             init=INIT_NOTE["partly loaded"])
                else:
                    raise LoadError(f"shape mismatch: checkpoint {s} {tuple(src.shape)} vs model {d} {tuple(p.shape)}")
                entries["video_expert." + d] = e
                del src, src_c
        log(f"[load] read {sh} in {time.time() - t0:.1f}s")
    # independent check: re-read every used tensor from its file and compare with the parameter as loaded
    t0 = time.time()
    verify_against_file(model, wan_dir, entries, n_vae)
    log(f"[load] every loaded tensor re-read from its file and compared (max |diff| 0) in {time.time() - t0:.1f}s")
    for n, p in model.named_parameters():
        if n in entries:
            continue
        if not n.startswith(EXPECTED_NEW):
            raise LoadError(f"parameter {n} is neither loaded from Wan nor an expected new part {EXPECTED_NEW}")
        entries[n] = {"tag": "new", "shape": list(p.shape), "dtype": str(p.dtype).replace("torch.", ""),
                      "init": INIT_NOTE["new"]}
    skipped = [{"source": s, "tag": "skipped", "reason": f"block {s.split('.')[1]} not kept"}
               for s, d in sorted(names.items()) if d is None]
    plist = dict(model.named_parameters())
    counts = {t: {"tensors": 0, "elements": 0} for t in ("loaded", "partly loaded", "new")}
    for n, e in entries.items():
        counts[e["tag"]]["tensors"] += 1
        counts[e["tag"]]["elements"] += plist[n].numel()
    pl = [e for e in entries.values() if e["tag"] == "partly loaded"]
    counts["partly loaded"]["loaded_elements"] = sum(e["loaded_elements"] for e in pl)
    counts["partly loaded"]["new_elements"] = sum(e["new_elements"] for e in pl)
    counts["skipped"] = {"tensors": len(skipped)}
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"wan_dir": str(wan_dir), "model_id": WAN_ID, "shards_read": shards,
            "shards_not_read": sorted(set(index.values()) - set(shards)), "keep": keep,
            "n_checkpoint_tensors": len(index), "counts": counts, "total_params": total,
            "trainable_params": trainable, "all_loaded_diffs_zero": True, "init": INIT_NOTE,
            "parameters": entries, "skipped": skipped}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_data(feats, config, t5=None, suites=None):
    feats = Path(feats)
    suites = suites or sorted(p.stem for p in (feats / "meta").glob("*.npz"))
    data = P.Data(feats, suites, P.config_sources(config), Path(t5) if t5 else feats / "t5")
    return data, suites


def read_all(data):
    """Every episode of the slice in RAM, as the Loader's reader threads cache them. Returns (cache, seconds)."""
    t = time.time()
    cache = {}
    for s, e, _, _ in data.episodes:
        cache[s, e] = {src: data.load_file((s, e), src) for src in [P.VAE] + data.sources}
    return cache, time.time() - t


def host_batches(data, cache, m, n, seed):
    """n host batches of m windows from the proxy's plan (seed, 16-episode buffers), assembled before any timing.
    Returns (batches, seconds per batch)."""
    lengths = [n_ for _, _, n_, _ in data.episodes]
    epochs = math.ceil(n * m / max(1, sum(lengths) - m)) + 1
    plan = P.make_plan(lengths, epochs, m, BUFFER_EPISODES, seed)[:n]
    if len(plan) < n:
        raise ValueError(f"slice too small for {n} batches of {m}")
    out, secs = [], []
    for b in plan:
        t = time.time()
        out.append(data.assemble(b, {data.episodes[ei][:2]: cache[data.episodes[ei][:2]] for ei in np.unique(b[:, 0])}))
        secs.append(time.time() - t)
    return out, secs


# ---------------------------------------------------------------------------
# Sanity (Step 5)
# ---------------------------------------------------------------------------

def _chan_stats(x):
    """Per-channel mean and std over (B, T, H, W) of x (B, C, T, H, W)."""
    f = x.float().transpose(0, 1).reshape(x.shape[1], -1)
    return f.mean(1), f.std(1)


@torch.no_grad()
def sanity(model, hb, bt, data, seed, amp):
    """Inputs inspected and loss at start vs the predict-zero baseline on the same batch and noise draws."""
    slices = data.channel_slices()
    rep = {"inputs": {k: {"shape": list(v.shape), "dtype": str(v.dtype).replace("torch.", "")} for k, v in bt.items()}}
    lat = bt["latents"]
    for src, sl in slices.items():
        mu, sd = _chan_stats(lat[:, sl])
        rep[f"channels/{src}"] = {"n": sl.stop - sl.start, "mean": mu.tolist(), "std": sd.tolist(),
                                  "mean_range": [float(mu.min()), float(mu.max())],
                                  "std_range": [float(sd.min()), float(sd.max())]}
    for k in ("action", "proprio"):
        rep[f"{k}_range"] = [float(bt[k].min()), float(bt[k].max())]
        rep[f"{k}_abs_gt1_fraction"] = float((bt[k].abs() > 1).float().mean())
    rep["padded_action_steps"] = int(bt["action_is_pad"].sum())
    rep["padded_latent_steps"] = int(bt["latent_is_pad"].sum())
    rep["tasks"] = [data.tasks[i] for i in hb["task"]]
    dev = lat.device.type
    losses = {}
    for name in ("model", "predict_zero"):
        if name == "predict_zero":
            model._joint_denoise_core = lambda **kw: (torch.zeros_like(kw["latents_video"]),
                                                      torch.zeros_like(kw["latents_action"]))
        try:
            torch.manual_seed(seed + 1)           # same noise and timesteps for both
            with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=amp):
                loss, parts = P.training_loss(model, bt, slices)
        finally:
            model.__dict__.pop("_joint_denoise_core", None)
        losses[name] = {"total": float(loss), **{k: float(v) for k, v in parts.items()}}
    rep["loss_at_start"] = losses
    rep["loss_parts_note"] = (f"'{P.VAE}' = video loss on the VAE channels; each source name = video loss on that "
                              f"source's channels; 'action' = action loss; predict_zero uses the same batch and draws")
    if not all(math.isfinite(v) for v in losses["model"].values()):
        raise SanityError(f"non-finite loss at start: {losses['model']}")
    return rep


# ---------------------------------------------------------------------------
# Measurement (Step 6)
# ---------------------------------------------------------------------------

def classify(e):
    """ok / oom / error for an exception (None = ok). Only torch.cuda.OutOfMemoryError counts as oom."""
    if e is None:
        return {"outcome": "ok"}
    out = {"outcome": "oom" if isinstance(e, torch.cuda.OutOfMemoryError) else "error",
           "error_type": type(e).__name__, "error_message": str(e)[:4000]}
    if out["outcome"] == "error":
        out["traceback"] = "".join(traceback.format_exception(e))[-8000:]
    return out


def m_star(rows, total_mem, global_batch=GLOBAL_BATCH):
    """Largest power of two m whose sweep row is ok, with the larger of its micro-step peak max_memory_reserved and its
    own full-optimizer-step peak (full_step_peak_reserved_bytes) <= 0.9 x total_mem (PLAN Step 6; the full-step peak
    added after the PR #31 review), and that divides the global batch. total_mem None (no CUDA, CPU smoke test only):
    largest ok m."""
    ok = [r for r in rows if r.get("outcome") == "ok" and r["m"] & (r["m"] - 1) == 0 and global_batch % r["m"] == 0]
    if total_mem is not None:
        ok = [r for r in ok if r.get("peak_reserved_bytes") is not None
              and max(r["peak_reserved_bytes"], r.get("full_step_peak_reserved_bytes") or 0)
              <= FIT_FRACTION * total_mem]
    return max((r["m"] for r in ok), default=None)


def needs_retry(opt_row, total_mem):
    """Whether the global-batch run at m* is repeated once at m*/2: it ended in oom, or it was ok but its peak
    max_memory_reserved is above 0.9 x total_mem (so m* does not fit and would leave no t_step)."""
    if opt_row.get("outcome") == "oom":
        return True
    pk = opt_row.get("peak_reserved_bytes")
    return (opt_row.get("outcome") == "ok" and total_mem is not None and pk is not None
            and pk > FIT_FRACTION * total_mem)


def fit_summary(rows, opt_rows, total_mem, mstar):
    """Fit list for the measured card (PLAN "Decision rule", with the PR #31 review's fixes).
    The peak at m is the largest of: the sweep's micro-step peak, the full optimizer step that every sweep process runs
    at m (full_step_peak_reserved_bytes), and the full-optimizer-step run at global batch if one ran at m. m fits only
    if that peak is <= 0.9 x M and no full-optimizer-step run at m ended in oom (so an oom at m* means m* does not fit,
    and the m*/2 retry decides for m*/2). t_step is reported only from an ok full-optimizer-step run at an m that fits;
    otherwise it is None and flagged. The linear fit uses sweep micro-step peaks only; the optimizer update's extra
    memory (full-step peak minus sweep peak at the same m) is a separate constant to add on top. Both are an
    extrapolation basis for cards not measured, not a measurement."""
    if total_mem is None:
        return {"note": "no CUDA memory figures"}
    limit = FIT_FRACTION * total_mem
    sweep = {r["m"]: r for r in rows if r.get("outcome") == "ok" and r.get("peak_reserved_bytes") is not None}
    opt_by_m = {}
    for r in opt_rows:
        opt_by_m.setdefault(r["m"], []).append(r)
    peaks, fits, why = {}, [], {}
    extra_sweep, extra_opt = {}, {}
    for m, r in sorted(sweep.items()):
        cand = {"sweep_micro_steps": r["peak_reserved_bytes"]}
        if r.get("full_step_peak_reserved_bytes") is not None:
            cand["sweep_full_step"] = r["full_step_peak_reserved_bytes"]
            extra_sweep[m] = r["full_step_peak_reserved_bytes"] - r["peak_reserved_bytes"]
        oom_at_m = False
        for o in opt_by_m.get(m, []):
            if o.get("outcome") == "ok" and o.get("peak_reserved_bytes") is not None:
                cand["global_batch_steps"] = max(cand.get("global_batch_steps", 0), o["peak_reserved_bytes"])
                extra_opt[m] = o["peak_reserved_bytes"] - r["peak_reserved_bytes"]
            elif o.get("outcome") == "oom":
                oom_at_m = True
        peaks[m] = {"peak_reserved_bytes": max(cand.values()), "from": cand}
        if oom_at_m:
            why[m] = "full optimizer steps at global batch ran out of memory at this m"
        elif peaks[m]["peak_reserved_bytes"] > limit:
            why[m] = "peak above 0.9 x total memory"
        else:
            fits.append(m)
    out = {"total_memory_bytes": total_mem, "limit_bytes": limit, "m_star": mstar, "peak_reserved_by_m": peaks,
           "does_not_fit": why, "largest_m_that_fits": max(fits, default=None), "fits_at_m1": bool(1 in fits)}
    timed = [o for m in fits for o in opt_by_m.get(m, []) if o.get("outcome") == "ok"]
    if timed:
        best = max(timed, key=lambda o: o["m"])
        out["t_step"] = {"m": best["m"], "sec_per_opt_step": best["sec_per_opt_step"]["mean"],
                         "global_batch": best.get("global_batch")}
    else:
        out["t_step"] = None
        out["t_step_flag"] = ("no full-optimizer-step time was measured at an m that fits; runs measured: "
                              + json.dumps({o["m"]: o.get("outcome") for o in opt_rows}))
    if len(sweep) >= 2:
        ms = sorted(sweep)
        slope, icpt = np.polyfit(ms, [sweep[m]["peak_reserved_bytes"] for m in ms], 1)
        out["linear_fit_sweep_peak_vs_m"] = {"bytes_per_sample": float(slope), "intercept_bytes": float(icpt),
                                             "label": "sweep micro-step peaks only; extrapolation basis for cards "
                                                      "not measured, not a measurement"}
    allx = list(extra_sweep.values()) + list(extra_opt.values())
    out["optimizer_update_extra_bytes"] = {
        "constant": max(0, max(allx)) if allx else None,
        "by_m_sweep_full_step": extra_sweep, "by_m_global_batch_steps": extra_opt,
        "label": "full-step peak minus sweep micro-step peak at the same m; the constant (largest seen) is added on "
                 "top of the linear fit when extrapolating, so it is an upper bound on the update's extra memory, "
                 "and an extrapolated fit using it is on the safe side"}
    return out


def fit_per_card(rows, opt_rows):
    """Two-card split: the fit rule of fit_summary applied to EACH card. At each m, a card's peak is the largest of its
    sweep micro-step peak, its sweep full-step peak and its peak in any ok global-batch run at m; it is compared with
    FIT_FRACTION x that card's own torch total (split_cards in the rows, read in the run). m fits only if every card is
    under its line and no global-batch run at m ended in oom."""
    totals = None
    for r in list(rows) + list(opt_rows):
        cards = r.get("split_cards")
        if cards and all("total_memory_bytes" in c for c in cards):
            totals = [c["total_memory_bytes"] for c in cards]
            break
    if totals is None:
        return {"note": "no CUDA memory figures per card"}
    lines = [FIT_FRACTION * x for x in totals]
    by_m = {}
    for r in rows:
        if r.get("outcome") == "ok" and r.get("peak_reserved_bytes_by_device") is not None:
            by_m.setdefault(r["m"], []).append(r["peak_reserved_bytes_by_device"])
            if r.get("full_step_peak_reserved_bytes_by_device") is not None:
                by_m[r["m"]].append(r["full_step_peak_reserved_bytes_by_device"])
    oom = {o["m"] for o in opt_rows if o.get("outcome") == "oom"}
    for o in opt_rows:
        if o.get("outcome") == "ok" and o.get("peak_reserved_bytes_by_device") is not None and o["m"] in by_m:
            by_m[o["m"]].append(o["peak_reserved_bytes_by_device"])
    out, fits = {}, []
    for m, cands in sorted(by_m.items()):
        peak = [max(c[i] for c in cands) for i in range(len(totals))]
        above = [p > ln for p, ln in zip(peak, lines)]
        ok = not any(above) and m not in oom
        out[m] = {"peak_reserved_bytes": peak, "line_bytes": lines, "margin_bytes": [ln - p for p, ln in zip(peak, lines)],
                  "above_line": above, "global_batch_oom": m in oom, "fits": ok}
        if ok:
            fits.append(m)
    return {"total_memory_bytes": totals, "fit_fraction": FIT_FRACTION, "by_m": out,
            "largest_m_that_fits": max(fits, default=None)}


def _sync(device, split=None):
    if split is not None:
        return TCS.synchronize(split)
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def _reset_peaks(device, split=None):
    if split is not None:
        return TCS.reset_peaks(split, empty_cache=True)
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _mem(device, split=None):
    if split is not None:
        a, r = TCS.peaks(split, "allocated"), TCS.peaks(split, "reserved")
        return {"peak_allocated_bytes": TCS.larger(a), "peak_reserved_bytes": TCS.larger(r),
                "peak_allocated_bytes_by_device": a, "peak_reserved_bytes_by_device": r}
    if torch.device(device).type != "cuda":
        return {"peak_allocated_bytes": None, "peak_reserved_bytes": None}
    return {"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved()}


def nvidia_smi(fields="memory.used,driver_version"):
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30)
        return [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")] if r.returncode == 0 else None
    except Exception:
        return None


def nvidia_smi_all(field="memory.used"):
    """One float per GPU that nvidia-smi lists (its order), or None."""
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30)
        return [float(x.strip()) for x in r.stdout.strip().splitlines()] if r.returncode == 0 else None
    except Exception:
        return None


def device_info(device, split=None):
    info = {"device": str(device), "torch": torch.__version__, "cuda": torch.version.cuda,
            "fastwam_commit": FASTWAM_COMMIT, "repo_commit": git_commit()}
    if torch.device(device).type == "cuda":
        pr = torch.cuda.get_device_properties(0)
        smi = nvidia_smi("driver_version")
        info.update(card=pr.name, total_memory_bytes=pr.total_memory, driver=smi[0] if smi else None)
    if split is not None:
        cards = [{"device": str(d), **({"card": torch.cuda.get_device_properties(d).name,
                                        "total_memory_bytes": torch.cuda.get_device_properties(d).total_memory}
                                       if d.type == "cuda" else {})} for d in TCS.devices(split)]
        info.update(split={"layer": split.layer, "devices": [str(d) for d in TCS.devices(split)]}, split_cards=cards)
        if all("total_memory_bytes" in c for c in cards):
            info["total_memory_bytes"] = min(c["total_memory_bytes"] for c in cards)
    return info


def split_of_args(args, cards=True):
    """The Split of --split-devices / --split-layer, or None (option off). Raises ValueError on bad values. cards=True
    (the child processes) also runs TCS.check_cards (both cards visible, same name, copy check); the launcher's parent
    process passes False and touches no CUDA state."""
    if args.split_devices is None and args.split_layer is None:
        return None
    split = TCS.parse(args.split_devices, args.split_layer, len(parse_keep(args.keep)))
    TCS.check_device(args.device, split)
    if cards:
        TCS.check_cards(split)
    return split


def make_opt(model):
    return torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.01)


def micro_step(model, hb, data, device, amp, scale=1.0):
    """Forward and backward on one micro-batch; gradients accumulate. Returns the loss tensor."""
    bt = P.to_device(hb, data, device)
    with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp):
        loss, _ = P.training_loss(model, bt, data.channel_slices())
    (loss * scale).backward()
    return loss.detach()


def opt_update(model, opt):
    if TCS.split_of(model) is None:
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    else:
        gn = TCS.clip_grad_norm_(model, 1.0)
    opt.step()
    return gn


def state_path(state_dir, config):
    return Path(state_dir) / f"state-{config}.pt"


def save_state(path, model, opt):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "opt": opt.state_dict()}, tmp)
    tmp.replace(path)


def plan_batches(data, m, n, seed):
    """The first n host-batch plans (index arrays) of host_batches' plan, without assembling them: same epochs rule, same
    make_plan call (seed, 16-episode buffers). For the 'longrun' mode, which assembles one optimizer step at a time."""
    lengths = [n_ for _, _, n_, _ in data.episodes]
    epochs = math.ceil(n * m / max(1, sum(lengths) - m)) + 1
    plan = P.make_plan(lengths, epochs, m, BUFFER_EPISODES, seed)[:n]
    if len(plan) < n:
        raise ValueError(f"slice too small for {n} batches of {m}")
    return plan


def every_ok_ms(rows, global_batch, min_m):
    """--optstep-every-ok: every swept m with an ok row that divides the global batch and is >= min_m, largest first."""
    return sorted({r["m"] for r in rows if r.get("outcome") == "ok" and global_batch % r["m"] == 0 and r["m"] >= min_m},
                  reverse=True)


SWEEP_GATE_FROM = 8          # --sweep-stop-above-line gates only the micro-batches after this one (the m = 16 probe)


def above_line(row, total_mem):
    """--sweep-stop-above-line: an ok sweep row whose larger of the micro-step and full-step peak is above 0.9 x total."""
    if total_mem is None or row.get("outcome") != "ok" or row.get("peak_reserved_bytes") is None:
        return False
    return max(row["peak_reserved_bytes"], row.get("full_step_peak_reserved_bytes") or 0) > FIT_FRACTION * total_mem


def stop_sweep_after(row, total_mem):
    """--sweep-stop-above-line: stop after this row only if its m is >= SWEEP_GATE_FROM (8) and it is above the line, so
    1, 2, 4 and 8 always run and only the probe above 8 is gated."""
    return row.get("m", 0) >= SWEEP_GATE_FROM and above_line(row, total_mem)


def long_run_m(fit, opt_rows, total_mem):
    """The m of the 'longrun' process: the largest m that fits (CUDA), or the largest m with an ok optimizer-step row
    (CPU, no memory figures). None if there is none."""
    if total_mem is not None:
        return fit.get("largest_m_that_fits")
    return max((o["m"] for o in opt_rows if o.get("outcome") == "ok"), default=None)


def slice_frames(feats, suites):
    """Frame counts of the slice from its meta files: per suite (episodes, frames) and in all."""
    per = {}
    for s in suites:
        m = np.load(Path(feats) / "meta" / f"{s}.npz")
        per[s] = {"episodes": int(len(m["lengths"])), "frames": int(m["lengths"].sum())}
    return {"per_suite": per, "episodes": sum(v["episodes"] for v in per.values()),
            "frames": sum(v["frames"] for v in per.values())}


def extras(res, out, config, feats, suites, smi_total_mib):
    """--report-extras: parameter count (load report), the two 0.9 lines, the slice's frame counts."""
    ld = Path(out) / f"load-{config}.json"
    load = json.loads(ld.read_text()) if ld.exists() else {}
    total = res.get("total_memory_bytes")
    smi_bytes = smi_total_mib * 2**20 if smi_total_mib is not None else None
    lr = res.get("long_run") or {}
    return {"params": {"total": load.get("total_params"), "trainable": load.get("trainable_params"),
                       "from": str(ld) if load else "load report missing"},
            "line": {"fit_fraction": FIT_FRACTION, "torch_total_bytes": total,
                     "torch_line_bytes": FIT_FRACTION * total if total is not None else None,
                     "nvidia_smi_total_mib": smi_total_mib, "nvidia_smi_total_bytes": smi_bytes,
                     "nvidia_smi_line_bytes": FIT_FRACTION * smi_bytes if smi_bytes is not None else None,
                     "verdict_uses": "torch_line_bytes (the total torch reports in the run); nvidia-smi's beside it"},
            "long_run_peak_above_torch_line": (lr["peak_reserved_bytes"] > FIT_FRACTION * total
                                               if total is not None and lr.get("peak_reserved_bytes") is not None
                                               else None),
            "slice": slice_frames(feats, suites)}


def write_checkpoints(ckpt_dir, model, opt, step, args, in_dim, keep, sources, keep_files=False):
    """Measurement 3: the checkpoint as pretrained_train.save writes it (proxy_wam.save_ckpt with the trainer's extra
    keys) and model.pt as pretrained_train.main writes it, each timed; sizes from disk; then both deleted unless
    keep_files. Returns the report."""
    d = Path(ckpt_dir)
    d.mkdir(parents=True, exist_ok=True)
    ck, mp = d / f"ckpt-{args.config}.pt", d / f"model-{args.config}.pt"
    for p in (ck, mp):
        if p.exists():
            raise FileExistsError(f"{p} exists; use a new --ckpt-dir")
    import shutil
    rep = {"dir": str(d), "disk_free_before_bytes": shutil.disk_usage(d).free}
    model_kw = {**model_kw_of(args), "layers": len(keep)}
    identity = {"sizing_check": True, "config": args.config, "keep": keep, "keep_tag": args.keep_tag,
                "global_batch": args.global_batch, "seed": args.seed, "model_kw": model_kw}
    t = time.time()
    P.save_ckpt(ck, model, opt, step, micro_batch=args.m, global_batch=args.global_batch, seed=args.seed,
                micro_batch_history=[{"step": 0, "micro_batch": args.m}], run_identity=identity)
    rep["ckpt_write_s"] = time.time() - t
    rep["ckpt_bytes"] = ck.stat().st_size
    cfg = {"in_dim": in_dim, "sources": sources, "model_kw": model_kw, "config": args.config,
           "note": "sizing check: the trainer's model.pt layout ({'model', 'config'}); config is a short stand-in "
                   "for the trainer's (a few KB at most of the file)"}
    t = time.time()
    tmp = d / f"model-{args.config}.pt.tmp"
    with open(tmp, "wb") as f:      # as pretrained_train.main: opened first, flushed and fsync'ed, then renamed
        torch.save({"model": model.state_dict(), "config": cfg}, tmp)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(mp)
    rep["model_write_s"] = time.time() - t
    rep["model_bytes"] = mp.stat().st_size
    st = torch.load(ck, map_location="cpu", mmap=True, weights_only=False)
    o = st["opt"]["state"]
    rep["ckpt_keys"] = sorted(st)
    rep["adamw_moments"] = {"params_with_state": len(o),
                            "exp_avg": sum(1 for v in o.values() if "exp_avg" in v),
                            "exp_avg_sq": sum(1 for v in o.values() if "exp_avg_sq" in v),
                            "params": len(list(model.parameters()))}
    del st, o
    if not keep_files:
        ck.unlink()
        mp.unlink()
    rep["kept"] = bool(keep_files)
    rep["writes_per_run_note"] = ("pretrained_train.py writes ckpt.pt every --ckpt-every optimizer steps "
                                  "(pretrained_train.n_writes); model.pt once at the end")
    return rep


def _child_longrun(args, row, phases, log):
    """Measurement 6 (and 3 with --ckpt-dir): 1 warm-up + args.long_steps timed optimizer steps of the global batch at
    m from the saved state, the peak reserved read after every step. Each step's micro-batches are assembled just
    before it, outside the timed window; the step is the same code as the 'optstep' mode's."""
    dev, keep, out = args.device, parse_keep(args.keep), Path(args.out)
    amp = torch.device(dev).type == "cuda"
    split = split_of_args(args)
    t = time.time()
    data, suites = load_data(args.feats, args.config, args.t5, args.suites.split(",") if args.suites else None)
    data.context_dev = data.context.to(dev)
    cache, read_s = read_all(data)
    row.update(suites=suites, n_episodes=len(data.episodes), in_dim=data.in_dim, dims=data.dims,
               encoder=None if args.config == "none" else args.config, amp_bf16=amp, disk_read_s=read_s)
    m = args.m
    k = args.global_batch // m
    if k * m != args.global_batch:
        raise ValueError(f"m {m} does not divide the global batch {args.global_batch}")
    if not args.long_steps or args.long_steps < 1:
        raise ValueError("longrun needs --long-steps >= 1")
    n_steps = OPT_WARMUP + args.long_steps
    plan = plan_batches(data, m, n_steps * k, args.seed)
    row["accumulation"] = k
    phases["data"] = time.time() - t
    if args.attn_probe and not args.record_dir:
        raise ValueError("--attn-probe needs --record-dir (it is written into the record and the row)")
    if args.record_dir:
        import step_records
        if not state_path(args.state_dir, args.config).exists():
            raise FileNotFoundError(f"saved state {state_path(args.state_dir, args.config)} missing; --record-dir "
                                    f"needs an existing state file (nothing recorded)")
        rec_dir = Path(args.record_dir) / f"{args.config}-longrun-m{m}"
        recorder = step_records.Recorder(rec_dir, {
            "layout": "split" if split is not None else "one card", "device": str(dev),
            "split": {"layer": split.layer, "devices": [str(d) for d in TCS.devices(split)]} if split else None,
            "cards": row.get("split_cards") or row.get("card"), "config": args.config, "m": m, "accumulation": k,
            "seed": args.seed, "global_batch": args.global_batch, "keep": keep, "steps_planned": n_steps,
            "draws": "pretrained_train.draw_step(seed, step) for the global batch, on the host",
            "step": "pretrained_train.forward_backward (micro-batches of m, each scaled by its share), then the clip "
                    "and AdamW of opt_update, lr from the loaded optimizer state",
            "repo_commit": git_commit(), "fastwam_commit": FASTWAM_COMMIT,
            "state_file": str(state_path(args.state_dir, args.config)),
            "state_file_bytes": state_path(args.state_dir, args.config).stat().st_size})
        if getattr(args, "det_settings", None) is not None:
            recorder.rec["meta"]["deterministic"] = args.det_settings
        row["record_dir"] = str(rec_dir)
    attn = AttentionProbe() if args.attn_probe else None

    t = time.time()
    model = build(data.in_dim, dev, len(keep), model_kw_of(args), args.seed)
    model.train()
    if split is not None:
        TCS.apply(model, split)
    opt = make_opt(model)
    phases["build"] = time.time() - t
    sp = state_path(args.state_dir, args.config)
    t = time.time()
    if not sp.exists():
        raise FileNotFoundError(f"saved state {sp} missing (the first process did not finish)")
    load_state(sp, model, opt)
    phases["load_state"] = time.time() - t
    if args.record_dir:
        recorder.start(model)
    _reset_peaks(dev, split)

    t = time.time()
    steps, losses, peaks, asm = [], [], [], []
    peaks_by_device = []
    budget = args.long_budget_s or 0
    stopped_by_budget = False
    for s in range(n_steps):
        ta = time.time()
        hbs = [data.assemble(b, {data.episodes[ei][:2]: cache[data.episodes[ei][:2]] for ei in np.unique(b[:, 0])})
               for b in plan[s * k:(s + 1) * k]]
        asm.append(time.time() - ta)
        rin = _record_inputs(model, hbs, data, args.seed, s) if args.record_dir else None
        probe = TCS.PlacementProbe(model) if split is not None and s == 0 else None
        _sync(dev, split)
        t1 = time.perf_counter()
        if not args.record_dir:
            opt.zero_grad(set_to_none=True)
            ls = [micro_step(model, hb, data, dev, amp, scale=1.0 / k) for hb in hbs]
            opt_update(model, opt)
        else:
            ls = _record_step(recorder, model, opt, rin, data, s, m, dev, attn if s == 0 else None)
        _sync(dev, split)
        if probe is not None:
            row.update(placement=probe.report(k), **TCS.params_per_card(model))
        if attn is not None and s == 0:
            row["attention_backend"] = recorder.rec["meta"]["attention_backend"] = attn.report()
        steps.append(time.perf_counter() - t1)
        losses.append(float(torch.stack(ls).mean()))
        peaks.append(_mem(dev, split)["peak_reserved_bytes"])
        if split is not None:
            peaks_by_device.append(_mem(dev, split)["peak_reserved_bytes_by_device"])
        del hbs, ls
        if s == 0 or (s + 1) % 10 == 0:
            log(f"[longrun] step {s + 1}/{n_steps}: {steps[-1]:.3f} s, loss {losses[-1]:.4f}"
                + (f", peak reserved so far {peaks[-1] / 1e9:.2f} GB" if peaks[-1] is not None else ""))
        if budget and s >= OPT_WARMUP and s + 1 < n_steps and (time.time() - t) + steps[-1] > budget:
            stopped_by_budget = True
            log(f"[longrun] --long-budget-s {budget}: stopping after {s + 1 - OPT_WARMUP} timed steps "
                f"({time.time() - t:.0f} s used, last step {steps[-1]:.1f} s)")
            break
    phases["measure"] = time.time() - t
    del cache
    if args.record_dir:
        t = time.time()
        start = torch.load(sp, map_location="cpu", mmap=True, weights_only=True)["model"]
        recorder.finish(model, start)
        del start
        phases["record_finish"] = time.time() - t
        log(f"[record] {len(recorder.rec['steps'])} steps recorded in {rec_dir}")
    if not all(math.isfinite(x) for x in losses):
        raise SanityError(f"non-finite loss in optimizer steps: {losses}")
    timed = steps[OPT_WARMUP:]
    row.update(sec_per_opt_step={"timed": timed, "mean": float(np.mean(timed)), "median": float(np.median(timed)),
                                 "min": float(min(timed)), "max": float(max(timed)), "warmup": steps[:OPT_WARMUP]},
               global_batch=args.global_batch, long_steps=args.long_steps, long_steps_run=len(steps) - OPT_WARMUP,
               long_budget_s=budget or None, stopped_by_budget=stopped_by_budget, losses=losses,
               peak_reserved_after_each_step=peaks,
               reserved_after_last_step_bytes=torch.cuda.memory_reserved() if amp else None,
               host_assembly_s_per_step={"median": float(np.median(asm)), "max": float(np.max(asm)), "n": len(asm)},
               timing_note="each optimizer step includes the host->device copies of its micro-batches, backward, grad "
                           "clipping and the AdamW update; its micro-batches are assembled before it, outside the timed "
                           "window; peaks since the state load (cumulative), read after every step",
               **_mem(dev, split))
    smi = nvidia_smi("memory.used") if amp else None
    row["nvidia_smi_used_mib"] = float(smi[0]) if smi else None
    if split is not None:
        rsv = TCS.current(split, "reserved")
        row.update(peak_reserved_after_each_step_by_device=peaks_by_device, reserved_after_last_step_bytes=TCS.larger(rsv),
                   reserved_after_last_step_bytes_by_device=rsv,
                   nvidia_smi_used_mib_by_gpu=nvidia_smi_all("memory.used") if amp else None)
    if args.ckpt_dir:
        t = time.time()
        row["checkpoint"] = write_checkpoints(args.ckpt_dir, model, opt, len(steps), args, data.in_dim, keep,
                                              [P.VAE] + data.sources, keep_files=args.keep_ckpt)
        phases["checkpoint"] = time.time() - t
        log(f"[ckpt] state {row['checkpoint']['ckpt_bytes'] / 1e9:.2f} GB in {row['checkpoint']['ckpt_write_s']:.1f} s, "
            f"model.pt {row['checkpoint']['model_bytes'] / 1e9:.2f} GB in {row['checkpoint']['model_write_s']:.1f} s")


def _record_inputs(model, hbs, data, seed, s):
    """--record-dir, before the step's timed window (with the host assembly): the global batch of step s, its draws
    (pretrained_train.draw_step from (seed, step), on the host) and the sha256 of both."""
    import pretrained_train as T
    import step_records
    hb = {key: np.concatenate([b[key] for b in hbs]) for key in hbs[0]}
    draws = T.draw_step(model, seed, s, len(hb["task"]), T.lat_shape_of(data))
    return hb, draws, step_records.batch_hash(hb), step_records.tensors_hash(draws)


def _record_step(recorder, model, opt, rin, data, s, m, dev, attn=None):
    """--record-dir: one optimizer step of the global batch as pretrained_train.optimizer_step runs it (forward_backward
    over micro-batches of m, the clip of opt_update, AdamW), recording the loss and its parts and the pre-clip gradient
    norm, and on step 0 every gradient after the backward. Step 0 is the warm-up step (OPT_WARMUP), which the timed
    statistics leave out, so the gradient write is never in a timed step. attn (--attn-probe, step 0 only): an
    AttentionProbe that watches the first micro-batch. Returns [loss tensor]."""
    import pretrained_train as T
    hb, draws, batch_sha, draws_sha = rin
    opt.zero_grad(set_to_none=True)
    loss, parts = T.forward_backward(model, hb, data, draws, m, dev, probe=attn)
    if s == 0:
        recorder.grads(model)
    gn = float(opt_update(model, opt))
    recorder.step(s + 1, loss, parts, gn, batch_sha, draws_sha)
    return [torch.tensor(loss)]


def load_state(path, model, opt):
    st = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(st["model"])
    opt.load_state_dict(st["opt"])
    del st


def _write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


def model_kw_of(args):
    return {"hidden": args.hidden, "action_hidden": args.action_hidden, "heads": args.heads,
            "head_dim": args.head_dim}


def _child(args, row, phases, log):
    """One process: a sweep point (mode sweep) or the full optimizer steps (mode optstep). Fills row and phases."""
    dev, keep, out = args.device, parse_keep(args.keep), Path(args.out)
    amp = torch.device(dev).type == "cuda"
    split = split_of_args(args)
    t = time.time()
    data, suites = load_data(args.feats, args.config, args.t5, args.suites.split(",") if args.suites else None)
    data.context_dev = data.context.to(dev)
    cache, read_s = read_all(data)
    row.update(suites=suites, n_episodes=len(data.episodes), in_dim=data.in_dim, dims=data.dims,
               encoder=None if args.config == "none" else args.config, amp_bf16=amp, disk_read_s=read_s)
    m = args.m
    if args.mode == "sweep":
        n = 1 + WARMUP + TIMED
    else:
        k = args.global_batch // m
        if k * m != args.global_batch:
            raise ValueError(f"m {m} does not divide the global batch {args.global_batch}")
        n = (OPT_WARMUP + OPT_TIMED) * k
        row["accumulation"] = k
    hbs, asm = host_batches(data, cache, m, n, args.seed)
    sanity_hb = host_batches(data, cache, args.sanity_batch, 1, args.seed)[0][0] if args.from_wan else None
    del cache
    row["host_assembly_s_per_batch"] = {"median": float(np.median(asm)), "max": float(np.max(asm)), "n": len(asm)}
    phases["data"] = time.time() - t

    t = time.time()
    model = build(data.in_dim, dev, len(keep), model_kw_of(args), args.seed)
    model.train()
    if split is not None:
        TCS.apply(model, split)
    opt = make_opt(model)
    phases["build"] = time.time() - t
    sp = state_path(args.state_dir, args.config)
    t = time.time()
    if args.from_wan:
        rep = load_wan(model, args.wan_dir, keep, log=log)
        rep.update(config=args.config, keep_tag=args.keep_tag, seed=args.seed, **device_info(dev, split))
        _write_json(out / f"load-{args.config}.json", rep)
        phases["load_wan"] = time.time() - t
        log(f"[load] {rep['counts']}")
        t = time.time()
        srep = sanity(model, sanity_hb, P.to_device(sanity_hb, data, dev), data, args.seed, amp)
        srep.update(config=args.config, keep=keep, keep_tag=args.keep_tag, seed=args.seed,
                    batch_size=args.sanity_batch)
        _write_json(out / f"sanity-{args.config}.json", srep)
        log(f"[sanity] loss at start {srep['loss_at_start']}")
        phases["sanity"] = time.time() - t
    else:
        if not sp.exists():
            raise FileNotFoundError(f"saved state {sp} missing (the first process did not finish)")
        load_state(sp, model, opt)
        phases["load_state"] = time.time() - t
    _reset_peaks(dev, split)

    if args.mode == "sweep":
        # one full optimizer step at m: allocates gradients (and AdamW states, unless loaded)
        t = time.time()
        loss = micro_step(model, hbs[0], data, dev, amp)
        opt_update(model, opt)
        _sync(dev, split)
        row["first_step_loss"] = float(loss)
        if not math.isfinite(row["first_step_loss"]):
            raise SanityError(f"non-finite loss {row['first_step_loss']}")
        phases["first_opt_step"] = time.time() - t
        # peak of this full optimizer step at m (weights, gradients, both AdamW moments and the update's own
        # temporaries), read before the reset below; peaks were reset just before the step
        fs = _mem(dev, split)
        row["full_step_peak_reserved_bytes"] = fs["peak_reserved_bytes"]
        row["full_step_peak_allocated_bytes"] = fs["peak_allocated_bytes"]
        if split is not None:
            row["full_step_peak_reserved_bytes_by_device"] = fs["peak_reserved_bytes_by_device"]
            row["full_step_peak_allocated_bytes_by_device"] = fs["peak_allocated_bytes_by_device"]
        if args.from_wan:
            t = time.time()
            save_state(sp, model, opt)
            phases["save_state"] = time.time() - t
        opt.zero_grad(set_to_none=False)
        _reset_peaks(dev, split)
        row["static_allocated_bytes"] = torch.cuda.memory_allocated() if amp else None
        if split is not None:
            row["static_allocated_bytes_by_device"] = TCS.current(split, "allocated")
            row["static_allocated_bytes"] = TCS.larger(row["static_allocated_bytes_by_device"])
        t = time.time()
        for hb in hbs[1:1 + WARMUP]:
            micro_step(model, hb, data, dev, amp)
        _sync(dev, split)
        times = []
        for hb in hbs[1 + WARMUP:]:
            # host -> device copy outside the timed window (PLAN: step time is GPU time only)
            bt_dev = P.to_device(hb, data, dev)
            _sync(dev, split)
            t1 = time.perf_counter()
            with torch.autocast(device_type=torch.device(dev).type, dtype=torch.bfloat16, enabled=amp):
                loss, _ = P.training_loss(model, bt_dev, data.channel_slices())
            loss.backward()
            _sync(dev, split)
            times.append(time.perf_counter() - t1)
            del bt_dev, loss
        phases["measure"] = time.time() - t
        med = float(np.median(times))
        row.update(sec_per_micro_step={"median": med, "min": float(min(times)), "max": float(max(times)),
                                       "q25": float(np.percentile(times, 25)), "q75": float(np.percentile(times, 75)),
                                       "all": times},
                   sec_per_sample=med / m, warmup_micro_steps=WARMUP, timed_micro_steps=TIMED, **_mem(dev, split))
    else:
        t = time.time()
        steps, losses = [], []
        for s in range(OPT_WARMUP + OPT_TIMED):
            probe = TCS.PlacementProbe(model) if split is not None and s == 0 else None
            _sync(dev, split)
            t1 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            ls = [micro_step(model, hb, data, dev, amp, scale=1.0 / k) for hb in hbs[s * k:(s + 1) * k]]
            opt_update(model, opt)
            _sync(dev, split)
            if probe is not None:
                row.update(placement=probe.report(k), **TCS.params_per_card(model))
            steps.append(time.perf_counter() - t1)
            losses.append(float(torch.stack(ls).mean()))
        phases["measure"] = time.time() - t
        if not all(math.isfinite(x) for x in losses):
            raise SanityError(f"non-finite loss in optimizer steps: {losses}")
        timed = steps[OPT_WARMUP:]
        row.update(sec_per_opt_step={"timed": timed, "mean": float(np.mean(timed)), "warmup": steps[:OPT_WARMUP]},
                   global_batch=args.global_batch, losses=losses,
                   timing_note="each optimizer step includes the host->device copies of its micro-batches, "
                               "backward, grad clipping and the AdamW update; peaks since the state load",
                   **_mem(dev, split))
    smi = nvidia_smi("memory.used") if amp else None
    row["nvidia_smi_used_mib"] = float(smi[0]) if smi else None
    if split is not None:
        row["nvidia_smi_used_mib_by_gpu"] = nvidia_smi_all("memory.used") if amp else None


def child_main(args):
    t0 = time.time()
    log = lambda msg: print(f"[{args.mode} {args.config} m={args.m} {time.time() - t0:6.0f}s] {msg}", flush=True)
    row = {"mode": args.mode, "config": args.config, "m": args.m, "from_wan": bool(args.from_wan),
           "keep": parse_keep(args.keep), "keep_tag": args.keep_tag, "seed": args.seed, "pid": os.getpid()}
    phases, err = {}, None
    if getattr(args, "det_settings", None) is not None:
        row["deterministic"] = args.det_settings
    try:
        row.update(device_info(args.device, split_of_args(args, cards=False)))
        (_child_longrun if args.mode == "longrun" else _child)(args, row, phases, log)
    except BaseException as e:          # noqa: BLE001 - every ending is classified and written
        err = e
    row.update(classify(err))
    row["phase_seconds"] = phases
    row["wall_s"] = time.time() - t0
    _write_json(args.row_file, row)
    log(f"outcome {row['outcome']}" + (f": {row.get('error_type')}: {row.get('error_message', '')[:300]}"
                                        if err else ""))
    return 0 if err is None else (3 if row["outcome"] == "oom" else 4)


# ---------------------------------------------------------------------------
# Launcher
# ---------------------------------------------------------------------------

_current = {"proc": None, "stop": False}


def _on_term(signum, frame):
    _current["stop"] = True
    if _current["proc"] is not None and _current["proc"].poll() is None:
        _current["proc"].terminate()


def _child_cmd(args, mode, config, m, from_wan, row_file):
    cmd = [sys.executable, str(Path(__file__).resolve()), mode, "--config", config, "--m", str(m),
           "--row-file", str(row_file)]
    for k in ("feats", "t5", "suites", "wan_dir", "keep", "keep_tag", "seed", "out", "state_dir", "device",
              "hidden", "action_hidden", "heads", "head_dim", "global_batch", "sanity_batch"):
        v = getattr(args, k)
        if v is not None:
            cmd += [f"--{k.replace('_', '-')}", str(v)]
    if mode == "longrun":          # only the 'longrun' process gets these (the other command lines stay as before)
        cmd += ["--long-steps", str(args.long_steps)]
        if args.long_budget_s:
            cmd += ["--long-budget-s", str(args.long_budget_s)]
        if args.ckpt_dir:
            cmd += ["--ckpt-dir", str(args.ckpt_dir)] + (["--keep-ckpt"] if args.keep_ckpt else [])
    if args.split_devices is not None:
        cmd += ["--split-devices", str(args.split_devices), "--split-layer", str(args.split_layer)]
    if mode == "longrun" and args.record_dir:
        cmd += ["--record-dir", str(args.record_dir)]
    if args.deterministic != "off":
        cmd += ["--deterministic", args.deterministic] + (["--det-warnings", str(args.det_warnings)]
                                                          if args.det_warnings else [])
    if mode == "longrun" and args.record_dir and args.attn_probe:
        cmd += ["--attn-probe"]
    return cmd + (["--from-wan"] if from_wan else [])


def run_process(args, mode, config, m, from_wan=False):
    row_file = Path(args.out) / "rows" / f"{config}-{mode}-m{m}.json"
    if row_file.exists():
        row_file.unlink()
    t = time.time()
    print(f"=== launcher: {mode} config={config} m={m}{' (from Wan)' if from_wan else ''}", flush=True)
    proc = subprocess.Popen(_child_cmd(args, mode, config, m, from_wan, row_file))
    _current["proc"] = proc
    rc = proc.wait()
    _current["proc"] = None
    if row_file.exists():
        row = json.loads(row_file.read_text())
    else:
        row = {"mode": mode, "config": config, "m": m, "outcome": "error", "error_type": "ProcessDied",
               "error_message": f"exit code {rc} without writing a row"
                                + (" (stopped by the inner time limit)" if _current["stop"] else "")}
    row.update(returncode=rc, launcher_wall_s=time.time() - t)
    return row


def launch(args):
    split = None
    if args.split_devices is not None or args.split_layer is not None:
        try:
            split = split_of_args(args, cards=False)
        except ValueError as e:
            raise SystemExit(str(e))
    signal.signal(signal.SIGTERM, _on_term)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    ms = [int(x) for x in args.ms.split(",")]
    smi_total = None
    if args.report_extras:
        smi = nvidia_smi("memory.total")
        smi_total = float(smi[0]) if smi else None
    for config in args.configs.split(","):
        res = {"config": config, "encoder": None if config == "none" else config, "keep": parse_keep(args.keep),
               "keep_tag": args.keep_tag, "seed": args.seed, "fastwam_commit": FASTWAM_COMMIT,
               "repo_commit": git_commit(), "model_id": WAN_ID, "model_kw": {**model_kw_of(args)},
               "global_batch": args.global_batch, "sweep_ms": ms, "fit_fraction": FIT_FRACTION,
               "rows": [], "optimizer_steps": [], "started_unix": time.time()}
        if split is not None:
            res["split"] = {"layer": split.layer, "devices": [str(d) for d in TCS.devices(split)]}
        path = out / f"measure-{config}.json"
        # Never overwrite results (_standards/03): refuse an existing file
        if path.exists():
            raise FileExistsError(f"{path} exists; use a new --out")

        def write():
            for r in res["rows"] + res["optimizer_steps"]:
                for k in ("card", "total_memory_bytes", "driver", "cuda", "torch", "device"):
                    if r.get(k) is not None and res.get(k) is None:
                        res[k] = r[k]
            res["elapsed_s"] = time.time() - res["started_unix"]
            _write_json(path, res)

        for i, m in enumerate(ms):
            if _current["stop"]:
                break
            row = run_process(args, "sweep", config, m, from_wan=(i == 0))
            res["rows"].append(row)
            write()
            if row["outcome"] != "ok":
                res["sweep_stopped"] = {"m": m, "outcome": row["outcome"],
                                        "meaning": "does not fit" if row["outcome"] == "oom" else "error, not a memory limit"}
                write()
                break
            if args.sweep_stop_above_line and stop_sweep_after(row, row.get("total_memory_bytes")):
                res["sweep_stopped"] = {"m": m, "outcome": "ok", "meaning": f"peak above 0.9 x total memory at m >= "
                                        f"{SWEEP_GATE_FROM}; larger micro-batches not run (--sweep-stop-above-line)"}
                write()
                break
        total = res.get("total_memory_bytes")
        mstar = m_star(res["rows"], total, args.global_batch)
        res["m_star"] = mstar
        res["m_star_rule"] = (f"largest power of two m with an ok sweep row whose larger of the micro-step peak and "
                              f"the full-optimizer-step peak (max_memory_reserved) is <= {FIT_FRACTION} x total "
                              f"memory; the global-batch run is retried once at m*/2 on oom or a peak above that"
                              if total is not None else
                              "no CUDA memory figures (CPU smoke test): largest ok m")
        write()
        first_ok = bool(res["rows"]) and res["rows"][0]["outcome"] == "ok"
        if args.optstep_every_ok:
            res["optstep_rule"] = (f"--optstep-every-ok: global-batch optimizer steps at every swept m that ended ok, "
                                   f"divides {args.global_batch} and is >= {args.optstep_min_m}, largest first")
            for m in (every_ok_ms(res["rows"], args.global_batch, args.optstep_min_m) if first_ok else []):
                if _current["stop"]:
                    break
                res["optimizer_steps"].append(run_process(args, "optstep", config, m))
                write()
        elif mstar is not None and first_ok and not _current["stop"]:
            row = run_process(args, "optstep", config, mstar)
            res["optimizer_steps"].append(row)
            write()
            if needs_retry(row, total) and mstar > 1 and not _current["stop"]:
                res["optimizer_steps"].append(run_process(args, "optstep", config, mstar // 2))
                write()
        res["fit"] = fit_summary(res["rows"], res["optimizer_steps"], total, mstar)
        if split is not None:
            res["fit_per_card"] = fit_per_card(res["rows"], res["optimizer_steps"])
        if args.long_steps and not _current["stop"]:
            lm = long_run_m(res["fit"], res["optimizer_steps"], total)
            if lm is None:
                res["long_run"] = {"outcome": "not run", "reason": "no micro-batch fits (or no ok optimizer-step row)"}
            else:
                write()
                res["long_run"] = run_process(args, "longrun", config, lm)
        if args.report_extras:
            write()                 # fills total_memory_bytes from the rows first
            res["extras"] = extras(res, out, config, args.feats,
                                   args.suites.split(",") if args.suites else
                                   sorted(p.stem for p in (Path(args.feats) / "meta").glob("*.npz")), smi_total)
        if _current["stop"]:
            res["stopped_by_inner_time_limit"] = True
        write()
        sp = state_path(args.state_dir, config)
        if sp.exists():
            sp.unlink()
        if _current["stop"]:
            break
    print(f"=== launcher done in {time.time() - t_all:.0f}s", flush=True)
    return 124 if _current["stop"] else 0


# ---------------------------------------------------------------------------

def parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("mode", choices=["launch", "sweep", "optstep", "longrun"])
    p.add_argument("--feats", required=True, help="data slice root in the proxy's cache layout (vae, vae_b, <enc>, meta)")
    p.add_argument("--t5", default=None, help="T5 cache dir (default <feats>/t5)")
    p.add_argument("--suites", default=None, help="comma-separated; default every meta/*.npz in the slice")
    p.add_argument("--wan-dir", required=True, help="folder with Wan 2.2 TI2V-5B config.json, index json, needed shards")
    p.add_argument("--keep", default=KEEP_DEFAULT, help="kept Wan blocks, e.g. 0-7 or 0,4,8")
    p.add_argument("--keep-tag", default=KEEP_TAG)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True, help="results folder")
    p.add_argument("--state-dir", required=True, help="local disk for the saved model + AdamW state")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--hidden", type=int, default=WAN_KW["hidden"])
    p.add_argument("--action-hidden", type=int, default=WAN_KW["action_hidden"])
    p.add_argument("--heads", type=int, default=WAN_KW["heads"])
    p.add_argument("--head-dim", type=int, default=WAN_KW["head_dim"])
    p.add_argument("--global-batch", type=int, default=GLOBAL_BATCH)
    p.add_argument("--sanity-batch", type=int, default=16)
    # launcher
    p.add_argument("--configs", default="none,dinov3", help="launch: configs in order")
    p.add_argument("--ms", default=",".join(map(str, SWEEP_MS)), help="launch: sweep micro-batch sizes, ascending")
    # 16-layer check options (module docstring); all off by default
    p.add_argument("--optstep-every-ok", action="store_true",
                   help="launch: global-batch steps at every ok swept m >= --optstep-min-m, not only m* and m*/2")
    p.add_argument("--optstep-min-m", type=int, default=2, help="launch: smallest m for --optstep-every-ok")
    p.add_argument("--sweep-stop-above-line", action="store_true",
                   help="launch: also stop the sweep after an ok m whose peak is above 0.9 x total memory")
    p.add_argument("--long-steps", type=int, default=0,
                   help="launch: timed optimizer steps of the 'longrun' process at the largest m that fits (0 = none)")
    p.add_argument("--long-budget-s", type=float, default=0,
                   help="longrun: stop the timed steps when the next would pass this many seconds (0 = no bound)")
    p.add_argument("--ckpt-dir", default=None, help="longrun: write and time the checkpoint and model.pt here")
    p.add_argument("--keep-ckpt", action="store_true", help="longrun: keep the written checkpoint and model.pt")
    p.add_argument("--report-extras", action="store_true",
                   help="launch: parameter count, the two 0.9 lines and the slice's frame counts in measure-*.json")
    p.add_argument("--split-devices", default=None,
                   help="two-card split (off by default): two devices of one node, e.g. cuda:0,cuda:1 (the first is "
                        "--device); layer pairs --split-layer.. and both heads go on the second (two_card_split.py)")
    p.add_argument("--split-layer", type=int, default=None,
                   help="with --split-devices: the first layer pair on the second device, 1..layers-1 (layers/2: the "
                        "even split)")
    p.add_argument("--record-dir", default=None,
                   help="longrun: record every step's loss, parts, pre-clip gradient norm, batch and draw hashes, the "
                        "first step's gradients and the final update into <dir>/<config>-longrun-m<m> (step_records.py)")
    p.add_argument("--deterministic", choices=DETERMINISTIC_MODES, default="off",
                   help="re-check only (off by default): strict = use_deterministic_algorithms(True), cudnn deterministic, "
                        "no cudnn benchmark, set first thing in the process; warn-only = the same with warn_only=True; "
                        f"both need CUBLAS_WORKSPACE_CONFIG={CUBLAS_WORKSPACE} in the environment")
    p.add_argument("--det-warnings", default=None,
                   help="with --deterministic (required with warn-only): append every warning the process raises to "
                        "this file (WarningLog)")
    p.add_argument("--attn-probe", action="store_true",
                   help="longrun with --record-dir: write which attention backend ran for the first micro-batch into "
                        "record.json and the row (AttentionProbe); changes nothing computed")
    # child
    p.add_argument("--config", default=None)
    p.add_argument("--m", type=int, default=None)
    p.add_argument("--from-wan", action="store_true")
    p.add_argument("--row-file", default=None)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        args.det_settings = deterministic_setup(args.deterministic, args.det_warnings)
    except DeterministicSetupError as e:
        raise SystemExit(f"ABORT: {e}")
    if args.mode == "launch":
        return launch(args)
    return child_main(args)


if __name__ == "__main__":
    sys.exit(main())
