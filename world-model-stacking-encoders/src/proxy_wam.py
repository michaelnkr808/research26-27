"""Proxy world action model for the calibration round (decision 003; experiments/2026-10-27-proxy-calibration/PLAN.md).

This round is a proxy replication (decision 003 amendment, 2026-10-28): results from this model are about the proxy and
decide whether a higher-fidelity, multi-seed WAM replication is worth running; they can't show what happened in the
paper's model.

A small copy of the paper's default WAM (liu2026what Sec. 3.1, App. B.1 joint video-action denoising) built from
Fast-WAM's own modules (FastWAM 7faa711, MIT): FastWAMJoint = video expert (WanVideoDiT) + action expert (ActionDiT) in
a mixture of transformers with joint attention; video tokens attend to video only (first latent frame attends only to
itself), action tokens attend to all video and action tokens. T5 instruction tokens plus a proprio token by
cross-attention. Flow matching with Fast-WAM's schedulers (video shift 5, action shift 1, timestep-dependent loss
weights), the first latent frame kept clean. The experts start from random weights: the one gap to the paper we can't
close (it starts from Wan 2.2 and a pretrained action expert).

External features enter by channel-wise concatenation (App. B.2, E.1): per latent step and 14 x 28 grid cell, the
input is [Wan 2.2 VAE latent (48) | source 1 | source 2 ...], and the expanded patch embedding / head predict all of it.
Observed features (latent step 0) stay clean; future ones are noised and denoised with the VAE latents (shared
timestep). Feature time steps: step 0 = frame t, step 1 = mean of frames t+4..t+16, step 2 = mean of t+20..t+32
(the paper's REPA alignment averages the 8 future slices in two groups of four, App. B.2; that channel-wise
concatenation aligns time the same way is our reading). Loss = video FM (VAE channels) + sum over sources of that
source's FM loss (Eq. 9, weight 1 each) + action FM (weight 1.0, Table 6); each a per-sample mean over its own
channels and the valid future steps, then times the scheduler's weight.

Data: Fast-WAM's handling throughout (fastwam_data.py, extract_fastwam.py): 33-step windows, indices clamped to the
episode; padded actions get delta dims (ee pose, 6) zeroed and keep the clamped gripper; actions and proprio
min/max-normalized to [-1, 1] over all training frames, clamped to +-5; padded steps out of the loss. Feature channels
are z-scored with training-set statistics: the paper doesn't say how it scales sources (our choice, flagged in PLAN).

Batches come from a fixed plan: each epoch permutes the episodes (seed only, independent of the config), takes them
--buffer-episodes at a time, shuffles all their windows (plus the previous chunk's leftovers) and cuts batches. Each
episode is read from disk once per epoch, not once per window (PLAN: I/O ~9x lower). Batches mix windows from a few
dozen episodes rather than the whole dataset: a deviation from a full shuffle, logged in PLAN.

Example:
  python proxy_wam.py --feats /feats --suites libero_spatial,libero_object,libero_goal,libero_10 --t5 /feats/t5 \
      --config dinov3+c-radiov4 --seed 0 --out /runs/d+r-s0
"""

import argparse
import json
import math
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from fastwam.models.wan22.action_dit import ActionDiT
from fastwam.models.wan22.fastwam import FastWAM
from fastwam.models.wan22.fastwam_joint import FastWAMJoint
from fastwam.models.wan22.mot import MoT
from fastwam.models.wan22.wan_video_dit import WanVideoDiT

import t5_cache
from diagnostics import git_commit

HORIZON = 32                  # actions per chunk (Table 6)
NUM_FRAMES = 9                # video frames per view, offsets 0, 4, ..., 32 (Table 6)
STRIDE = 4                    # action_video_freq_ratio
LATENT_T = 3                  # 1 + (NUM_FRAMES - 1) / 4
GRID = (14, 28)               # VAE latent grid of the 224 x 448 two-camera frame
PATCH = (1, 2, 2)             # Wan 2.2 TI2V-5B patch size
VAE, VAE_DIM = "vae", 48
VAE_DIRS = ("vae", "vae_b")   # the VAE cache was split across two folders (extract_fastwam.py --out-name)
TEXT_DIM, FREQ_DIM = 4096, 256
DELTA_DIMS = 6                # action dims 0-5 are deltas (Fast-WAM delta_action_dim_mask), 6 is the gripper
INFER_STEPS = 10              # App. E.3
ACTION_MASKS = ("all", "first_frame")   # build_model(action_mask=...); "all" is the paper's joint model (stage 2)


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

class MinMax:
    """Fast-WAM's LinearNormalizer, mode min/max: to [-1, 1], dims with range < 1e-4 shifted to 0, clamp to +-5."""

    def __init__(self, lo, hi):
        lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
        rng = hi - lo
        flat = rng < 1e-4
        rng[flat] = 2.0
        self.scale = 2.0 / rng
        self.offset = -1.0 - self.scale * lo
        self.offset[flat] = 0.0 - lo[flat]
        self.lo, self.hi = lo, hi

    def __call__(self, x):
        return np.clip(x * self.scale + self.offset, -5.0, 5.0).astype(np.float32)

    def inverse(self, y):
        return ((y - self.offset) / self.scale).astype(np.float32)

    def state(self):
        return {"lo": self.lo.tolist(), "hi": self.hi.tolist()}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def config_sources(config):
    """'none' -> []; 'dinov3+c-radiov4' -> ['dinov3', 'c-radiov4'] (also the channel order)."""
    return [] if config == "none" else config.split("+")


def action_window(action, t, n):
    """(B, HORIZON, 7) raw actions for windows starting at t in episodes of length n, and is_pad (B, HORIZON).
    Indices past the end are clamped; padded steps get the delta dims zeroed (Fast-WAM fastwam_processor.py)."""
    idx = t[:, None] + np.arange(HORIZON)[None]
    pad = idx >= n[:, None]
    a = action[np.minimum(idx, n[:, None] - 1)].copy()
    a[..., :DELTA_DIMS][pad] = 0.0
    return a, pad


def latent_pad(t, n):
    """(B, LATENT_T - 1): a future latent step is padding only if all 4 of its frames are (fastwam.py:420-457)."""
    f = t[:, None] + STRIDE * np.arange(1, NUM_FRAMES)[None]
    return (f >= n[:, None]).reshape(-1, LATENT_T - 1, STRIDE).all(2)


def feature_steps(feat, t):
    """(B, LATENT_T, 14, 28, D) float32 from per-frame features (n, 14, 28, D): frame t, then the mean of each group of
    four future frames (t+4..t+16, t+20..t+32), indices clamped to the episode (Fast-WAM pads with the last frame)."""
    n = len(feat)
    idx = np.minimum(t[:, None] + STRIDE * np.arange(NUM_FRAMES)[None], n - 1)       # (B, 9)
    out = [feat[idx[:, 0]].astype(np.float32)]
    for g in range(LATENT_T - 1):
        cols = idx[:, 1 + STRIDE * g: 1 + STRIDE * (g + 1)]
        out.append(feat[cols].astype(np.float32).mean(1))
    return np.stack(out, 1)


def future_means(feat, chunk=16):
    """(n, 14, 28, D) float16: M[u] = mean of frames u+4, u+8, u+12, u+16 clamped to the episode, the same float32 mean
    feature_steps takes. Future step g of a window at t is M[min(t + 16 g, n - 1)] (each group starts 16 frames after
    the last; past the end every index clamps to n - 1 either way), so a batch needs only gathers. Computed once per
    episode when it's read, instead of per window (the pilot's loader spent ~45% of its time here, LOG 2026-11-01 (f))."""
    n = len(feat)
    out = np.empty(feat.shape, np.float16)
    acc = np.empty((chunk,) + feat.shape[1:], np.float32)
    for s in range(0, n, chunk):
        u = np.arange(s, min(n, s + chunk))
        a = acc[:len(u)]
        # mean over 4 frames as numpy's mean(1) does it: add in order, then divide by the count
        for k in range(1, STRIDE + 1):
            f = feat[np.minimum(u + STRIDE * k, n - 1)]
            if k == 1:
                a[...] = f
            else:
                np.add(a, f, out=a)
        np.divide(a, STRIDE, out=a)
        out[u] = a
    return out


def feature_steps_cached(feat, means, t):
    """feature_steps(feat, t) rounded to float16, from future_means(feat): byte-identical, gathers only."""
    n = len(feat)
    return np.stack([feat[t]] + [means[np.minimum(t + STRIDE * STRIDE * g, n - 1)] for g in range(LATENT_T - 1)], 1)


class Data:
    """Episodes of the given suites from the extract_fastwam.py cache (meta, VAE latents, each source's features)."""

    def __init__(self, feats, suites, sources, t5_dir):
        self.feats, self.sources = Path(feats), list(sources)
        self.episodes = []                                        # (suite, episode_id, length, task_id)
        acts, states, tasks = [], [], []
        for s in suites:
            m = np.load(self.feats / "meta" / f"{s}.npz")
            self._meta_check(m)
            off = 0
            for e, n, task in zip(m["episode_ids"], m["lengths"], m["tasks"]):
                if task not in tasks:
                    tasks.append(str(task))
                self.episodes.append((s, int(e), int(n), tasks.index(str(task))))
                acts.append(m["action"][off:off + n])
                states.append(m["state"][off:off + n])
                off += n
        self.tasks = tasks
        self.action = {k[:2]: a for k, a in zip(self.episodes, acts)}
        self.state = {k[:2]: a for k, a in zip(self.episodes, states)}
        all_a, all_s = np.concatenate(acts), np.concatenate(states)
        self.a_norm = MinMax(all_a.min(0), all_a.max(0))
        self.s_norm = MinMax(all_s.min(0), all_s.max(0))
        self.vae_dir = {}
        for s, e, _, _ in self.episodes:
            found = [d for d in VAE_DIRS if (self.feats / d / s / f"ep{e:06d}.npy").exists()]
            assert found, f"no VAE latents for {s} episode {e} in {VAE_DIRS}"
            self.vae_dir[s, e] = found[0]
        self.dims = {VAE: VAE_DIM}
        self.fstats = {}
        for src in self.sources:
            tot = None
            for s, e, n, _ in self.episodes:
                st = np.load(self._path(src, s, e).with_suffix(".stats.npy"))
                tot = st if tot is None else tot + st
            cnt, sm, sq = tot
            mu = sm / cnt
            sd = np.sqrt(np.maximum(sq / cnt - mu * mu, 0.0)) + 1e-6
            self.fstats[src] = (mu.astype(np.float32), sd.astype(np.float32))
            self.dims[src] = len(mu)
        self.context = torch.stack([t5_cache.load_context(t5_dir, t)[0] for t in tasks]) if t5_dir else None

    @staticmethod
    def _meta_check(m):
        assert m["action"].shape[1] == 7 and m["state"].shape[1] == 8, (m["action"].shape, m["state"].shape)
        assert m["lengths"].sum() == len(m["action"]) == len(m["episode_index"])

    def _path(self, src, suite, ep):
        return self.feats / (self.vae_dir[suite, ep] if src == VAE else src) / suite / f"ep{ep:06d}.npy"

    @property
    def in_dim(self):
        return sum(self.dims.values())

    def channel_slices(self):
        """{source: slice} in the concatenation order: VAE first, then the config's sources."""
        out, c = {}, 0
        for k, d in self.dims.items():
            out[k] = slice(c, c + d)
            c += d
        return out

    def load_episode(self, key):
        suite, ep = key
        return {src: np.load(self._path(src, suite, ep)) for src in [VAE] + self.sources}

    def load_file(self, key, src):
        """One source of one episode, as the Loader's reader threads cache it: VAE latents as stored; a feature source
        as (features, future_means) so batches need only gathers."""
        x = np.load(self._path(src, *key))
        return x if src == VAE else (x, future_means(x))

    def assemble(self, windows, cache):
        """Host-side batch for windows [(episode index, t)]: latents float16 (B, 3, 14, 28, C) un-normalized,
        normalized actions and proprio, masks, task ids."""
        B = len(windows)
        lat = np.empty((B, LATENT_T) + GRID + (self.in_dim,), np.float16)
        act = np.empty((B, HORIZON, 7), np.float32)
        apad = np.empty((B, HORIZON), bool)
        lpad = np.empty((B, LATENT_T - 1), bool)
        prop = np.empty((B, 8), np.float32)
        task = np.empty(B, np.int64)
        sl = self.channel_slices()
        windows = np.asarray(windows)
        for ei in np.unique(windows[:, 0]):
            rows = np.flatnonzero(windows[:, 0] == ei)
            s, e, n, ti = self.episodes[ei]
            t = windows[rows, 1]
            arr = cache[(s, e)]
            lat[rows, ..., sl[VAE]] = arr[VAE][t]
            for src in self.sources:
                v = arr[src]
                lat[rows, ..., sl[src]] = feature_steps_cached(*v, t) if isinstance(v, tuple) else feature_steps(v, t)
            nn_ = np.full(len(t), n)
            a, p = action_window(self.action[(s, e)], t, nn_)
            act[rows], apad[rows] = self.a_norm(a), p
            lpad[rows] = latent_pad(t, nn_)
            prop[rows] = self.s_norm(self.state[(s, e)][t])
            task[rows] = ti
        return {"latents": lat, "action": act, "action_is_pad": apad, "latent_is_pad": lpad, "proprio": prop,
                "task": task}


def make_plan(lengths, epochs, bs, buffer_eps, seed):
    """(S, bs, 2) int64 batches of (episode index, t). Depends on the seed and the episode list only.
    Every window appears once per epoch; leftovers (< bs) carry into the next chunk, so all but < bs windows of the
    whole run are used."""
    rng = np.random.default_rng(seed)
    carry = np.empty((0, 2), np.int64)
    out = []
    for _ in range(epochs):
        order = rng.permutation(len(lengths))
        for c in range(0, len(order), buffer_eps):
            w = [np.stack([np.full(lengths[i], i), np.arange(lengths[i])], 1) for i in order[c:c + buffer_eps]]
            w = np.concatenate([carry] + w)
            w = w[rng.permutation(len(w))]
            k = len(w) // bs
            out.append(w[:k * bs].reshape(k, bs, 2))
            carry = w[k * bs:]
    return np.concatenate(out) if out else np.empty((0, bs, 2), np.int64)


class Loader:
    """Background thread that walks the plan from `start`, keeps the episodes it needs in RAM and queues assembled
    batches. Each file (episode x source) is read by a pool of `read_threads` as soon as a batch in the next
    `read_ahead` steps (default: horizon) needs it, and dropped once none in the next `horizon` does; batches are
    assembled by `assemble_threads` and queued in plan order. CephFS reads scale with parallel streams (one reader
    ~30 MB/s, 16 ~300 MB/s, LOG 2026-11-01 (g)); the batches are the same for any thread counts. Reading a whole
    chunk ahead matters: a chunk's first batch touches nearly all of its episodes. read_s = time spent waiting for
    reads."""

    def __init__(self, data, plan, start=0, prefetch=3, horizon=None, read_threads=1, assemble_threads=1,
                 read_ahead=None):
        self.data, self.plan, self.start = data, plan, start
        self.horizon = horizon or 1
        self.read_ahead = min(read_ahead or self.horizon, self.horizon)
        self.read_threads, self.assemble_threads = read_threads, assemble_threads
        self.q = queue.Queue(maxsize=prefetch + assemble_threads)
        self.read_s = 0.0
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _keys(self, a, b):
        return {self.data.episodes[ei][:2] for ei in np.unique(self.plan[a:b, :, 0])}

    def _run(self):
        reads = ThreadPoolExecutor(self.read_threads)
        asm = ThreadPoolExecutor(self.assemble_threads)
        srcs = [VAE] + self.data.sources
        try:
            files = {}
            for s in range(self.start, len(self.plan)):
                for key in self._keys(s, s + 1 + self.read_ahead):
                    for src in srcs:
                        if (key, src) not in files:
                            files[key, src] = reads.submit(self.data.load_file, key, src)
                t = time.time()
                arr = {key: {src: files[key, src].result() for src in srcs} for key in self._keys(s, s + 1)}
                self.read_s += time.time() - t
                self.q.put(asm.submit(self.data.assemble, self.plan[s], arr))
                ahead = self._keys(s + 1, s + 1 + self.horizon)
                for k in [k for k in files if k[0] not in ahead]:
                    del files[k]
            self.q.put(None)
        except BaseException as e:      # surface loader errors in the training thread
            self.q.put(e)
        finally:
            reads.shutdown(wait=False, cancel_futures=True)
            asm.shutdown(wait=False)

    def __iter__(self):
        while True:
            b = self.q.get()
            if b is None:
                return
            if isinstance(b, BaseException):
                raise b
            yield b.result()


def to_device(bt, data, device):
    """GPU tensors: latents (B, C, 3, 14, 28) float32 with source channels z-scored; context gathered by task."""
    lat = torch.from_numpy(bt["latents"]).to(device, non_blocking=True).float()
    for src, sl in data.channel_slices().items():
        if src != VAE:
            mu, sd = data.fstats[src]
            lat[..., sl] = (lat[..., sl] - torch.as_tensor(mu, device=device)) / torch.as_tensor(sd, device=device)
    out = {"latents": lat.permute(0, 4, 1, 2, 3).contiguous(),
           **{k: torch.from_numpy(bt[k]).to(device) for k in ["action", "action_is_pad", "latent_is_pad", "proprio"]}}
    task = torch.from_numpy(bt["task"]).to(device)
    out["context"] = data.context_dev[task]
    out["context_mask"] = torch.ones(out["context"].shape[:2], dtype=torch.bool, device=device)
    return out


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class LatentsOnly(torch.nn.Module):
    """Stands in for FastWAM's VAE: latents come from the cache, so nothing is encoded. Carries the Wan 2.2 VAE's
    factors that FastWAM reads."""
    temporal_downsample_factor, upsampling_factor = 4, 16


def build_model(in_dim, device, hidden=384, action_hidden=128, layers=8, heads=3, head_dim=128, action_mask="all"):
    """FastWAMJoint at small size. Ratios as Fast-WAM's config: action width = video width / 3, FFN 14336/3072 x
    (video) and 4x (action), equal heads and head dim in both experts (MoT requires it). Head dim 128 as Wan; Wan's 3D
    RoPE splits it (d - 2 (d // 3), d // 3, d // 3) and needs d // 3 even.
    action_mask: which video tokens the action tokens attend to (see _mask). "all" (default) is FastWAMJoint's mask, the
    paper's joint model, used by every run before 2026-11-30; "first_frame" is Fast-WAM base's mask (the diagnostic of
    experiments/2026-11-30-action-first-frame-mask). Weights and their shapes are the same either way."""
    if action_mask not in ACTION_MASKS:
        raise ValueError(f"action_mask {action_mask!r}: expected one of {ACTION_MASKS}")
    assert (head_dim // 3) % 2 == 0, f"head_dim {head_dim}: Wan 3D RoPE needs head_dim // 3 even (e.g. 24, 48, 96, 128)"
    video = WanVideoDiT(hidden_dim=hidden, in_dim=in_dim, ffn_dim=round(hidden * 14336 / 3072), out_dim=in_dim,
                        text_dim=TEXT_DIM, freq_dim=FREQ_DIM, eps=1e-6, patch_size=PATCH, num_heads=heads,
                        attn_head_dim=head_dim, num_layers=layers, has_image_input=False, seperated_timestep=True,
                        require_vae_embedding=False, require_clip_embedding=False, fuse_vae_embedding_in_latents=True,
                        action_conditioned=False, video_attention_mask_mode="first_frame_causal")
    action = ActionDiT(hidden_dim=action_hidden, action_dim=7, ffn_dim=4 * action_hidden, text_dim=TEXT_DIM,
                       freq_dim=FREQ_DIM, eps=1e-6, num_heads=heads, attn_head_dim=head_dim, num_layers=layers)
    mot = MoT({"video": video, "action": action})
    model = FastWAMJoint(video, action, mot, vae=LatentsOnly(), text_dim=TEXT_DIM, proprio_dim=8, device=device,
                         torch_dtype=torch.float32, video_train_shift=5.0, video_infer_shift=5.0,
                         action_train_shift=1.0, action_infer_shift=1.0, loss_lambda_video=1.0, loss_lambda_action=1.0)
    model.action_mask = action_mask
    return model


def _mask(model, batch_size, device):
    """Joint [video + action] attention mask (True = may attend), used in training and at inference time.
    model.action_mask "all" (default; a model without the attribute counts as "all"): FastWAMJoint's own mask, action
    rows see every video token (fw:fastwam_joint.py:28-49). "first_frame": Fast-WAM base's own method, called on this
    model, action rows see the action tokens and the first latent frame's video tokens only (fw:fastwam.py:397-418).
    The video rows are the same in both (video_expert.build_video_to_video_mask, first_frame_causal)."""
    tpf = (GRID[0] // PATCH[1]) * (GRID[1] // PATCH[2])
    kw = dict(video_seq_len=LATENT_T * tpf, action_seq_len=HORIZON, video_tokens_per_frame=tpf, device=device)
    if getattr(model, "action_mask", "all") == "first_frame":
        return FastWAM._build_mot_attention_mask(model, **kw)
    return model._build_mot_attention_mask(**kw)


def training_loss(model, bt, slices, draws=None):
    """FastWAM.training_loss on cached latents, with the video loss split by source. Same random draws in the same
    order (video noise, video t, action noise, action t), so with only VAE channels it equals Fast-WAM's loss.
    draws: optional (noise_v, tv, noise_a, ta) made by the caller (pretrained_train.py draws them once per optimizer
    step for the whole accumulated batch and passes each micro-batch its slice); None draws them here as before."""
    x, act = bt["latents"], bt["action"]
    B = x.shape[0]
    if draws is None:
        noise_v = torch.randn_like(x)
        tv = model.train_video_scheduler.sample_training_t(batch_size=B, device=x.device, dtype=x.dtype)
        noise_a = torch.randn_like(act)
        ta = model.train_action_scheduler.sample_training_t(batch_size=B, device=x.device, dtype=act.dtype)
    else:
        noise_v, tv, noise_a, ta = draws
        assert noise_v.shape == x.shape and noise_a.shape == act.shape and tv.shape == ta.shape == (B,)
    lat = model.train_video_scheduler.add_noise(x, noise_v, tv)
    target_v = model.train_video_scheduler.training_target(x, noise_v, tv)
    lat[:, :, 0:1] = x[:, :, 0:1]
    noisy_a = model.train_action_scheduler.add_noise(act, noise_a, ta)
    target_a = model.train_action_scheduler.training_target(act, noise_a, ta)
    ctx, cmask = model._append_proprio_to_context(bt["context"], bt["context_mask"], bt["proprio"])
    pred_v, pred_a = model._joint_denoise_core(latents_video=lat, latents_action=noisy_a, timestep_video=tv,
                                               timestep_action=ta, context=ctx, context_mask=cmask,
                                               attention_mask=_mask(model, B, x.device),
                                               fuse_vae_embedding_in_latents=True, action_condition=act)
    pred_v, target_v = pred_v[:, :, 1:], target_v[:, :, 1:]
    valid_v = (~bt["latent_is_pad"]).float()
    w_v = model.train_video_scheduler.training_weight(tv)
    parts = {}
    for src, sl in slices.items():
        tok = F.mse_loss(pred_v[:, sl].float(), target_v[:, sl].float(), reduction="none").mean(dim=(1, 3, 4))
        per = (tok * valid_v).sum(1) / valid_v.sum(1).clamp(min=1.0)
        parts[src] = (per * w_v).mean()
    tok = F.mse_loss(pred_a.float(), target_a.float(), reduction="none").mean(dim=2)
    valid_a = (~bt["action_is_pad"]).float()
    per = (tok * valid_a).sum(1) / valid_a.sum(1).clamp(min=1.0)
    parts["action"] = (per * model.train_action_scheduler.training_weight(ta)).mean()
    return sum(parts.values()), parts


@torch.no_grad()
def check_t_d(model, t_d, steps=INFER_STEPS):
    """Validate the t_d switch (experiments/2026-12-07-future-conditioning-diagnosis, PLAN "The one change: t_d").
    None (default) and steps mean every step runs as before. 1 <= t_d < steps holds the video input of step t_d for
    the later steps; refused for a model whose stored mask is first_frame (its action rows never see the future video
    tokens, so t_d would change nothing; PLAN Hand-off (iv)). Returns t_d (None stays None)."""
    if t_d is None:
        return None
    if isinstance(t_d, bool) or int(t_d) != t_d or not 1 <= int(t_d) <= steps:
        raise ValueError(f"t_d {t_d!r}: expected an integer in 1..{steps} (or None for {steps})")
    t_d = int(t_d)
    if t_d < steps and getattr(model, "action_mask", "all") == "first_frame":
        raise ValueError(f"t_d {t_d} < {steps} refused: the model's stored action mask is first_frame (its action rows "
                         f"see only the first latent frame, so holding the future video changes nothing)")
    return t_d


@torch.no_grad()
def infer_actions(model, current, context, context_mask, proprio, steps=INFER_STEPS, seed=None, noise=None, t_d=None):
    """Normalized action chunks (B, HORIZON, 7), as FastWAMJoint.infer_action: video and actions start from noise and
    are denoised jointly over `steps` steps, the first latent step reset to the observation after every step.
    current: (B, C, 1, 14, 28) observed latents with source channels already z-scored. noise: optional starting noise
    (video (B, C, LATENT_T, 14, 28), action (B, HORIZON, 7)), so rollouts can draw it per episode, independent of
    which episodes share a batch; otherwise drawn from `seed`.
    t_d (experiments/2026-12-07-future-conditioning-diagnosis, after Zhou et al. Sec. 4.3): None (default) or steps =
    the loop above, unchanged. 1 <= t_d < steps: steps 1..t_d as above; at every step k > t_d the video latents and the
    video timestep passed to _joint_denoise_core are the ones passed at step t_d (its input, not the scheduler's output
    after it), while the action latents, the action timestep, both scheduler steps and the reset of latent step 0 run as
    before (the video scheduler's output after step t_d is not read again). t_d = 1 holds latent steps 1 and 2 at the
    starting noise and the video timestep at tv[0]. Refused (ValueError) when t_d < steps and model.action_mask is
    first_frame (check_t_d)."""
    t_d = check_t_d(model, t_d, steps)
    B, C = current.shape[:2]
    dev = current.device
    if noise is not None:
        lat, a = noise[0].to(dev).clone(), noise[1].to(dev).clone()
        assert lat.shape == (B, C, LATENT_T) + GRID and a.shape == (B, HORIZON, 7), (lat.shape, a.shape)
    else:
        g = None if seed is None else torch.Generator(device="cpu").manual_seed(seed)
        lat = torch.randn((B, C, LATENT_T) + GRID, generator=g).to(dev)
        a = torch.randn((B, HORIZON, 7), generator=g).to(dev)
    lat[:, :, 0:1] = current
    ctx, cmask = model._append_proprio_to_context(context, context_mask, proprio)
    tv, dv = model.infer_video_scheduler.build_inference_schedule(steps, device=dev, dtype=lat.dtype)
    ta, da = model.infer_action_scheduler.build_inference_schedule(steps, device=dev, dtype=a.dtype)
    mask = _mask(model, B, dev)
    if t_d is None or t_d >= steps:
        for t_v, d_v, t_a, d_a in zip(tv, dv, ta, da):
            pv, pa = model._joint_denoise_core(latents_video=lat, latents_action=a, timestep_video=t_v.expand(B),
                                               timestep_action=t_a.expand(B), context=ctx, context_mask=cmask,
                                               attention_mask=mask, fuse_vae_embedding_in_latents=True,
                                               action_condition=None)
            lat = model.infer_video_scheduler.step(pv, d_v, lat)
            a = model.infer_action_scheduler.step(pa, d_a, a)
            lat[:, :, 0:1] = current
        return a
    held = None                                   # (video latents, video timestep) passed at step t_d
    for k, (t_v, d_v, t_a, d_a) in enumerate(zip(tv, dv, ta, da), start=1):
        if k <= t_d:
            lat_in, tv_in = lat, t_v
            if k == t_d:
                held = (lat.clone(), t_v.clone())     # a copy: later steps may write lat in place
        else:
            lat_in, tv_in = held
        pv, pa = model._joint_denoise_core(latents_video=lat_in, latents_action=a, timestep_video=tv_in.expand(B),
                                           timestep_action=t_a.expand(B), context=ctx, context_mask=cmask,
                                           attention_mask=mask, fuse_vae_embedding_in_latents=True,
                                           action_condition=None)
        lat = model.infer_video_scheduler.step(pv, d_v, lat)
        a = model.infer_action_scheduler.step(pa, d_a, a)
        lat[:, :, 0:1] = current
    return a


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def lr_at(step, total, base=1e-4, floor=1e-6, warmup=0.05):
    w = max(1, int(total * warmup))
    if step < w:
        return base * (step + 1) / w
    q = (step - w) / max(1, total - w)
    return floor + 0.5 * (base - floor) * (1 + math.cos(math.pi * q))


def train(data, plan, seed, device, log, model_kw=None, ckpt=None, ckpt_every=0, start=0, state=None, amp=True,
          horizon=None, read_threads=1, assemble_threads=1):
    torch.manual_seed(seed)
    model = build_model(data.in_dim, device, **(model_kw or {}))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.01)
    if state is not None:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        torch.set_rng_state(state["rng_cpu"])
        if torch.cuda.is_available() and state.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(state["rng_cuda"])
    data.context_dev = data.context.to(device)
    slices = data.channel_slices()
    total = len(plan)
    use_amp = amp and torch.device(device).type == "cuda"
    hist, t0, wait = [], time.time(), 0.0
    loader = Loader(data, plan, start, horizon=horizon, read_threads=read_threads, assemble_threads=assemble_threads)
    tw = time.time()
    for s, hb in zip(range(start, total), loader):
        wait += time.time() - tw
        for gp in opt.param_groups:
            gp["lr"] = lr_at(s, total)
        bt = to_device(hb, data, device)
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=use_amp):
            loss, parts = training_loss(model, bt, slices)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if s % max(1, total // 50) == 0 or s == total - 1:
            rec = {"step": s, "lr": lr_at(s, total), "loss": float(loss),
                   **{f"loss/{k}": float(v) for k, v in parts.items()},
                   "sec": time.time() - t0, "data_wait_s": wait, "disk_read_s": loader.read_s}
            hist.append(rec)
            log(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items()}))
        if ckpt and ckpt_every and (s + 1) % ckpt_every == 0 and s + 1 < total:
            save_ckpt(ckpt, model, opt, s + 1)
        tw = time.time()
    return model, hist


def save_ckpt(path, model, opt, step, **extra):
    """Model, AdamW, step and RNG states (plus any `extra` entries) to path + .tmp, then renamed over path.
    The temporary file is fsync'ed before the rename: a write the storage refuses (CephFS pool full, LOG 2026-11-18)
    then raises here and the previous checkpoint stays, instead of a file of zeros renamed over it. torch.save still
    gets the path, not the open file, so the bytes do not change (the archive name inside the file comes from the
    path); the file is opened first, so that handle covers torch.save's writes and its fsync reports their errors."""
    import os                       # local: this change touches save_ckpt only
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "rng_cpu": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None, **extra}, tmp)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--feats", required=True, help="root written by extract_fastwam.py")
    p.add_argument("--suites", required=True, help="comma-separated, e.g. libero_spatial,libero_object,libero_goal,libero_10")
    p.add_argument("--t5", required=True, help="dir written by t5_cache.py")
    p.add_argument("--config", required=True, help="none, or encoders joined by +, e.g. dinov3+c-radiov4")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--buffer-episodes", type=int, default=16)
    p.add_argument("--read-threads", type=int, default=32, help="parallel file reads (CephFS scales with streams)")
    p.add_argument("--assemble-threads", type=int, default=3, help="threads building host batches")
    p.add_argument("--max-steps", type=int, default=None, help="cap on steps (smoke tests and the pilot)")
    p.add_argument("--hidden", type=int, default=384)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--heads", type=int, default=3)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--ckpt-every", type=int, default=1000)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    t0 = time.time()
    log = lambda m: print(f"[proxy {time.time() - t0:7.0f}s] {m}", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = Data(args.feats, args.suites.split(","), config_sources(args.config), args.t5)
    lengths = [n for _, _, n, _ in data.episodes]
    plan = make_plan(lengths, args.epochs, args.batch_size, args.buffer_episodes, args.seed)
    if args.max_steps:
        plan = plan[:args.max_steps]
    model_kw = {"hidden": args.hidden, "action_hidden": args.hidden // 3, "layers": args.layers, "heads": args.heads,
                "head_dim": args.head_dim}
    cfg = {**vars(args), "sources": [VAE] + data.sources, "dims": data.dims, "in_dim": data.in_dim,
           "n_episodes": len(data.episodes), "n_frames": int(sum(lengths)), "steps": len(plan), "tasks": data.tasks,
           "model_kw": model_kw, "git_commit": git_commit(), "torch": torch.__version__,
           "action_norm": data.a_norm.state(), "state_norm": data.s_norm.state(),
           "feature_stats": {k: [m.tolist(), s.tolist()] for k, (m, s) in data.fstats.items()}}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    ckpt = out / "ckpt.pt"
    state, start = None, 0
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        start = state["step"]
        log(f"resuming at step {start}")
    log(f"{len(data.episodes)} episodes, {sum(lengths)} frames, {len(data.tasks)} tasks, in_dim {data.in_dim} "
        f"({data.dims}), {len(plan)} steps, loaded in {time.time() - t0:.0f}s")
    # look ahead about one chunk of batches before dropping an episode from RAM
    horizon = math.ceil(args.buffer_episodes * np.mean(lengths) / args.batch_size) + 1
    model, hist = train(data, plan, args.seed, args.device, log, model_kw, ckpt, args.ckpt_every, start, state,
                        horizon=horizon, read_threads=args.read_threads, assemble_threads=args.assemble_threads)
    n_params = sum(q.numel() for q in model.parameters())
    torch.save({"model": model.state_dict(), "config": cfg}, out / "model.pt")
    (out / "train.json").write_text(json.dumps({"n_params": n_params, "history": hist,
                                                "seconds": time.time() - t0}, indent=1))
    if ckpt.exists():
        ckpt.unlink()
    log(f"wrote {out}, {n_params} params")


if __name__ == "__main__":
    main()
