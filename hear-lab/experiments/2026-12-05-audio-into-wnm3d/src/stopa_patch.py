"""Stop A's change to WNM-3D: LoRA on the attention projections, the zero-initialised audio cross-attention, the
freeze, and the audio inputs. Applied to the released model object after its weights are loaded; no WNM-3D file is
edited (PLAN.md S3-2, S3-3; settled by the planning lead 2026-12-05).

What is released and what is ours:
- Released (WNM-3D 7fe2d5f, called, not copied): WANPolicyHead.add_lora_to_model (wan_flow_matching_action_tf.py
  1111 to 1133: peft get_peft_model with LoraConfig, A kaiming and B zero, every parameter cast to float32), the
  checkpoint load (experiment/base.py create_model), the trainer, the loss, the data pipeline.
- Copied from the release, with one line of ours added: stopa_block_forward is CausalWanAttentionBlock.forward
  (wan_video_dit_action_casual_chunk.py 1568 to 1627) with the audio cross-attention inserted right after the
  existing image+text cross-attention (line 1621) and before the feed-forward. Every other line is the release's.
- Ours: the LoRA target list (rank 128 on q, k, v, o of the self-attention and of the existing image+text
  cross-attention in every block, no feed-forward: the planning lead's reading of S3-2, settled 2026-12-05; the
  released LoRA option is rank 4 with the feed-forward, wan_flow_matching_action_tf.yaml lines 29 to 34, and is not
  used); the freeze (S3-2: everything frozen except LoRA and the audio modules; the released LoRA mode also trains
  the state encoder, action encoder, action decoder (lines 909 to 911) and the VGGT geometry adapter
  (_set_vggt_geometry_trainable): one switch, train_released_lora_extras, false = frozen by the owner's decision of
  2026-12-05); AudioProjector, AudioCrossAttention (zero-initialised output projection: stated by MusicInfuser and by
  TalkVerse's paper, Sec. 4.1.4, though TalkVerse's released 5B config does not apply it; kept for the step-0 check;
  placement after the text cross-attention: MultiTalk's), in the blocks of audio.cross_attn.blocks only (TalkVerse's
  11 of 30 at full width, the owner's decision of 2026-12-05; the other blocks keep the released forward), the
  per-sample audio drop (O8 (a)), the batch keys and the wrappers that feed the audio to the blocks.
- The training build (PLAN amendment 2026-12-07, A2: F2 with S2, confirmed by the owner's "yes to all is fine"), only
  when the config has audio.features: a second projector of AudioProjector's form for stop D's raw level-and-phase
  features (192 -> hidden -> dim, tanh GELU, its own position embedding over 10 tokens), registered as
  stopa_audio.feat_projector, with S2's fixed standardisation inside it (non-trainable float32 buffers rebuilt from
  the stats file at install, readout.Standardizer's guard); the audio context becomes T1's 10 projected tokens then
  the features' 10 (20 tokens). AudioCrossAttention is unchanged. Without audio.features everything is stop A's.
"""
from __future__ import annotations

import re
import types
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from stopa_common import KEY_FEATS, KEY_FEATS_SWAPPED, KEY_PRESENT, KEY_SWAPPED, KEY_TOKENS

STATISTICS_FILE = "meta/interiorgs_nav_stats.json"

LORA_PARAM = re.compile(r"\.lora_[AB]\.")
PEFT_PREFIX = "base_model.model."


# ============================================================================================ audio modules (ours)
class AudioContext:
    """Plain holder (not a module) shared by the audio cross-attentions of the listed blocks
    (audio.cross_attn.blocks, 11 of 30). Set before each forward; left in
    place afterwards so that gradient checkpointing's recomputation during backward sees the same tensors."""

    def __init__(self):
        self.tokens: Optional[torch.Tensor] = None
        self.present: Optional[torch.Tensor] = None

    def set(self, tokens, present):
        self.tokens, self.present = tokens, present

    def clear(self):
        self.tokens, self.present = None, None


class RMSNorm(nn.Module):
    """Same arithmetic as the release's WanRMSNorm (wan2_1_submodule.py), ours so the module stands alone."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).type_as(x) * self.weight


class AudioProjector(nn.Module):
    """S3-3: a two-layer MLP from the encoder's 768 to the backbone width, plus a learned position embedding over the
    audio tokens (newest last)."""

    def __init__(self, in_dim: int, dim: int, n_tokens: int, hidden: Optional[int] = None):
        super().__init__()
        hidden = hidden or dim
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, dim))
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, dim))
        nn.init.normal_(self.pos, std=0.02)

    def forward(self, tokens):
        if tokens.shape[1] != self.pos.shape[1]:
            raise ValueError(f"expected {self.pos.shape[1]} audio tokens, got {tuple(tokens.shape)}")
        return self.mlp(tokens) + self.pos


class FeatureProjector(AudioProjector):
    """The training build's second projector (amendment 2026-12-07, A2 F2 with S2): AudioProjector's form (in_dim ->
    hidden -> dim, tanh GELU, a learned position embedding over n_tokens, newest last) with S2's fixed standardisation
    applied to the RAW features before the MLP: (x - mean) / std per value. mean and std are non-trainable buffers,
    not saved (persistent=False) and rebuilt from the config's stats file at install. Ours: they are kept in float32
    whatever dtype the model is cast to (the release casts to bf16), restored from the float64 copies read from the
    file; the standardisation is computed in float32 from the features AS THEY ARRIVE, then cast to the MLP's dtype.
    The raw features are float32 in the store, on the wire and in M0's Harness, but in training they may already be
    rounded to bf16 before they get here (recalled, not checked against the release: HF Trainer's _prepare_input casts
    floating inputs to the DeepSpeed dtype); the dtype and device of the first batch's inputs are recorded
    (AudioBranch.first_inputs, written to stopa_audio_use.json) so the fact is on file. The arithmetic is unchanged."""

    def __init__(self, in_dim: int, dim: int, n_tokens: int, mean, std, hidden: Optional[int] = None):
        super().__init__(in_dim, dim, n_tokens, hidden)
        mean = np.asarray(mean, dtype=np.float64)
        std = np.asarray(std, dtype=np.float64)
        if mean.shape != (in_dim,) or std.shape != (in_dim,):
            raise ValueError(f"feature statistics must be ({in_dim},), got {mean.shape} and {std.shape}")
        if not (np.isfinite(mean).all() and np.isfinite(std).all()) or (std <= 0).any():
            raise ValueError("feature statistics must be finite with a positive standard deviation")
        self._stats64 = (mean, std)
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32), persistent=False)
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32), persistent=False)

    def _apply(self, fn, *a, **k):
        out = super()._apply(fn, *a, **k)
        dev = self.mean.device
        self.mean = torch.as_tensor(self._stats64[0], dtype=torch.float32, device=dev)
        self.std = torch.as_tensor(self._stats64[1], dtype=torch.float32, device=dev)
        return out

    def standardize(self, feats):
        x = feats.to(device=self.mean.device, dtype=torch.float32)
        return (x - self.mean) / self.std

    def forward(self, feats, zero_after_standardize: bool = False):
        if feats.dim() != 3 or tuple(feats.shape[1:]) != (self.pos.shape[1], self.mean.shape[0]):
            raise ValueError(f"expected features (B, {self.pos.shape[1]}, {self.mean.shape[0]}), got {tuple(feats.shape)}")
        x = self.standardize(feats)
        if zero_after_standardize:          # A5 (i), report-only: the projector's input set to zero after S2
            x = torch.zeros_like(x)
        w = self.mlp[0].weight
        return self.mlp(x.to(dtype=w.dtype)) + self.pos


def feature_stats(cfg: dict) -> dict:
    """S2's 384 fixed numbers from audio.features.standardize: the stats file (JSON {"mean": [...], "std": [...]}, one
    value per feature, ours), refused unless its sha256 equals stats_sha256; a std below min_std set to 1, as the
    encoder check's readout.Standardizer (../2026-12-03-encoder-check/src/readout.py line 201)."""
    import json
    import stopa_common as C
    fc = cfg["audio"]["features"]
    sc = fc["standardize"]
    want = sc.get("stats_sha256")
    if not isinstance(want, str) or want == "pending" or len(want) != 64:
        raise RuntimeError(f"audio.features.standardize.stats_sha256 is not set ({want!r})")
    try:
        path = C.exp_path(sc["stats_file"])
    except ValueError as exc:
        raise RuntimeError(str(exc)) from None
    got = C.sha256_file(path)
    if got != want:
        raise RuntimeError(f"{path}: sha256 {got}, the config says {want}")
    d = json.loads(path.read_text(encoding="utf-8"))
    # PR #186 review: the stats must come from the ids the run trains on. A config that names train ids
    # (config-train.yaml) must match the stats file's own train_ids_sha256; one that names none (the Mac tests' small
    # configs) has nothing to compare and is noted as unchecked.
    t = cfg.get("train") or {}
    cfg_ids = t.get("train_ids_sha256") if "train_ids_sha256" in t else None
    if cfg_ids is not None:
        if d.get("train_ids_sha256") != cfg_ids:
            raise RuntimeError(f"{path}: computed over train ids {d.get('train_ids_sha256')}, the config trains on "
                               f"{cfg_ids} (stats and split disagree)")
        ids_check = "equal"
    else:
        ids_check = "not checked: the config names no train ids"
    dim = int(fc["dim"])
    mean = np.asarray(d["mean"], dtype=np.float64)
    std = np.asarray(d["std"], dtype=np.float64)
    if mean.shape != (dim,) or std.shape != (dim,):
        raise RuntimeError(f"{path}: mean and std must have {dim} values, got {mean.shape} and {std.shape}")
    if not (np.isfinite(mean).all() and np.isfinite(std).all()):
        raise RuntimeError(f"{path}: non-finite statistics")
    min_std = float(sc["min_std"])
    guarded = np.where(std < min_std, 1.0, std)
    return {"mean": mean, "std": guarded, "n_guarded": int((std < min_std).sum()), "file": str(path), "sha256": got,
            "train_ids_sha256": d.get("train_ids_sha256"), "train_ids_check": ids_check}


def features_configured(cfg: dict) -> bool:
    return bool((cfg.get("audio") or {}).get("features"))


class AudioCrossAttention(nn.Module):
    """S3-3: cross-attention from the block's tokens to the projected audio tokens. Layer norm on the query side (like
    the block's norm3 when cross_attn_norm is on), q/k RMS norms (like the release's cross-attention), and an output
    projection initialised to zero, so the block's output is exactly the released one at step 0."""

    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6, qk_norm: bool = True, zero_init: bool = True):
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads, self.head_dim = num_heads, dim // num_heads
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=True)
        # names to_q/to_k/to_v/to_out (not q/k/v/o) so no LoRA target pattern can ever match them
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.to_out = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps) if qk_norm else nn.Identity()
        self.norm_k = RMSNorm(dim, eps) if qk_norm else nn.Identity()
        if zero_init:
            nn.init.zeros_(self.to_out.weight)
            nn.init.zeros_(self.to_out.bias)
        self._ctx: Optional[AudioContext] = None   # plain attribute, set by install_audio

    def attend(self, x, ctx):
        b, L, _ = x.shape
        h, d = self.num_heads, self.head_dim
        ctx = ctx.to(dtype=self.to_k.weight.dtype)
        q = self.norm_q(self.to_q(self.norm(x))).view(b, L, h, d).transpose(1, 2)
        k = self.norm_k(self.to_k(ctx)).view(b, -1, h, d).transpose(1, 2)
        v = self.to_v(ctx).view(b, -1, h, d).transpose(1, 2)
        if q.dtype != k.dtype:  # norms may return float32 under autocast
            k, v = k.to(q.dtype), v.to(q.dtype)
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, L, h * d)
        return self.to_out(out)

    def add_to(self, x):
        """x + present * attend(x, audio). With no audio context set, x itself (the released computation)."""
        c = self._ctx
        if c is None or c.tokens is None:
            return x
        tokens, present = c.tokens, c.present
        if x.shape[0] != tokens.shape[0]:
            # a batch stacked from copies of the samples (e.g. guidance branches torch.cat-ed along the batch): the
            # same audio for each copy, in the same sample order. Not used in training; speculative for inference.
            if x.shape[0] % tokens.shape[0]:
                raise ValueError(f"block batch {x.shape[0]} is not a multiple of the audio batch {tokens.shape[0]}")
            r = x.shape[0] // tokens.shape[0]
            tokens = tokens.repeat(r, 1, 1)
            present = None if present is None else present.repeat(r)
        a = self.attend(x, tokens)
        if present is not None:
            a = a * present.to(device=a.device, dtype=a.dtype).view(-1, 1, 1)
        return x + a


def stopa_block_forward(self, x, e, freqs, freqs_action, freqs_state, action_register_length, context,
                        kv_cache=None, crossattn_cache=None, current_start_frame: int = 0, is_tf: bool = True,
                        past_obs_seq_len=None):
    # ---- copied from CausalWanAttentionBlock.forward (WNM-3D 7fe2d5f, wan_video_dit_action_casual_chunk.py 1589-1617)
    e = (self.modulation.unsqueeze(1) + e).chunk(6, dim=2)
    L = x.shape[1]
    aligned = []
    for part in e:
        L_e = part.shape[1]
        if L_e == L:
            aligned.append(part)
        elif L_e >= L:
            aligned.append(part[:, :L])
        else:
            repeat = (L + L_e - 1) // L_e
            aligned.append(part.repeat_interleave(repeat, dim=1)[:, :L])
    e = tuple(aligned)
    y, updated_kv_cache = self.self_attn(
        x=(self.norm1(x) * (1 + e[1].squeeze(2)) + e[0].squeeze(2)),
        freqs=freqs,
        freqs_action=freqs_action,
        freqs_state=freqs_state,
        action_register_length=action_register_length,
        kv_cache=kv_cache,
        is_tf=is_tf,
        current_start_frame=current_start_frame,
        past_obs_seq_len=past_obs_seq_len,
    )
    x = x + (y * e[2].squeeze(2))
    # ---- released lines 1620-1626 (cross_attn_ffn inlined), with ours inserted after the cross-attention
    x = x + self.cross_attn(self.norm3(x), context)
    x = self.stopa_audio_attn.add_to(x)          # ours (S3-3)
    y = self.ffn((self.norm2(x) * (1 + e[4].squeeze(2)) + e[3].squeeze(2)))
    x = x + (y * e[5].squeeze(2))
    return x, updated_kv_cache


class AudioBranch(nn.Module):
    """Holds the projector (a registered module, so it is saved and trained) and the shared context."""

    def __init__(self, in_dim: int, dim: int, n_tokens: int, hidden: Optional[int] = None):
        super().__init__()
        self.projector = AudioProjector(in_dim, dim, n_tokens, hidden)
        self.ctx = AudioContext()
        self.require = False          # training: a batch without the audio keys is an error
        self.zero_feats = False       # A5 (i), measurement only: the feature projector's input zeroed after S2
        self.first_inputs = None      # dtype and device of the first batch's T1 tokens and features (as they arrive)
        self.feature_stats = None     # the stats file's record when audio.features is installed
        self.train_split = None       # config train.split, written into saved trainable files
        self.counts = {"forwards_with_audio": 0, "forwards_without_audio": 0, "samples": 0, "samples_dropped": 0}

    def add_feature_projector(self, in_dim: int, dim: int, n_tokens: int, mean, std, hidden=None) -> None:
        """The training build's second stream (registered as stopa_audio.feat_projector)."""
        self.feat_projector = FeatureProjector(in_dim, dim, n_tokens, mean, std, hidden)

    def set_from_batch(self, action_input) -> str:
        """Pop the stop A keys from the batch and set the context. Returns which condition was set. With the feature
        projector installed, a batch with T1 tokens must carry the features too (and features without tokens are an
        error); without it, a batch carrying features is refused (it would be ignored silently otherwise)."""
        tokens = action_input.pop(KEY_TOKENS, None)
        action_input.pop(KEY_SWAPPED, None)
        present = action_input.pop(KEY_PRESENT, None)
        feats = action_input.pop(KEY_FEATS, None)
        action_input.pop(KEY_FEATS_SWAPPED, None)
        fp = getattr(self, "feat_projector", None)
        if feats is not None and fp is None:
            raise RuntimeError("a batch with stopa_audio_feats, but the model has no feature projector "
                               "(the config has no audio.features)")
        if tokens is None:
            if feats is not None:
                raise RuntimeError("a batch with stopa_audio_feats but without stopa_audio_tokens")
            if self.require:
                raise RuntimeError("stop A: a batch without stopa_audio_tokens (the data hook did not run)")
            self.ctx.clear()
            self.counts["forwards_without_audio"] += 1
            return "none"
        if fp is not None and feats is None:
            raise RuntimeError("a batch with stopa_audio_tokens but without stopa_audio_feats (features configured)")
        if self.first_inputs is None:
            self.first_inputs = {"tokens": {"dtype": str(tokens.dtype), "device": str(tokens.device)},
                                 "feats": None if feats is None else {"dtype": str(feats.dtype),
                                                                      "device": str(feats.device)}}
        w = self.projector.mlp[0].weight
        proj = self.projector(tokens.to(device=w.device, dtype=w.dtype))
        if fp is not None:
            if feats.shape[0] != proj.shape[0]:
                raise ValueError(f"features batch {feats.shape[0]} differs from the tokens batch {proj.shape[0]}")
            pf = fp(feats, zero_after_standardize=self.zero_feats)
            proj = torch.cat([proj, pf.to(dtype=proj.dtype)], dim=1)   # T1's 10 tokens, then the features' 10
        if present is not None:
            present = present.to(device=w.device).reshape(-1)
            if present.shape[0] != proj.shape[0]:
                raise ValueError("audio_present does not match the batch")
        self.ctx.set(proj, present)
        self.counts["forwards_with_audio"] += 1
        self.counts["samples"] += int(proj.shape[0])
        if present is not None:
            self.counts["samples_dropped"] += int((present == 0).sum().item())
        return "audio"


# ============================================================================================ install
def core_model(action_head):
    """The CausalWanModel inside the action head (through peft's wrapper when LoRA is on)."""
    m = action_head.model
    return m.get_base_model() if hasattr(m, "get_base_model") else m


def lora_target_names(core, targets) -> list:
    """Full names of the nn.Linear modules in core that LoRA goes on: blocks.<i>.<target> for each target in the
    config list (e.g. self_attn.q, cross_attn.o). k_img and v_img of the cross-attention are not in the list."""
    pat = re.compile(r"blocks\.\d+\.(" + "|".join(re.escape(t) for t in targets) + r")")
    return [n for n, m in core.named_modules() if isinstance(m, nn.Linear) and pat.fullmatch(n)]


def strip_peft(name: str) -> str:
    return name[len(PEFT_PREFIX):] if name.startswith(PEFT_PREFIX) else name


def apply_lora(action_head, cfg: dict) -> list:
    """Calls the release's add_lora_to_model with an explicit list of full module names (exact matches under any peft
    matching rule), then checks that exactly those modules carry LoRA."""
    lc = cfg["lora"]
    core = core_model(action_head)
    names = lora_target_names(core, lc["targets"])
    want = int(lc["expected_n_modules"])
    if len(names) != want:
        raise RuntimeError(f"LoRA targets: found {len(names)} modules, config expects {want}")
    action_head.model = action_head.add_lora_to_model(
        action_head.model, lora_rank=int(lc["rank"]), lora_alpha=int(lc["alpha"]),
        lora_target_modules=",".join(names), init_lora_weights=str(lc["init"]))
    wrapped = sorted(strip_peft(n) for n, m in action_head.model.named_modules()
                     if hasattr(m, "lora_A") and not isinstance(m, (nn.ModuleDict, nn.ParameterDict)))
    if wrapped != sorted(names):
        extra = sorted(set(wrapped) - set(names))[:5]
        miss = sorted(set(names) - set(wrapped))[:5]
        raise RuntimeError(f"LoRA landed on other modules than asked: extra {extra} missing {miss}")
    return names


def audio_blocks(cfg: dict) -> list:
    """The block indices that get an audio cross-attention: audio.cross_attn.blocks, a list of indices or "all"
    (default "all"). Since the owner's decision of 2026-12-05 the config lists TalkVerse's 11 of 30."""
    n = int(cfg["model"]["num_layers"])
    spec = cfg["audio"]["cross_attn"].get("blocks", "all")
    if spec == "all":
        return list(range(n))
    idx = [int(i) for i in spec]
    if not idx or idx != sorted(set(idx)) or idx[0] < 0 or idx[-1] >= n:
        raise ValueError(f"audio.cross_attn.blocks must be sorted unique indices in [0, {n}), got {spec!r}")
    return idx


def install_audio(action_head, cfg: dict) -> AudioBranch:
    """Adds the projector to the action head, one AudioCrossAttention in each listed block (audio_blocks), swaps
    those blocks' forward for stopa_block_forward (the other blocks keep the released forward), and wraps the action
    head's forward and inference entry to read the audio keys."""
    ac, mc = cfg["audio"], cfg["model"]
    core = core_model(action_head)
    dim, heads, n_layers = int(core.dim), int(core.num_heads), int(core.num_layers)
    if (dim, heads, n_layers) != (int(mc["dim"]), int(mc["num_heads"]), int(mc["num_layers"])):
        raise RuntimeError(f"model is {dim} wide, {heads} heads, {n_layers} blocks; config says "
                           f"{mc['dim']}, {mc['num_heads']}, {mc['num_layers']}")
    branch = AudioBranch(int(ac["feature_dim"]), dim, int(ac["n_tokens"]), ac["projector"].get("hidden"))
    ref = next(core.parameters())
    branch.to(device=ref.device, dtype=ref.dtype)
    action_head.stopa_audio = branch
    for i in audio_blocks(cfg):
        block = core.blocks[i]
        att = AudioCrossAttention(dim, heads, eps=float(getattr(block, "eps", 1e-6)),
                                  qk_norm=bool(ac["cross_attn"]["qk_norm"]),
                                  zero_init=bool(ac["cross_attn"]["zero_init_output"]))
        att.to(device=ref.device, dtype=ref.dtype)
        att._ctx = branch.ctx
        block.stopa_audio_attn = att
        block.forward = types.MethodType(stopa_block_forward, block)
    if features_configured(cfg):
        # the training build's second stream, made last (ours), so every module of stop A draws the same random
        # initial values as without it
        fc = cfg["audio"]["features"]
        if int(fc["n_tokens"]) != int(ac["n_tokens"]):
            raise RuntimeError(f"audio.features.n_tokens {fc['n_tokens']} differs from audio.n_tokens {ac['n_tokens']}")
        st = feature_stats(cfg)
        branch.add_feature_projector(int(fc["dim"]), dim, int(fc["n_tokens"]), st["mean"], st["std"],
                                     (fc.get("projector") or {}).get("hidden"))
        branch.feat_projector.to(device=ref.device, dtype=ref.dtype)
        branch.feature_stats = {k: st[k] for k in ("file", "sha256", "n_guarded", "train_ids_sha256", "train_ids_check")}
        branch.train_split = (cfg.get("train") or {}).get("split")
    wrap_head(action_head, branch)
    return branch


def wrap_head(action_head, branch: AudioBranch) -> None:
    if getattr(action_head, "_stopa_wrapped", False):
        raise RuntimeError("action head already wrapped")
    orig_forward = action_head.forward
    orig_infer = action_head.lazy_joint_video_action

    def forward(backbone_output, action_input, *a, **k):
        branch.set_from_batch(action_input)
        return orig_forward(backbone_output, action_input, *a, **k)

    def lazy_joint_video_action(backbone_output, action_input, *a, **k):
        branch.set_from_batch(action_input)
        return orig_infer(backbone_output, action_input, *a, **k)

    action_head.forward = forward
    action_head.lazy_joint_video_action = lazy_joint_video_action
    action_head._stopa_wrapped = True


def require_audio(action_head, on: bool = True) -> None:
    action_head.stopa_audio.require = bool(on)


EXTRA_MODULES = ("state_encoder", "action_encoder", "action_decoder")


def set_trainable(model, action_head, cfg: dict) -> None:
    """S3-2's freeze: nothing trains but LoRA and the audio modules; with train_released_lora_extras the parts the
    released LoRA mode also trains (state and action encoders, action decoder, VGGT geometry adapter) train too."""
    for p in model.parameters():
        p.requires_grad_(False)
    for n, p in action_head.named_parameters():
        if LORA_PARAM.search(n) or n.startswith("stopa_audio.") or ".stopa_audio_attn." in n:
            p.requires_grad_(True)
    extras = cfg["train_released_lora_extras"]
    if extras is True:
        core = core_model(action_head)
        for m in EXTRA_MODULES:
            getattr(core, m).requires_grad_(True)
        if getattr(action_head, "vggt_geometry_adapter", None) is not None:
            action_head.vggt_geometry_adapter.requires_grad_(True)
    elif extras is not False:
        raise SystemExit(f"train_released_lora_extras must be true or false, got {extras!r}")


def group_of(name: str) -> str:
    n = name.split("action_head.", 1)[-1].replace("model." + PEFT_PREFIX, "model.")
    if LORA_PARAM.search(n):
        return "lora"
    if ".stopa_audio_attn." in n:
        return "audio_cross_attention"
    if n.startswith("stopa_audio.feat_projector."):
        return "audio_feature_projector"
    if n.startswith("stopa_audio."):
        return "audio_projector"
    for m in EXTRA_MODULES:
        if n.startswith(f"model.{m}.") or f".{m}." in n:
            return m
    if "vggt_geometry_adapter." in n:
        return "vggt_geometry_adapter"
    return "other"


def trainable_report(model) -> dict:
    """Trainable parameter counts by group, and the bytes the trainable weights take in float32 and bfloat16."""
    groups, total, n_all = {}, 0, 0
    for n, p in model.named_parameters():
        n_all += p.numel()
        if p.requires_grad:
            g = group_of(n)
            groups[g] = groups.get(g, 0) + p.numel()
            total += p.numel()
    return {"trainable_by_group": groups, "trainable_total": total, "all_parameters": n_all,
            "trainable_bytes_float32": 4 * total, "trainable_bytes_bfloat16": 2 * total}


def install(model, cfg: dict) -> dict:
    """The whole stop A change on a loaded WNM3DModel: LoRA first (so no audio module can be a LoRA target), then the
    audio modules, then the freeze. Returns the trainable report and refuses an unexpected trainable group."""
    head = model.action_head
    names = apply_lora(head, cfg)
    install_audio(head, cfg)
    set_trainable(model, head, cfg)
    rep = trainable_report(model)
    allowed = {"lora", "audio_cross_attention", "audio_projector"}
    if features_configured(cfg):
        allowed.add("audio_feature_projector")
    if cfg["train_released_lora_extras"] is True:
        allowed |= set(EXTRA_MODULES) | {"vggt_geometry_adapter"}
    bad = sorted(set(rep["trainable_by_group"]) - allowed)
    if bad:
        raise RuntimeError(f"unexpected trainable groups {bad}: {rep}")
    rep["lora_modules"] = len(names)
    rep["audio_blocks"] = [i for i, b in enumerate(core_model(head).blocks) if hasattr(b, "stopa_audio_attn")]
    if rep["audio_blocks"] != audio_blocks(cfg):
        raise RuntimeError(f"audio cross-attention in blocks {rep['audio_blocks']}, config asks {audio_blocks(cfg)}")
    rep["lora_first_last"] = [names[0], names[-1]]
    rep["train_released_lora_extras"] = cfg["train_released_lora_extras"]
    if features_configured(cfg):
        rep["feature_stats"] = dict(head.stopa_audio.feature_stats)
        if "audio_feature_projector" not in rep["trainable_by_group"]:
            raise RuntimeError("audio.features is configured but the feature projector is not trainable")
    return rep


def expected_trainable(cfg: dict, extras_counts: Optional[dict] = None) -> dict:
    """Arithmetic count of the trainable parameters from the config alone (for the report and the quote)."""
    d, n_l, r = int(cfg["model"]["dim"]), int(cfg["model"]["num_layers"]), int(cfg["lora"]["rank"])
    n_audio = len(audio_blocks(cfg))
    ac = cfg["audio"]
    fdim, nt = int(ac["feature_dim"]), int(ac["n_tokens"])
    hid = int(ac["projector"].get("hidden") or d)
    lora = len(cfg["lora"]["targets"]) * n_l * r * (d + d)
    proj = (fdim * hid + hid) + (hid * d + d) + nt * d
    per_block = 4 * (d * d + d) + 2 * d + (2 * d if ac["cross_attn"]["qk_norm"] else 0)
    out = {"lora": lora, "audio_projector": proj, "audio_cross_attention": n_audio * per_block}
    if features_configured(cfg):
        fc = ac["features"]
        fd, fnt = int(fc["dim"]), int(fc["n_tokens"])
        fh = int((fc.get("projector") or {}).get("hidden") or d)
        out["audio_feature_projector"] = (fd * fh + fh) + (fh * d + d) + fnt * d
    if extras_counts:
        out.update(extras_counts)
    out["total"] = sum(out.values())
    return out


# ============================================================================================ data side
def drop_audio(epoch: int, index: int, seed: int, rate: float) -> bool:
    """O8 (a): whether sample (epoch, index) has its audio branch zeroed. A pure function of the four values, so it is
    the same in every data loader worker and on a rerun."""
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, int(epoch) & 0xFFFFFFFF, int(index) & 0xFFFFFFFF, 0x5A0D])
    return bool(rng.random() < float(rate))


STORE_KEYS = {1: ("tokens", "tokens_swapped"), 2: ("tokens", "tokens_swapped", "feats", "feats_swapped")}


def store_format(cfg: dict) -> int:
    """audio.store.format (1 when the config has no audio.store, stop A's). Format 2 goes with audio.features and only
    with it."""
    fmt = int(((cfg.get("audio") or {}).get("store") or {}).get("format", 1))
    if fmt not in STORE_KEYS:
        raise ValueError(f"unknown audio.store.format {fmt}")
    if (fmt == 2) != features_configured(cfg):
        raise ValueError("audio.store.format 2 needs audio.features, and audio.features needs format 2")
    return fmt


class AudioStore:
    """Per-episode audio inputs, one <root>/<scene>_<trajectory>.npz per episode, one row per frame the converter kept.
    Format 1 (stop A, stopa_audio.py features): tokens and tokens_swapped, float32 (n_kept, 10, 768). Format 2 (the
    training build, amendment 2026-12-07): the same plus feats and feats_swapped, float32 (n_kept, 10, 192), RAW
    (the model standardises them)."""

    def __init__(self, root, fmt: int = 1):
        from pathlib import Path
        if int(fmt) not in STORE_KEYS:
            raise ValueError(f"unknown store format {fmt}")
        self.root = Path(root)
        self.fmt = int(fmt)
        self._ep = {}
        self._cache = {}

    def _keys_for(self, dataset):
        path = str(getattr(dataset, "dataset_path"))
        if path not in self._ep:
            import stopa_common as C
            self._ep[path] = {int(r["episode_index"]): r for r in C.converted_episodes(f"{path}/meta")}
        return self._ep[path]

    def path(self, key: str):
        return self.root / f"{key}.npz"

    def episode(self, key: str) -> dict:
        if key not in self._cache:
            with np.load(self.path(key)) as z:
                ep = {"intact": np.asarray(z["tokens"], dtype=np.float32),
                      "swapped": np.asarray(z["tokens_swapped"], dtype=np.float32)}
                if self.fmt == 2:
                    ep["feats"] = np.asarray(z["feats"], dtype=np.float32)
                    ep["feats_swapped"] = np.asarray(z["feats_swapped"], dtype=np.float32)
            rows = {k: v.shape[0] for k, v in ep.items()}
            if len(set(rows.values())) != 1:
                raise RuntimeError(f"{key}: the arrays have different row counts {rows}")
            self._cache[key] = ep
        return self._cache[key]

    def tokens(self, dataset, trajectory_id, step_index) -> dict:
        row = self._keys_for(dataset)[int(trajectory_id)]
        ep = self.episode(row["key"])
        n = ep["intact"].shape[0]
        if n != int(row["length"]):
            raise RuntimeError(f"{row['key']}: {n} audio rows, the converted episode has {row['length']} frames")
        s = int(step_index)
        if not 0 <= s < n:
            raise IndexError(f"{row['key']}: step {s} outside 0..{n - 1}")
        return {k: v[s] for k, v in ep.items()}


def preflight_store(store: AudioStore, episodes: dict, token_shape=(10, 768), feat_shape=(10, 192)) -> dict:
    """Checks every episode a run will sample before training starts (ours; so a bad join fails in seconds, not hours):
    episodes = {episode id: converted episode length}. For each: the file exists and holds the store format's arrays,
    each float32 of shape (length, *token_shape) or (length, *feat_shape), every value finite. Reads each file once and
    does not fill the store's cache. Returns {"ok", "n_episodes", "n_rows", "failures": [{"episode", "why"}]}."""
    shapes = {"tokens": tuple(token_shape), "tokens_swapped": tuple(token_shape),
              "feats": tuple(feat_shape), "feats_swapped": tuple(feat_shape)}
    failures, n_rows = [], 0
    for key in sorted(episodes):
        length = int(episodes[key])
        p = store.path(key)
        if not p.exists():
            failures.append({"episode": key, "why": f"no file {p.name}"})
            continue
        why = []
        try:
            with np.load(p) as z:
                have = set(z.files)
                for name in STORE_KEYS[store.fmt]:
                    if name not in have:
                        why.append(f"{name} missing")
                        continue
                    a = z[name]
                    if a.dtype != np.float32:
                        why.append(f"{name} dtype {a.dtype}, not float32")
                    if a.ndim != 3 or tuple(a.shape[1:]) != shapes[name]:
                        why.append(f"{name} shape {a.shape}, expected (n, {', '.join(map(str, shapes[name]))})")
                    elif a.shape[0] != length:
                        why.append(f"{name} has {a.shape[0]} rows, the converted episode has {length} frames")
                    if not np.isfinite(a).all():
                        why.append(f"{name} has {int((~np.isfinite(a)).sum())} non-finite values")
        except Exception as exc:  # noqa: BLE001 - an unreadable file is a failure of the join
            why.append(f"unreadable: {exc!r}")
        if why:
            failures.append({"episode": key, "why": "; ".join(why)})
        else:
            n_rows += length
    return {"ok": not failures and bool(episodes), "format": store.fmt, "n_episodes": len(episodes),
            "n_rows": n_rows, "failures": failures}


def store_shapes(cfg: dict) -> dict:
    """The per-row shapes the store must hold under this config (for preflight_store)."""
    ac = cfg["audio"]
    out = {"token_shape": (int(ac["n_tokens"]), int(ac["feature_dim"]))}
    if features_configured(cfg):
        fc = ac["features"]
        out["feat_shape"] = (int(fc["n_tokens"]), int(fc["dim"]))
    return out


def audio_branch_of(model):
    """The installed AudioBranch of a model (or of an action head), or None."""
    for m in model.modules():
        if isinstance(m, AudioBranch):
            return m
    return None


def trainable_metadata(model) -> dict:
    """The safetensors metadata of a saved trainable file (ours, PR #186 review): the sha256 of the S2 stats file the
    model was installed with and config train.split, so a file cannot be loaded later with other scaling numbers.
    Strings only (safetensors metadata); empty values when the model has no feature projector."""
    b = audio_branch_of(model)
    st = (b.feature_stats or {}) if b is not None else {}
    split = b.train_split if b is not None else None
    return {"stopa_stats_sha256": str(st.get("sha256") or ""), "stopa_train_split": str(split or "")}


def save_trainable(model, path) -> dict:
    """The parameters with requires_grad, by their names in model.named_parameters(), into one safetensors file: what
    the release's save_model with save_lora_only keeps, plus trainable_metadata (the Mac tests' stand-in; the training
    run's periodic saver is stopa_runtime.save_trainable, which writes the same metadata)."""
    from safetensors.torch import save_file
    sd = {n: p.detach().contiguous().cpu() for n, p in model.named_parameters() if p.requires_grad}
    save_file(sd, str(path), metadata=trainable_metadata(model))
    return {"n_tensors": len(sd), "n_parameters": int(sum(t.numel() for t in sd.values()))}


def load_trainable_strict(model, path) -> dict:
    """A saved trainable file into an installed model, strictly (ours): every trainable parameter of the model has a
    tensor of its shape in the file, and the file holds nothing else. Buffers (the feature standardisation) are not
    expected: install rebuilds them from the config. The file's metadata (trainable_metadata) must name the same S2
    stats sha256 as the installed model; a file without that entry (the release's own final save by save_model, whose
    metadata we have not read; recalled: safetensors written by save_pretrained carry only {"format": "pt"}) is
    accepted with a note in the report. Returns the counts, the metadata and the file's sha256."""
    from safetensors import safe_open
    from safetensors.torch import load_file
    import stopa_common as C
    with safe_open(str(path), "pt") as fh:
        meta = dict(fh.metadata() or {})
    have = trainable_metadata(model)
    if "stopa_stats_sha256" in meta:
        if meta["stopa_stats_sha256"] != have["stopa_stats_sha256"]:
            raise RuntimeError(f"{path}: trained with S2 stats {meta['stopa_stats_sha256'] or 'none'}, the installed "
                               f"model uses {have['stopa_stats_sha256'] or 'none'}")
        meta_note = "stats sha256 equal"
    else:
        meta_note = "no stopa metadata (e.g. the release's own final save): stats sha256 not checked from the file"
    sd = load_file(str(path))
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    missing = sorted(set(params) - set(sd))
    extra = sorted(set(sd) - set(params))
    if missing or extra:
        raise RuntimeError(f"{path}: missing {len(missing)} trainable keys {missing[:5]}, "
                           f"{len(extra)} unexpected keys {extra[:5]}")
    bad = sorted(n for n in sd if tuple(sd[n].shape) != tuple(params[n].shape))
    if bad:
        raise RuntimeError(f"{path}: shape differs for {bad[:5]}")
    with torch.no_grad():
        for n, p in params.items():
            p.copy_(sd[n].to(device=p.device, dtype=p.dtype))
    groups = {}
    for n, t in sd.items():
        g = group_of(n)
        groups[g] = groups.get(g, 0) + t.numel()
    return {"file": str(path), "sha256": C.sha256_file(path), "n_tensors": len(sd),
            "n_parameters": int(sum(t.numel() for t in sd.values())), "by_group": groups,
            "metadata": meta, "metadata_check": meta_note}


def install_data_hook(mixture_cls, store: AudioStore, drop_rate: float, drop_seed: int, with_swapped: bool = False,
                      heldout=None):
    """Wrap the mixture dataset's __getitem__ (class level, so data loader workers inherit it) to add the audio keys
    of the step the release sampled. sample_step is a pure function of (epoch, index, seed) in training and of the
    index otherwise (lerobot.py 779 to 848), so calling it again returns the step the original __getitem__ used.
    heldout (ours, PR #186 review): ids that must never be trained on; a row of one of them in training mode is an
    error, whatever path the release's sampler took to it (the sampling weights are the first guard, this the second).
    Outside training mode (M0's measurement on the held-out ids) they are served."""
    heldout = frozenset(heldout) if heldout is not None else None
    if getattr(mixture_cls, "_stopa_hooked", False):
        raise RuntimeError("data hook already installed")
    orig = mixture_cls.__getitem__

    def __getitem__(self, index):
        out = orig(self, index)
        dataset, trajectory_id, step_index = self.sample_step(index)
        training = bool(getattr(self, "training", False))
        if heldout is not None and training:
            key = store._keys_for(dataset)[int(trajectory_id)]["key"]
            if key in heldout:
                raise RuntimeError(f"a held-out episode was drawn in training: {key} (index {index})")
        tok = store.tokens(dataset, trajectory_id, step_index)
        out[KEY_TOKENS] = tok["intact"]
        if with_swapped:
            out[KEY_SWAPPED] = tok["swapped"]
        if "feats" in tok:                        # store format 2: the raw features beside T1
            out[KEY_FEATS] = tok["feats"]
            if with_swapped:
                out[KEY_FEATS_SWAPPED] = tok["feats_swapped"]
        dropped = training and drop_audio(getattr(self, "epoch", 0), index, drop_seed, drop_rate)
        out[KEY_PRESENT] = np.asarray(0.0 if dropped else 1.0, dtype=np.float32)
        return out

    mixture_cls.__getitem__ = __getitem__
    mixture_cls._stopa_hooked = True
    mixture_cls._stopa_orig_getitem = orig


def install_statistics_record(cls) -> None:
    if "_stopa_statistics_recorded" in cls.__dict__:
        return
    load = cls._load_or_compute_statistics

    def _load_or_compute_statistics(self):
        saved = Path(self.dataset_path) / STATISTICS_FILE
        if saved.exists():
            raise RuntimeError(f"{saved} is already there, and it does not say from how many episodes it was made")
        path_of, actions, now, used = self.get_parquet_path, self._compute_navigation_actions, [None], set()

        def get_parquet_path(episode):
            now[0] = int(episode)
            return path_of(episode)

        def compute_navigation_actions(*a, **k):
            used.add(now[0])
            return actions(*a, **k)

        self.get_parquet_path, self._compute_navigation_actions = get_parquet_path, compute_navigation_actions
        try:
            stats = load(self)
        finally:
            del self.get_parquet_path, self._compute_navigation_actions
            saved.unlink(missing_ok=True)
        self._stopa_statistics = {"limit": self.max_stats_episodes, "episodes_in_folder": len(self.trajectory_ids), "episodes_used": len(used),
                                  "action": stats["action"]["nav_delta"]}
        return stats

    cls._load_or_compute_statistics = _load_or_compute_statistics
    cls._stopa_statistics_recorded = True


def install_half_draw(mixture_cls) -> None:
    if hasattr(mixture_cls, "__getitems__"):
        raise RuntimeError(f"{mixture_cls.__name__} already has __getitems__")
    orig = mixture_cls.sample_step

    def sample_step(self, index):
        halves = getattr(self, "_stopa_halves", None)
        if halves is None or not getattr(self, "training", False):
            return orig(self, index)
        half = getattr(self, "_stopa_half", None)
        if half is None:
            raise RuntimeError("half_and_half: a training row was asked for outside a batch, so its half is not known")
        both = self._trajectory_sampling_weights
        self._trajectory_sampling_weights = [halves["weights"][half]]
        try:
            out = orig(self, index)
        finally:
            self._trajectory_sampling_weights = both
        if int(out[1]) not in halves["trajectories"][half]:
            raise RuntimeError(f"half_and_half: trajectory {out[1]} was drawn, not of half {half}")
        return out

    def __getitems__(self, indices):
        if not getattr(self, "training", False):
            return [self[i] for i in indices]
        rows = []
        try:
            for place, i in enumerate(indices):
                self._stopa_half = (int(indices[0]) + place) % 2
                rows.append(self[i])
        finally:
            self._stopa_half = None
        return rows

    mixture_cls.sample_step = sample_step
    mixture_cls.__getitems__ = __getitems__


def rebalance_by_visibility(weights, visible) -> np.ndarray:
    """Sampling switch 'rebalance_visibility' (ours, pending the owner): scale trajectory sampling weights so that
    visible-start and not-visible-start episodes each get half of the probability, keeping the release's relative
    weights inside each group."""
    w = np.asarray(weights, dtype=np.float64)
    v = np.asarray(visible, dtype=bool)
    if w.shape != v.shape:
        raise ValueError("weights and visibility differ in length")
    if v.all() or (~v).all():
        raise ValueError("rebalancing needs both visible and not-visible episodes")
    out = np.where(v, 0.5 * w / w[v].sum(), 0.5 * w / w[~v].sum())
    return out / out.sum()
