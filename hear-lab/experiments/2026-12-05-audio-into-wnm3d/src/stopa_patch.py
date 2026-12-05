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
"""
from __future__ import annotations

import re
import types
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from stopa_common import KEY_PRESENT, KEY_SWAPPED, KEY_TOKENS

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
        self.counts = {"forwards_with_audio": 0, "forwards_without_audio": 0, "samples": 0, "samples_dropped": 0}

    def set_from_batch(self, action_input) -> str:
        """Pop the stop A keys from the batch and set the context. Returns which condition was set."""
        tokens = action_input.pop(KEY_TOKENS, None)
        action_input.pop(KEY_SWAPPED, None)
        present = action_input.pop(KEY_PRESENT, None)
        if tokens is None:
            if self.require:
                raise RuntimeError("stop A: a batch without stopa_audio_tokens (the data hook did not run)")
            self.ctx.clear()
            self.counts["forwards_without_audio"] += 1
            return "none"
        w = self.projector.mlp[0].weight
        proj = self.projector(tokens.to(device=w.device, dtype=w.dtype))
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


class AudioStore:
    """Per-episode T1 tokens written by stopa_audio.py features: <root>/<scene>_<trajectory>.npz with tokens
    (n_kept, 10, 768) and tokens_swapped (same), one row per frame the converter kept."""

    def __init__(self, root):
        from pathlib import Path
        self.root = Path(root)
        self._ep = {}
        self._cache = {}

    def _keys_for(self, dataset):
        path = str(getattr(dataset, "dataset_path"))
        if path not in self._ep:
            import stopa_common as C
            self._ep[path] = {int(r["episode_index"]): r for r in C.converted_episodes(f"{path}/meta")}
        return self._ep[path]

    def episode(self, key: str) -> dict:
        if key not in self._cache:
            with np.load(self.root / f"{key}.npz") as z:
                self._cache[key] = {"intact": np.asarray(z["tokens"], dtype=np.float32),
                                    "swapped": np.asarray(z["tokens_swapped"], dtype=np.float32)}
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
        return {"intact": ep["intact"][s], "swapped": ep["swapped"][s]}


def install_data_hook(mixture_cls, store: AudioStore, drop_rate: float, drop_seed: int, with_swapped: bool = False):
    """Wrap the mixture dataset's __getitem__ (class level, so data loader workers inherit it) to add the audio keys
    of the step the release sampled. sample_step is a pure function of (epoch, index, seed) in training and of the
    index otherwise (lerobot.py 779 to 848), so calling it again returns the step the original __getitem__ used."""
    if getattr(mixture_cls, "_stopa_hooked", False):
        raise RuntimeError("data hook already installed")
    orig = mixture_cls.__getitem__

    def __getitem__(self, index):
        out = orig(self, index)
        dataset, trajectory_id, step_index = self.sample_step(index)
        tok = store.tokens(dataset, trajectory_id, step_index)
        out[KEY_TOKENS] = tok["intact"]
        if with_swapped:
            out[KEY_SWAPPED] = tok["swapped"]
        training = bool(getattr(self, "training", False))
        dropped = training and drop_audio(getattr(self, "epoch", 0), index, drop_seed, drop_rate)
        out[KEY_PRESENT] = np.asarray(0.0 if dropped else 1.0, dtype=np.float32)
        return out

    mixture_cls.__getitem__ = __getitem__
    mixture_cls._stopa_hooked = True
    mixture_cls._stopa_orig_getitem = orig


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
