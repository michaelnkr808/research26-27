"""Two-card layer split for the FastWAMJoint that proxy_wam.build_model makes (an option, off by default; used by
pretrained_train.py and pretrained_sizing.py through --split-devices and --split-layer).

Layout (the planning lead's split, 2026-12-10): the model is built and loaded on the first device as before; apply()
then moves layer pairs k.. (video_expert.blocks[k:] and action_expert.blocks[k:], the same modules MoT runs; video block
i and action block i always on the same card) and both output heads (video_expert.head, action_expert.head) to the
second device. Every embedding (patch, text, time, action encoder, proprio encoder) and layer pairs 0..k-1 stay on the
first device, and so do the batch, the draws and the loss. --split-layer N/2 is the even split: 8 at 16 layers (0-7 /
8-15), 4 at 8 layers (0-3 / 4-7).

Forward: apply() replaces mot.forward_joint_core on this one MoT instance with _forward_joint_core below, a copy of
Fast-WAM 7faa711's MoT.forward_joint_core training loop (mot.py:665-701, compile_training_layers off, which build_model
leaves off and apply() checks) that calls the same MoT._forward_joint_layer for every layer, in the same order; and it
wraps video_expert.post and action_expert.post (wan_video_dit.py:722-731, action_dit.py:329-331) on these instances.
Tensors cross cards at two points only: before layer k, the video and action tokens and the tensors every layer shares
(RoPE freqs, both experts' t_mod, both contexts and context masks, the joint attention mask) are copied to the second
device once; at the heads, the video head's time embedding t is copied to the second device, and the two predictions
are copied back to the first device, where the loss is computed as before. Each copy is Tensor.to, so autograd carries
the gradients back across the same copies. Nothing inside Fast-WAM is changed.

Clip: clip_grad_norm_() is torch 2.7.1's clip_grad_norm_ (torch/nn/utils/clip_grad.py) with one change: the per-tensor
gradient norms are stacked in parameter order before the total norm is taken, as on one device, instead of grouped by
device. Per-tensor norms are computed per device group by the same calls torch uses (torch._foreach_norm where
supported, else torch.linalg.vector_norm), the total norm is ONE norm over the gradients of both cards, and the scaling
is torch's own clip_grads_with_norm_ (the coefficient copied to each card).

Checkpoints: state_dict keys, shapes and dtypes are those of the one-device model; a tensor saved from the second card
carries that device in the file, and every loader in this repo reads with map_location="cpu".
"""

import types
from typing import NamedTuple

import torch
from torch.utils._foreach_utils import _group_tensors_by_device_and_dtype, _has_foreach_support


class Split(NamedTuple):
    layer: int
    first: torch.device
    second: torch.device


def _norm_device(d):
    d = torch.device(d)
    return torch.device(d.type, 0) if d.type == "cuda" and d.index is None else d


def parse(devices, layer, n_layers):
    """--split-devices and --split-layer to a Split, or None when both are None (the option is off). Raises ValueError
    for: only one of the two given; not exactly two devices; devices of different types or of a type other than cuda
    and cpu; a cuda device without an index or the same card twice; a split
    layer that is not an integer in 1..n_layers-1 (both cards must hold at least one layer of each expert). cpu,cpu is
    the CPU test layout (both halves on the CPU). Touches no CUDA state (the sizing launcher's parent process calls it);
    check_cards() does the checks that need CUDA, in the processes that use the cards."""
    if devices is None and layer is None:
        return None
    if devices is None or layer is None:
        raise ValueError(f"--split-devices ({devices!r}) and --split-layer ({layer!r}) go together: give both or neither")
    parts = [p.strip() for p in str(devices).split(",")]
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"--split-devices {devices!r}: expected two devices, e.g. cuda:0,cuda:1")
    d0, d1 = torch.device(parts[0]), torch.device(parts[1])
    if d0.type != d1.type or d0.type not in ("cuda", "cpu"):
        raise ValueError(f"--split-devices {devices!r}: expected two cuda devices (or cpu,cpu for tests)")
    if d0.type == "cuda":
        if d0.index is None or d1.index is None:
            raise ValueError(f"--split-devices {devices!r}: give each card's index, e.g. cuda:0,cuda:1")
        if d0 == d1:
            raise ValueError(f"--split-devices {devices!r}: the same card twice")
    if isinstance(layer, bool) or int(layer) != layer or not 1 <= int(layer) <= n_layers - 1:
        raise ValueError(f"--split-layer {layer!r}: expected an integer in 1..{n_layers - 1} for {n_layers} layers")
    return Split(int(layer), d0, d1)


def check_cards(split):
    """In a process that uses the cards: raises ValueError if this process does not see both cards or their names
    differ (one comparison never mixes card types); then copy_check(). Nothing to check on cpu,cpu but the copy check."""
    if split.first.type == "cuda":
        n = torch.cuda.device_count()
        if max(split.first.index, split.second.index) >= n:
            raise ValueError(f"split devices {split.first},{split.second}: this process sees {n} CUDA device(s)")
        names = [torch.cuda.get_device_properties(d).name for d in (split.first, split.second)]
        if names[0] != names[1]:
            raise ValueError(f"split devices {split.first},{split.second}: the two cards differ "
                             f"({names[0]!r}, {names[1]!r})")
    copy_check(split)


def copy_check(split, numel=1 << 20):
    """Copies a fixed non-trivial fp32 tensor (seeded normal values plus 0, -0, inf and -inf) first card -> second -> first,
    and second -> first -> second, with the transfer the split uses, and raises RuntimeError unless every copy is
    bit-equal to its source (some hosts corrupt card-to-card copies without an error). On cpu,cpu the copies are
    no-ops and the check passes."""
    g = torch.Generator().manual_seed(12345)
    host = torch.randn(numel, generator=g)
    host[:4] = torch.tensor([0.0, -0.0, float("inf"), -float("inf")])
    for a, b in ((split.first, split.second), (split.second, split.first)):
        x = host.to(a)
        y = _move(x, b)
        z = _move(y, a)
        if not (torch.equal(y.cpu(), host) and torch.equal(z, x)
                and torch.equal(torch.signbit(y.cpu()), torch.signbit(host))):
            raise RuntimeError(f"card-to-card copy check failed: {a} -> {b} -> {a} did not return the same bits; "
                               f"this host's copies between the two cards cannot be trusted")
    return True


def check_device(device, split):
    """Raises ValueError unless the run's --device is the split's first device ('cuda' counts as cuda:0)."""
    if _norm_device(device) != split.first:
        raise ValueError(f"--device {device} is not the first split device {split.first}")


def split_of(model):
    return getattr(model, "_two_card_split", None)


def apply(model, split):
    """Move layer pairs split.layer.. and both heads to split.second, route MoT's joint loop through _forward_joint_core
    and the two experts' post through the head wrappers. The model must be a proxy_wam.build_model FastWAMJoint with
    every parameter on split.first. Build the optimizer after this call."""
    mot = model.mot
    video, action = model.video_expert, model.action_expert
    if mot.mixtures["video"] is not video or mot.mixtures["action"] is not action:
        raise ValueError("model.mot does not hold the model's video and action experts")
    if mot.compile_training_layers:
        raise ValueError("the split loop does not support MoT.compile_training_layers")
    n = mot.num_layers
    if not 1 <= split.layer <= n - 1 or len(video.blocks) != n or len(action.blocks) != n:
        raise ValueError(f"split layer {split.layer} for {n} layers")
    if split_of(model) is not None:
        raise ValueError("the model is already split")
    off = [name for name, p in model.named_parameters() if p.device != split.first]
    if off:
        raise ValueError(f"{len(off)} parameters are not on {split.first}: {off[:5]}")
    for blocks in (video.blocks, action.blocks):
        for b in blocks[split.layer:]:
            b.to(split.second)
    video.head.to(split.second)
    action.head.to(split.second)
    mot._two_card_split = split
    mot.forward_joint_core = types.MethodType(_forward_joint_core, mot)
    video.post = _video_post(video.post, split)
    action.post = _action_post(action.post, split)
    model._two_card_split = split
    return model


def second_device_names(model):
    """Parameter names that apply() puts on the second device: layer pairs split.layer.. and both heads."""
    split = split_of(model)
    out = []
    for name, _ in model.named_parameters():
        parts = name.split(".")
        if parts[0] in ("video_expert", "action_expert") and parts[1] == "head":
            out.append(name)
        elif parts[0] in ("video_expert", "action_expert") and parts[1] == "blocks" and int(parts[2]) >= split.layer:
            out.append(name)
    return out


def _video_post(post, split):
    def wrapped(x_tokens, t, f, h, w):
        return _move(post(x_tokens, _move(t, split.second), f, h, w), split.first)
    return wrapped


def _action_post(post, split):
    def wrapped(tokens):
        return _move(post(tokens), split.first)
    return wrapped


def _move(x, device):
    return x.to(device)


def _forward_joint_core(self, video_tokens, action_tokens, video_freqs, action_freqs, video_t_mod, action_t_mod,
                        video_context, video_context_mask, action_context, action_context_mask, attention_mask):
    """MoT.forward_joint_core (Fast-WAM 7faa711, mot.py:665-701) with the inputs of layer split.layer copied to the
    second device; the outputs stay there, for the heads."""
    split = self._two_card_split
    if self.compile_training_layers:
        raise ValueError("the split loop does not support MoT.compile_training_layers")
    shared = {"video_freqs": video_freqs, "action_freqs": action_freqs, "video_t_mod": video_t_mod,
              "action_t_mod": action_t_mod, "video_context": video_context, "video_context_mask": video_context_mask,
              "action_context": action_context, "action_context_mask": action_context_mask,
              "attention_mask": attention_mask}
    x_video = video_tokens
    x_action = action_tokens
    for layer_idx in range(self.num_layers):
        if layer_idx == split.layer:
            x_video, x_action = _move(x_video, split.second), _move(x_action, split.second)
            shared = {k: _move(v, split.second) for k, v in shared.items()}
        x_video, x_action = self._forward_joint_layer(
            video_block=self.mixtures["video"].blocks[layer_idx],
            action_block=self.mixtures["action"].blocks[layer_idx],
            video_tokens=x_video,
            action_tokens=x_action,
            **shared,
        )
    return x_video, x_action


@torch.no_grad()
def clip_grad_norm_(model, max_norm):
    """torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm) over parameters on two devices, with the per-tensor
    norms stacked in parameter order (module docstring). Returns the total norm on the device of the first gradient."""
    params = list(model.parameters())
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return torch.tensor(0.0)
    first = grads[0].device
    norms = [None] * len(grads)
    for (device, _), ([dg], idx) in _group_tensors_by_device_and_dtype([grads], with_indices=True).items():
        ns = torch._foreach_norm(dg, 2.0) if _has_foreach_support(dg, device) else \
            [torch.linalg.vector_norm(g, 2.0) for g in dg]
        for i, v in zip(idx, ns):
            norms[i] = v
    total = torch.linalg.vector_norm(torch.stack([v.to(first) for v in norms]), 2.0)
    torch.nn.utils.clip_grads_with_norm_(params, max_norm, total)
    return total


def devices(split):
    """The two devices, in order."""
    return [split.first, split.second]


def reset_peaks(split, empty_cache=False):
    for d in devices(split):
        if d.type == "cuda":
            if empty_cache:
                with torch.cuda.device(d):
                    torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(d)


def synchronize(split):
    for d in devices(split):
        if d.type == "cuda":
            torch.cuda.synchronize(d)


def peaks(split, kind="reserved"):
    """Peak reserved (or allocated) bytes per device since the last reset, [first, second]; None on a CPU device."""
    f = torch.cuda.max_memory_reserved if kind == "reserved" else torch.cuda.max_memory_allocated
    return [f(d) if d.type == "cuda" else None for d in devices(split)]


def current(split, kind="allocated"):
    """Bytes allocated (or reserved) now per device, [first, second]; None on a CPU device."""
    f = torch.cuda.memory_allocated if kind == "allocated" else torch.cuda.memory_reserved
    return [f(d) if d.type == "cuda" else None for d in devices(split)]


def larger(values):
    """The larger of the per-device values (the binding card), None if none is known."""
    known = [v for v in values if v is not None]
    return max(known) if known else None


def params_per_card(model):
    """Parameter elements per card by the split's plan, [first, second], and how many parameter tensors are not on their
    planned card (0 when apply() placed them)."""
    split = split_of(model)
    second = set(second_device_names(model))
    n, wrong = [0, 0], 0
    for name, p in model.named_parameters():
        i = 1 if name in second else 0
        n[i] += p.numel()
        wrong += p.device != (split.second if i else split.first)
    return {"params_per_card": n, "devices": [str(d) for d in devices(split)], "tensors_off_plan": wrong}


class PlacementProbe:
    """Counts, per block of both experts (at its q projection, which MoT calls once per block per forward) and per
    output head, the calls and the devices seen (input, output, weight). report(n_forwards) removes the hooks and says
    whether every block and head ran exactly n_forwards times, only on its planned card."""

    def __init__(self, model):
        split = split_of(model)
        self.calls, self.handles = {}, []
        for expert in ("video", "action"):
            ex = getattr(model, f"{expert}_expert")
            for i, b in enumerate(ex.blocks):
                self._hook(f"{expert}_expert.blocks.{i}", b.self_attn.q, split.first if i < split.layer else split.second)
            self._hook(f"{expert}_expert.head", ex.head, split.second)

    def _hook(self, key, module, planned):
        entry = self.calls[key] = {"planned": str(planned), "calls": 0, "devices": []}

        def hook(mod, inp, out):
            entry["calls"] += 1
            for d in (inp[0].device, out.device, next(mod.parameters()).device):
                if str(d) not in entry["devices"]:
                    entry["devices"].append(str(d))

        self.handles.append(module.register_forward_hook(hook))

    def report(self, n_forwards):
        for h in self.handles:
            h.remove()
        self.handles = []
        bad = {k: e for k, e in self.calls.items() if e["calls"] != n_forwards or e["devices"] != [e["planned"]]}
        return {"forwards": n_forwards, "modules": self.calls, "all_once_per_forward_on_plan": not bad,
                "off": sorted(bad)}
