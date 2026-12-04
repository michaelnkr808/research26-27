"""Feature extraction for the encoder check (decision 004, part 1): the three inputs and the level rule, E1
(MiDashengLM-Spatial) taps T1 to T3, E2 (Spatial-AST) patch and direction-token taps, and the hand-crafted inter-ear
reference. Design: ../PLAN.md ("What the two encoders give", sections 2 to 4); values: ../config.yaml; file formats:
../CODE.md. run_features.py drives this on the machine; test_features.py checks it on the Mac with randomly initialised
small copies of each encoder's real code.

Provenance, part by part (PLAN asks the code to say it):
- Inputs (two_ear, swapped, one_channel): the bring-up's three inputs (PLAN E-S16). The level rule (one gain on both ears to
  -20 dBFS RMS over both ears and the whole file, measured on the 44.1 kHz file each input is made from): ours (E-S5).
- E1: the release's own code at the pinned revision is imported and run unchanged (modeling_midashenglm_spatial.py,
  spatial_audio_encoder.py, processing_midashenglm_spatial.py). Ours: an object that holds only the encoder parts (built
  with the same lines as MiDashengLMSpatialModel.__init__, minus the language model) on which the release's own
  _forward_audio_encoder runs; the weight loader that reads only the encoder's keys from their shards; the hook points
  of PLAN (T1 forward hook on spatial_audio_encoder.norm, chunks put back in time order and trimmed as the model trims
  its joint embedding; T2 forward pre-hook on audio_projector; T3 the return value); the 44.1 kHz -> 16 kHz step runs the
  same torchaudio call as the release processor's _load_audio_faithfully, on the array instead of a file.
- E2: the release's SpatialAST class and its build_AST at the pinned commit. Ours: calling the lines of
  SpatialAST.forward that follow the room-response convolution (our audio is already rendered), 10.0 s windows
  (E-S15), averaging the 8 frequency patches per time step, taking the direction token after the release's doa_norm,
  joining windows in time and averaging the direction token over windows. Resampling with scipy resample_poly to
  32 kHz is its dataset's (data/dataset.py).
- ref: ours throughout (E-S6), at E1's resolution (16 kHz, n_fft 512, hop 160, 64 mel bands with the same mel
  filters as E1's front end: torchaudio melscale_fbanks, htk scale, slaney norm, 0 to 8 kHz).
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.machinery
import importlib.util
import json
import math
import sys
import types
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

INPUTS = ("two_ear", "swapped", "one_channel")
ENCODERS = ("e1", "e2", "ref")
TAPS = {"e1": ("t1", "t2", "t3"), "e2": ("patches", "dirtoken"), "ref": ("ild_ipd", "ild")}
FRAME_TAPS = {"e1": ("t1", "t2", "t3"), "e2": ("patches",), "ref": ("ild_ipd", "ild")}   # dirtoken is clip level


# ============================================================================================ audio, inputs, level rule
def read_wav(path) -> Tuple[np.ndarray, int]:
    """(channels, samples) float32 and the sample rate. Float WAV is read as is; integer WAV is scaled to [-1, 1)."""
    from scipy.io import wavfile
    sr, x = wavfile.read(str(path))
    x = np.asarray(x)
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float64) / float(np.iinfo(x.dtype).max + 1)
    x = x.astype(np.float32)
    x = x[None, :] if x.ndim == 1 else x.T
    return np.ascontiguousarray(x), int(sr)


def write_wav(path, x: np.ndarray, sr: int) -> None:
    from scipy.io import wavfile
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(path), int(sr), np.ascontiguousarray(np.asarray(x, dtype=np.float32).T))


def make_input(two_ear: np.ndarray, kind: str) -> np.ndarray:
    """PLAN section 2 (E-S16): two_ear as rendered (channel 0 = left); swapped = the ears exchanged; one_channel = the
    mean of the ears in both channels."""
    x = np.asarray(two_ear, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] != 2:
        raise ValueError(f"two-ear audio must be (2, T), got {x.shape}")
    if kind == "two_ear":
        return x.copy()
    if kind == "swapped":
        return x[::-1].copy()
    if kind == "one_channel":
        m = x.astype(np.float64).mean(axis=0)
        return np.stack([m, m]).astype(np.float32)
    raise ValueError(kind)


def dbfs(v: float) -> float:
    return 20.0 * math.log10(v) if v > 0 else float("-inf")


def rms_both(x: np.ndarray) -> float:
    """RMS over both channels and the whole file (float64)."""
    return float(np.sqrt(np.mean(np.square(np.asarray(x, dtype=np.float64)))))


def offset_label(offset_db: float) -> str:
    """CODE.md offset folder names: 0, m10, p10."""
    v = float(offset_db)
    if v == 0:
        return "0"
    if v != round(v):
        raise ValueError(f"offset {v} dB has no folder name")
    return ("m" if v < 0 else "p") + str(int(abs(round(v))))


def apply_level_rule(x: np.ndarray, target_dbfs: float, offset_db: float = 0.0) -> Tuple[np.ndarray, dict]:
    """PLAN E-S5 (ours): one gain, the same on both channels, putting the RMS over both channels and the whole file at
    target_dbfs + offset_db. Float out, no clipping. Returns the scaled audio and its gains.jsonl record."""
    x = np.asarray(x, dtype=np.float32)
    r0 = rms_both(x)
    if not np.isfinite(r0) or r0 <= 0:
        raise ValueError("silent or non-finite audio: the level rule has no gain for it")
    want = float(target_dbfs) + float(offset_db)
    gain_db = want - dbfs(r0)
    y = (x.astype(np.float64) * 10.0 ** (gain_db / 20.0)).astype(np.float32)
    r1 = rms_both(y)
    peak = float(np.max(np.abs(y)))
    return y, {"gain_db": gain_db, "rms_before_dbfs": dbfs(r0), "rms_after_dbfs": dbfs(r1), "peak_after": peak,
               "peak_after_dbfs": dbfs(peak), "target_dbfs": want, "offset_db": float(offset_db), "clipped": False}


def readout_subset(uids: Sequence[str], cfg: dict) -> List[str]:
    """Level readout files (config level_rule.readout_n; first by uid order, impl): R1 from set A, R2 from set B, 10 s."""
    import common
    want = {"R1": "test_a", "R2": "test_b"}
    out = []
    for level, n in cfg["level_rule"]["readout_n"].items():
        pick = []
        for u in uids:
            try:
                p = common.parse_uid(u)
            except ValueError:
                continue
            if p["level"] == level and p["set"] == want[level] and p["length_s"] == 10.0:
                pick.append(u)
        pick = sorted(pick)[: int(n)]
        if len(pick) < int(n):
            raise ValueError(f"readout subset: {len(pick)} {level} files, config wants {n}")
        out += pick
    return out


def time_mean(frames: np.ndarray) -> np.ndarray:
    """Pooled feature (config features.pooled: time_mean): the mean over the time axis of a (T, D) array, float32."""
    f = np.asarray(frames)
    if f.ndim != 2 or f.shape[0] < 1:
        raise ValueError(f"frames must be (T >= 1, D), got {f.shape}")
    return f.astype(np.float64).mean(axis=0).astype(np.float32)


def sha256_file(path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def check_sha256(root: Path, pins: Dict[str, str]) -> None:
    bad = sorted(n for n in pins if sha256_file(Path(root) / n) != pins[n])
    if bad:
        raise RuntimeError(f"sha256 differs from the pin for {bad} in {root}")


# ============================================================================================ E1: MiDashengLM-Spatial
class E1Release(types.SimpleNamespace):
    """The release's modules, imported from the code folder as one package (its files use relative imports)."""


def import_e1_release(code_dir, code_sha256: Optional[Dict[str, str]] = None) -> E1Release:
    """Import configuration_, modeling_, processing_midashenglm_spatial.py and spatial_audio_encoder.py from code_dir as a
    package. With code_sha256 (config encoders.e1.code_sha256) every pinned file is checked first."""
    code_dir = Path(code_dir).resolve()
    if code_sha256:
        check_sha256(code_dir, code_sha256)
    name = "midasheng_release_" + hashlib.sha1(str(code_dir).encode()).hexdigest()[:10]
    if name not in sys.modules:
        spec = importlib.machinery.ModuleSpec(name, None, is_package=True)
        pkg = importlib.util.module_from_spec(spec)
        pkg.__path__ = [str(code_dir)]
        sys.modules[name] = pkg
    mod = lambda m: importlib.import_module(f"{name}.{m}")   # noqa: E731
    return E1Release(configuration=mod("configuration_midashenglm_spatial"), sae=mod("spatial_audio_encoder"),
                     modeling=mod("modeling_midashenglm_spatial"), processing=mod("processing_midashenglm_spatial"),
                     code_dir=code_dir)


def e1_config(rel: E1Release, config_json) -> object:
    """MiDashengLMSpatialConfig from the release's config.json."""
    d = json.loads(Path(config_json).read_text(encoding="utf-8"))
    return rel.configuration.MiDashengLMSpatialConfig(**d)


# The release's own methods that the encoder path uses; they run unchanged on E1Encoder.
E1_RELEASE_METHODS = ("_apply_per_channel_bn", "_minimum_audio_samples", "_pad_short_audios", "_forward_audio_encoder")


def build_e1_encoder(rel: E1Release, config):
    """Ours: an nn.Module holding only what MiDashengLMSpatialModel._forward_audio_encoder uses, built with the same lines
    as MiDashengLMSpatialModel.__init__ (modeling_midashenglm_spatial.py) without the text decoder, so its state_dict keys
    are the release's keys minus decoder.* (test_features.py checks this against the release class). The release's own
    _forward_audio_encoder and helpers are attached unchanged."""
    import torch.nn as nn
    M = rel.modeling.MiDashengLMSpatialModel
    sae = rel.sae
    build = rel.modeling._build_dasheng

    class E1Encoder(nn.Module):
        def __init__(self, config):
            super().__init__()
            # -- copied from MiDashengLMSpatialModel.__init__ (release), decoder and token plumbing left out --
            self.audio_channels = config.audio_channels
            self.num_fusions = config.num_fusions
            self.min_audio_duration = config.min_audio_duration
            self.use_encoderattention_mask = True
            sem_transformer = build(config.audio_encoder_config)
            self.audio_encoder = sae.DashengAudioEncoder(transformer=sem_transformer)
            self.conv_downsample = nn.Sequential(
                nn.Conv2d(2, 1, kernel_size=3, padding=1, stride=1),
                nn.BatchNorm2d(1),
                nn.GELU(),
            )
            self.spatial_audio_encoder = build(config.spatial_audio_encoder_config)
            self.front_end_sem = sae.FrontEndFeatureExtractor(feature=config.sem_feature, n_fft=config.audio_encoder_config.n_fft)
            self.front_end_spa = sae.FrontEndFeatureExtractor(feature=config.spa_feature, n_fft=config.audio_encoder_config.n_fft)
            self.audio_scalar_sem = nn.BatchNorm2d(config.audio_encoder_config.n_mels)
            self.audio_scalar_spa = nn.ModuleList(
                [nn.BatchNorm2d(config.spatial_audio_encoder_config.n_mels) for _ in range(self.audio_channels)])
            self.embed_dim_sem = self.audio_encoder.model.embed_dim
            self.embed_dim_spa = self.spatial_audio_encoder.embed_dim
            self.depth_sem = self.audio_encoder.model.depth
            self.depth_spa = self.spatial_audio_encoder.depth
            self.mlps = nn.ModuleList(
                [sae.Mlp(in_features=self.embed_dim_sem, out_features=self.embed_dim_spa) for _ in range(self.num_fusions)])
            self.mlp_fusion = sae.Mlp(in_features=self.embed_dim_spa, out_features=self.embed_dim_sem)
            self.audio_projector = sae.AudioProjectorSubsample(
                self.audio_encoder.embed_dim, config.text_config.hidden_size, config.subsample_factor)

    for n in E1_RELEASE_METHODS:
        setattr(E1Encoder, n, M.__dict__[n])
    return E1Encoder(config)


def load_e1_weights(enc, model_dir, shard_sha256: Optional[Dict[str, str]] = None, opened: Optional[list] = None) -> dict:
    """Ours. Read only the encoder's keys, from only the shards that hold them (model.safetensors.index.json).
    Refuses when a needed key is not in the index or not in its shard, when the index holds a key under one of the
    encoder's top-level modules that the encoder copy lacks, or when a shard's sha256 differs from its pin (the bring-up
    config's pins.model.safetensors_sha256; None skips the hash, tests only). Loads with strict=True."""
    from safetensors import safe_open
    model_dir = Path(model_dir)
    wm = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    needed = list(enc.state_dict().keys())
    missing = [k for k in needed if k not in wm]
    if missing:
        raise KeyError(f"{len(missing)} encoder keys are not in the index, first: {missing[:5]}")
    tops = {k.split(".")[0] for k in needed}
    need_set = set(needed)
    extra = sorted(k for k in wm if k.split(".")[0] in tops and k not in need_set)
    if extra:
        raise KeyError(f"the checkpoint holds {len(extra)} encoder keys the encoder copy lacks, first: {extra[:5]}")
    shards = sorted({wm[k] for k in needed})
    if shard_sha256 is not None:
        for s in shards:
            if s not in shard_sha256:
                raise RuntimeError(f"no sha256 pin for {s}")
            got = sha256_file(model_dir / s)
            if got != shard_sha256[s]:
                raise RuntimeError(f"{s}: sha256 {got} differs from the pin {shard_sha256[s]}")
    sd = {}
    for s in shards:
        if opened is not None:
            opened.append(s)
        with safe_open(str(model_dir / s), framework="pt", device="cpu") as fh:
            have = set(fh.keys())
            for k in needed:
                if wm[k] != s:
                    continue
                if k not in have:
                    raise KeyError(f"{k} is indexed in {s} but not stored there")
                sd[k] = fh.get_tensor(k)
    if set(sd) != need_set:
        raise KeyError("loaded keys differ from the encoder's keys")
    enc.load_state_dict(sd, strict=True)
    return {"shards_read": shards, "n_keys": len(sd), "shard_sha256_checked": shard_sha256 is not None,
            "not_loaded_top_modules": sorted({k.split(".")[0] for k in wm} - tops)}


def e1_resample_16k(x: np.ndarray, sr: int, target: int = 16000) -> np.ndarray:
    """The release processor's _load_audio_faithfully resamples with torchaudio.functional.resample(wav, sr, 16000) after
    torchaudio.load; the same call, on the array (our inputs are made and scaled in memory)."""
    import torch
    import torchaudio
    if sr == target:
        return np.asarray(x, dtype=np.float32)
    return torchaudio.functional.resample(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), sr, target).numpy()


def e1_batch(rel: E1Release, arrays_16k: Sequence[np.ndarray], audio_channels: int, min_audio_duration: float,
             sampling_rate: int = 16000):
    """The release processor's own _coerce_binaural and _pad_audio_batch (processing_midashenglm_spatial.py), run on an
    object holding only the three values they read (no tokenizer). Returns input_values (B, 2, T) and audio_length (B,).
    The values are the processor's __init__ defaults, equal to config.json audio_channels and min_audio_duration."""
    P = rel.processing.MiDashengLMSpatialProcessor
    proxy = types.SimpleNamespace(audio_channels=int(audio_channels), sampling_rate=int(sampling_rate),
                                  min_audio_duration=float(min_audio_duration))
    binaural = [P._coerce_binaural(proxy, np.asarray(a, dtype=np.float32)) for a in arrays_16k]
    return P._pad_audio_batch(proxy, binaural)


def e1_trim_length(enc, input_values, audio_length) -> int:
    """The model's trim of its joint embedding (_forward_audio_encoder, after _pad_short_audios), same arithmetic."""
    _, al = enc._pad_short_audios(input_values, audio_length)
    sem = enc.audio_encoder.model
    al = al + sem.n_fft
    return int(((1 + (al - sem.n_fft) / sem.hop_size) // 4).long().max())


def e1_forward_taps(enc, input_values, audio_length) -> dict:
    """Run the release's _forward_audio_encoder once with the PLAN's hooks. Returns t1 (B, T, 768), t2 (B, T, 1280),
    t3 (B, T/5, 3584) as torch tensors, and the shape the T1 hook saw.
    T1: spatial_audio_encoder.forward is never called (the release calls _forward_spec0, the blocks and _forward_spec1
    directly), so the hook is on spatial_audio_encoder.norm, called once inside _forward_spec1. Over 10.08 s the hook
    sees the 10.08 s chunks stacked along the batch, chunk-major ((spl b), as einops pack builds them); they are put
    back as the model's eval_avg 'cat' does ('(spl b) ... d -> b (spl ...) d') and trimmed as the model trims its joint
    embedding. A batch holds files of one length only, so no chunk is all padding and the model's masked_fill of such
    chunks (which happens after the norm) never applies; checked here.
    T2: forward pre-hook on audio_projector: its input is mlp_fusion(x2) + x1, already trimmed. T3: the return value."""
    import torch
    if audio_length is None or int(audio_length.min()) != int(audio_length.max()):
        raise ValueError("one batch must hold files of one length (and audio_length must be given, as the processor does)")
    caught = {"t1": [], "t2": []}
    h1 = enc.spatial_audio_encoder.norm.register_forward_hook(lambda m, i, o: caught["t1"].append(o.detach().clone()))
    h2 = enc.audio_projector.register_forward_pre_hook(lambda m, a: caught["t2"].append(a[0].detach().clone()))
    try:
        with torch.no_grad():
            t3, _ = enc._forward_audio_encoder(input_values, audio_length)
    finally:
        h1.remove()
        h2.remove()
    if len(caught["t1"]) != 1 or len(caught["t2"]) != 1:
        raise RuntimeError(f"hooks fired {len(caught['t1'])} and {len(caught['t2'])} times, expected once each")
    B = int(input_values.shape[0])
    raw = caught["t1"][0]
    n_spl, rem = divmod(int(raw.shape[0]), B)
    if rem:
        raise RuntimeError(f"T1 hook batch {raw.shape[0]} is not a multiple of {B}")
    t1 = raw.reshape(n_spl, B, raw.shape[1], raw.shape[2]).permute(1, 0, 2, 3).reshape(B, n_spl * raw.shape[1], raw.shape[2])
    t1 = t1[:, : e1_trim_length(enc, input_values, audio_length)]
    t2 = caught["t2"][0]
    if t1.shape[1] != t2.shape[1]:
        raise RuntimeError(f"T1 has {t1.shape[1]} frames, T2 {t2.shape[1]}")
    return {"t1": t1, "t2": t2, "t3": t3.detach(), "t1_hook_shape": tuple(raw.shape)}


# ============================================================================================ E2: Spatial-AST
E2_NUM_CLASSES = 355          # scripts/inf.sh --nb_classes 355 (the finetuned checkpoint's class head)
E2_DROP_PATH = 0.1            # main_finetune.py default --drop_path; only acts in training mode
E2_SR = 32000                 # data/dataset.py: resample_poly to 32 kHz
E2_TOKENS = ("distance", "direction", "class")   # SpatialAST.forward: x[:, 0] dis_token, x[:, 1] doa_token, x[:, 2] cls


def import_spatial_ast(repo_dir):
    """spatial_ast.py from the release repo (it imports utils.stft and utils.vision_transformer from the repo root)."""
    repo_dir = str(Path(repo_dir).resolve())
    for k in [k for k in sys.modules if k == "utils" or k.startswith("utils.")]:
        f = getattr(sys.modules[k], "__file__", None) or ""
        paths = list(getattr(sys.modules[k], "__path__", []) or [])
        if not (f.startswith(repo_dir) or any(str(p).startswith(repo_dir) for p in paths)):
            raise RuntimeError(f"a module named {k} from elsewhere is already imported; Spatial-AST needs its own utils")
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    return importlib.import_module("spatial_ast")


def build_e2(sast, **overrides):
    """The release's build_AST with main_finetune.py's arguments (num_classes from inf.sh, num_cls_tokens=3). overrides
    (tests only) replace build_AST's sizes for a small random copy of the same class."""
    if not overrides:
        return sast.build_AST(num_classes=E2_NUM_CLASSES, drop_path_rate=E2_DROP_PATH, num_cls_tokens=3)
    from functools import partial
    import torch.nn as nn
    kw = dict(patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, qkv_bias=True,
              norm_layer=partial(nn.LayerNorm, eps=1e-6), num_classes=E2_NUM_CLASSES, drop_path_rate=0.0, num_cls_tokens=3)
    kw.update(overrides)
    return sast.SpatialAST(**kw)


# Globals the checkpoint's pickle may import beyond what torch.load(weights_only=True) allows by itself (ours, PLAN review
# item 6). Short and explicit: main_finetune.py saves its argparse namespace next to the weights. Anything else the file
# reports (torch.serialization.get_unsafe_globals_in_checkpoint) is refused by name, and the list is a decision to widen.
E2_ALLOWED_GLOBALS = ("argparse.Namespace",)


def _resolve_global(name: str):
    mod, _, attr = name.rpartition(".")
    if not mod:
        raise ValueError(f"cannot resolve the global {name!r}")
    return getattr(importlib.import_module(mod), attr)


def load_e2_checkpoint(model, ckpt_path, sha256: str, nbytes: int, allowed_globals: Sequence[str] = E2_ALLOWED_GLOBALS) -> dict:
    """main_finetune.py loads checkpoint['model'] with strict=False and prints what did not match; ours refuses when a
    key of the model is missing (or has another shape) and records keys the checkpoint has beyond the model.
    Before anything is unpickled: the file's size and sha256 must equal the pins (config encoders.e2.checkpoint.bytes and
    .sha256). Then torch.load(weights_only=True) with only the globals the file reports as unsafe AND that are in
    allowed_globals (E2_ALLOWED_GLOBALS); a file that reports another global is refused, naming it."""
    import torch
    ckpt_path = Path(ckpt_path)
    size = ckpt_path.stat().st_size
    if size != int(nbytes):
        raise RuntimeError(f"{ckpt_path}: {size} bytes, config pins {int(nbytes)}; not loaded")
    got = sha256_file(ckpt_path)
    if got != str(sha256).lower():
        raise RuntimeError(f"{ckpt_path}: sha256 {got}, config pins {sha256}; not loaded")
    unsafe = list(torch.serialization.get_unsafe_globals_in_checkpoint(str(ckpt_path)))
    refused = sorted(n for n in unsafe if n not in set(allowed_globals))
    if refused:
        raise RuntimeError(f"{ckpt_path}: the checkpoint imports globals that are not on the allow list {list(allowed_globals)}: "
                           f"{refused}; not loaded")
    with torch.serialization.safe_globals([_resolve_global(n) for n in unsafe]):
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    own = model.state_dict()
    missing = [k for k in own if k not in sd]
    if missing:
        raise KeyError(f"{len(missing)} model keys missing from the checkpoint, first: {missing[:5]}")
    bad = [k for k in own if tuple(sd[k].shape) != tuple(own[k].shape)]
    if bad:
        raise ValueError(f"shape differs for {bad[:5]}")
    model.load_state_dict({k: sd[k] for k in own}, strict=True)
    return {"n_keys": len(own), "unexpected_keys": sorted(k for k in sd if k not in own)}


def e2_check_layout(model) -> Tuple[int, int]:
    """(time steps, frequency patches) of the patch grid; SpatialAST's 3 leading tokens."""
    if model.num_cls_tokens != 3:
        raise RuntimeError("expected the release's 3 leading tokens (distance, direction, class)")
    t, f = model.patch_embed.patch_hw
    return int(t), int(f)


def e2_forward_post_rir(model, waveforms):
    """SpatialAST.forward (spatial_ast.py, release) from the line after the room-response convolution, in eval mode
    (no spec masking, mask probabilities 0): returns the 512 patch tokens (B, 512, 768) after the 12 blocks and the
    direction token after doa_norm (B, 768), the vector the release's azimuth and elevation heads read."""
    import torch
    import torch.nn as nn
    m = model
    with torch.no_grad():
        B, C, T = waveforms.shape
        waveforms = waveforms.reshape(B * C, T)
        real, imag = m.spectrogram_extractor(waveforms)
        log_mel = m.logmel_extractor(torch.sqrt(real ** 2 + imag ** 2)).reshape(B, C, -1, 128)
        log_mel = m.bn(log_mel)
        IPD = torch.atan2(imag[1::2], real[1::2]) - torch.atan2(imag[::2], real[::2])
        x = torch.cat([log_mel, torch.matmul(torch.cat([torch.cos(IPD), torch.sin(IPD)], dim=1), m.logmel_extractor.melW)], dim=1)
        if x.shape[2] < m.target_frame:
            x = nn.functional.interpolate(x, (m.target_frame, x.shape[3]), mode="bicubic", align_corners=True)
        x = m.conv_downsample(x)
        x = m.patch_embed(x)
        x = m.forward_features_mask(x, mask_t_prob=0.0, mask_f_prob=0.0)
        return x[:, m.num_cls_tokens:], m.doa_norm(x[:, 1])


def e2_forward_unit_impulse(model, waveforms):
    """The release's own SpatialAST.forward with a unit impulse as the room response, the same two outputs read by hooks
    (last block's output, doa_norm's output). Used to check e2_forward_post_rir (test, and once per run on the machine)."""
    import torch
    got = {}
    h1 = model.blocks[-1].register_forward_hook(lambda mod, i, o: got.__setitem__("tokens", o.detach().clone()))
    h2 = model.doa_norm.register_forward_hook(lambda mod, i, o: got.__setitem__("dir", o.detach().clone()))
    impulse = torch.ones(waveforms.shape[0], waveforms.shape[1], 1, dtype=waveforms.dtype, device=waveforms.device)
    try:
        with torch.no_grad():
            model(waveforms, impulse)
    finally:
        h1.remove()
        h2.remove()
    return got["tokens"][:, model.num_cls_tokens:], got["dir"]


def e2_resample(x: np.ndarray, sr: int) -> np.ndarray:
    """data/dataset.py: scipy.signal.resample_poly(waveform, 32000, sr) (applied per ear here)."""
    from scipy.signal import resample_poly
    x = np.asarray(x, dtype=np.float64)
    y = x if sr == E2_SR else resample_poly(x, E2_SR, int(sr), axis=-1)
    return y.astype(np.float32)


def e2_windows(x32: np.ndarray, window_s: float, n_steps: int) -> Tuple[np.ndarray, List[int]]:
    """E-S15 (ours): 10.0 s windows, each encoded alone and stretched by forward() to 1024 frames as its dataset's 10.0 s
    clips are. A partial last window is zero-padded to 10.0 s (its dataset pads every clip to 10.0 s the same way) and
    only its time steps that start inside the real audio are kept: ceil(n_steps * real / window). Our files are exactly
    10 or 30 s, so this never applies to them. Returns (n_windows, 2, window) and the steps kept per window."""
    win = int(round(window_s * E2_SR))
    T = x32.shape[-1]
    n = max(1, -(-T // win))
    pad = np.zeros((2, n * win), dtype=np.float32)
    pad[:, :T] = x32
    keep = [n_steps] * n
    last_real = T - (n - 1) * win
    keep[-1] = int(math.ceil(n_steps * last_real / win))
    return pad.reshape(2, n, win).transpose(1, 0, 2).copy(), keep


def e2_patch_steps(patch_tokens, n_time: int, n_freq: int):
    """(B, 512, D) -> (B, 64, D): patch_embed flattens (B, D, 64 time, 8 freq) time-major, so tokens reshape to
    (B, 64, 8, D); the 8 frequency patches of each time step are averaged (ours, PLAN section 3)."""
    B, N, D = patch_tokens.shape
    if N != n_time * n_freq:
        raise RuntimeError(f"{N} patch tokens, expected {n_time} x {n_freq}")
    return patch_tokens.reshape(B, n_time, n_freq, D).mean(dim=2)


def e2_files(model, xs_32k: Sequence[np.ndarray], window_s: float, device) -> List[dict]:
    """Per file: patches (steps over all windows, 768) joined in time, dirtoken (768,) = mean over the file's windows."""
    import torch
    n_time, n_freq = e2_check_layout(model)
    wins, owner, keeps = [], [], []
    for i, x in enumerate(xs_32k):
        w, k = e2_windows(x, window_s, n_time)
        wins.append(w)
        owner += [i] * len(w)
        keeps += k
    W = torch.from_numpy(np.concatenate(wins)).to(device)
    toks, dirs = e2_forward_post_rir(model, W)
    steps = e2_patch_steps(toks, n_time, n_freq).float().cpu().numpy()
    dirs = dirs.float().cpu().numpy()
    out = []
    for i in range(len(xs_32k)):
        idx = [j for j, o in enumerate(owner) if o == i]
        patches = np.concatenate([steps[j, : keeps[j]] for j in idx], axis=0)
        out.append({"patches": patches.astype(np.float32), "dirtoken": dirs[idx].astype(np.float64).mean(axis=0).astype(np.float32),
                    "n_windows": len(idx)})
    return out


# ============================================================================================ ref: hand-crafted (ours)
def mel_fbanks(n_freqs: int, f_min: float, f_max: float, n_mels: int, sample_rate: int) -> np.ndarray:
    """(n_freqs, n_mels): the formula of torchaudio.functional.melscale_fbanks(norm='slaney', mel_scale='htk'), which
    E1's front end (torchaudio MelScale with norm='slaney') uses; written in numpy so the reference needs no torchaudio."""
    all_freqs = np.linspace(0, sample_rate // 2, n_freqs)
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)   # noqa: E731
    m_pts = np.linspace(hz2mel(f_min), hz2mel(f_max), n_mels + 2)
    f_pts = 700.0 * (10.0 ** (m_pts / 2595.0) - 1.0)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[None, :] - all_freqs[:, None]
    down = (-1.0 * slopes[:, :-2]) / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    fb = np.maximum(0.0, np.minimum(down, up))
    fb *= (2.0 / (f_pts[2: n_mels + 2] - f_pts[:n_mels]))[None, :]
    return fb


def stft_frames(x: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """(C, T) -> (C, frames, n_fft // 2 + 1) complex: periodic Hann window of n_fft, centred frames with reflect padding
    (torch.stft as E1's torchaudio Spectrogram calls it); frames = 1 + T // hop."""
    x = np.asarray(x, dtype=np.float64)
    pad = n_fft // 2
    xp = np.pad(x, ((0, 0), (pad, pad)), mode="reflect")
    n_frames = 1 + (xp.shape[-1] - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    win = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft)
    return np.fft.rfft(xp[:, idx] * win, axis=-1)


def ref_resample_16k(x: np.ndarray, sr: int, target: int = 16000) -> np.ndarray:
    """Ours: scipy resample_poly to 16 kHz (44.1 kHz -> 16 kHz is 160/441)."""
    from fractions import Fraction
    from scipy.signal import resample_poly
    if sr == target:
        return np.asarray(x, dtype=np.float32)
    fr = Fraction(target, int(sr))
    return resample_poly(np.asarray(x, dtype=np.float64), fr.numerator, fr.denominator, axis=-1).astype(np.float32)


REF_EPS = 1e-10    # power floor, as E1's AmplitudeToDB amin


def ref_frames(x16: np.ndarray, n_fft: int, hop: int, n_mels: int, sample_rate: int, f_max: Optional[float] = None) -> dict:
    """E-S6 (ours). Per mel band and frame, from (2, T) at 16 kHz, channel 0 = left:
    ILD = 10 log10((mel-weighted left power + eps) / (mel-weighted right power + eps)) in dB (left louder -> positive);
    cos and sin of IPD = phase(left) - phase(right), each averaged over the band's FFT bins with the mel filter weights.
    Taps: ild_ipd (frames, 3 * n_mels) = [ILD | cos | sin]; ild (frames, n_mels)."""
    X = stft_frames(x16, n_fft, hop)
    fb = mel_fbanks(n_fft // 2 + 1, 0.0, float(f_max if f_max is not None else sample_rate // 2), n_mels, sample_rate)
    pl, pr = np.abs(X[0]) ** 2 @ fb, np.abs(X[1]) ** 2 @ fb
    ild = 10.0 * np.log10((pl + REF_EPS) / (pr + REF_EPS))
    ipd = np.angle(X[0]) - np.angle(X[1])
    wsum = fb.sum(axis=0)
    wsum = np.where(wsum > 0, wsum, 1.0)
    c, s = (np.cos(ipd) @ fb) / wsum, (np.sin(ipd) @ fb) / wsum
    return {"ild_ipd": np.concatenate([ild, c, s], axis=1).astype(np.float32), "ild": ild.astype(np.float32)}


# ============================================================================================ frame rates (frames_meta.json)
def frame_rates(cfg: dict) -> Dict[Tuple[str, str], float]:
    """Frames per second of each per-frame tap: E1 T1, T2 one per 4 mel frames of hop 160 at 16 kHz (25/s), T3 one per 5
    of those (5/s); E2 64 steps per 10.0 s window; ref one per hop at 16 kHz."""
    e1, e2, ref = cfg["encoders"]["e1"], cfg["encoders"]["e2"], cfg["encoders"]["ref"]
    e1_rate = float(e1["sample_rate_hz"]) / 160.0 / 4.0
    return {("e1", "t1"): e1_rate, ("e1", "t2"): e1_rate, ("e1", "t3"): e1_rate / 5.0,
            ("e2", "patches"): 64.0 / float(e2["chunk_s"]),
            ("ref", "ild_ipd"): float(ref["sample_rate_hz"]) / float(ref["hop"]),
            ("ref", "ild"): float(ref["sample_rate_hz"]) / float(ref["hop"])}


# ============================================================================================ output store (CODE.md)
class FeatureStore:
    """features/<encoder>/<tap>/<input>/<offset>/pooled.npz (uids (N,) str, X (N, D) float32); per frame
    features/<encoder>/<tap>/two_ear/0/frames/<uid>.npy (T, D) float32 and frames_meta.json; gains.jsonl and
    timing.json in features/<encoder>/. Ours (impl, not in CODE.md): batches are written as parts/*.npz next to
    pooled.npz and progress.jsonl lists the (uid, input, offset) done, so a stopped run resumes; pooled.npz is rebuilt
    from the parts at the end of every run."""

    def __init__(self, run_dir, encoder: str):
        if encoder not in ENCODERS:
            raise ValueError(encoder)
        self.root = Path(run_dir) / "features" / encoder
        self.encoder = encoder
        self.root.mkdir(parents=True, exist_ok=True)

    def tap_dir(self, tap: str, inp: str, offset_db: float) -> Path:
        return self.root / tap / inp / offset_label(offset_db)

    def done(self) -> set:
        p = self.root / "progress.jsonl"
        if not p.exists():
            return set()
        out = set()
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out.add((r["uid"], r["input"], offset_label(r["offset_db"])))
        return out

    def write_part(self, tap: str, inp: str, offset_db: float, uids: Sequence[str], X: np.ndarray) -> Path:
        d = self.tap_dir(tap, inp, offset_db) / "parts"
        d.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha1("\n".join(uids).encode()).hexdigest()[:12]
        p = d / f"{uids[0]}_{len(uids)}_{h}.npz"
        tmp = d / f"{uids[0]}_{len(uids)}_{h}.tmp.npz"
        np.savez(tmp, uids=np.asarray(list(uids), dtype=str), X=np.asarray(X, dtype=np.float32))
        tmp.replace(p)
        return p

    def frames_path(self, tap: str, uid: str) -> Path:
        return self.tap_dir(tap, "two_ear", 0.0) / "frames" / f"{uid}.npy"

    def has_frames(self, uid: str) -> bool:
        """True when the per-frame features of every per-frame tap of this encoder exist for uid. This, not progress.jsonl,
        says whether frames are done: a file done earlier without frames (the timing batch) still needs them."""
        return all(self.frames_path(t, uid).exists() for t in FRAME_TAPS[self.encoder])

    def write_frames(self, tap: str, uid: str, frames: np.ndarray, rate_hz: float) -> None:
        d = self.tap_dir(tap, "two_ear", 0.0)
        (d / "frames").mkdir(parents=True, exist_ok=True)
        tmp = d / "frames" / f"{uid}.tmp"                         # whole file or none: has_frames trusts the name
        with open(tmp, "wb") as fh:
            np.save(fh, np.asarray(frames, dtype=np.float32))
        tmp.replace(d / "frames" / f"{uid}.npy")
        meta = d / "frames_meta.json"
        if not meta.exists():
            meta.write_text(json.dumps({"encoder": self.encoder, "tap": tap, "frame_rate_hz": rate_hz, "dtype": "float32",
                                        "shape": "(T, D)"}, indent=2), encoding="utf-8")

    def append_jsonl(self, name: str, recs: Iterable[dict]) -> None:
        with open(self.root / name, "a", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r, default=float) + "\n")

    def merge(self, order: Sequence[str]) -> Dict[str, int]:
        """Rebuild every pooled.npz from its parts, rows in the order of the file list (order), each uid once (when a
        stopped run left a uid in two parts, the newer part wins). Returns rows per pooled file."""
        pos = {u: i for i, u in enumerate(order)}
        counts = {}
        for parts in sorted(self.root.glob("*/*/*/parts")):
            rows = {}
            for p in sorted(parts.glob("*.npz"), key=lambda q: (q.stat().st_mtime_ns, q.name)):
                if p.name.endswith(".tmp.npz"):
                    continue
                z = np.load(p)
                for u, x in zip(z["uids"].tolist(), z["X"]):
                    rows[u] = x
            uids = sorted(rows, key=lambda u: (pos.get(u, len(pos)), u))
            if not uids:
                continue
            X = np.stack([rows[u] for u in uids]).astype(np.float32)
            out = parts.parent / "pooled.npz"
            tmp = parts.parent / "pooled.tmp.npz"
            np.savez(tmp, uids=np.asarray(uids, dtype=str), X=X)
            tmp.replace(out)
            counts[str(out.relative_to(self.root))] = len(uids)
        return counts


def read_pooled(path) -> Tuple[List[str], np.ndarray]:
    z = np.load(path)
    return z["uids"].tolist(), z["X"]
