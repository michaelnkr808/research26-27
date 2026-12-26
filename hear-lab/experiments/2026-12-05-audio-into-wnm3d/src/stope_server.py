"""Stop E, the WNM-3D side (the released online server scripts/inference/wnm_3d_server.py at 7fe2d5f, wnm_3d
environment): stop A's change installed into the server's model before the release casts it to bf16, and the audio of
each request handed to stop A's audio branch (PLAN.md section 6 "Stop E"). Loaded by
stope_server_hook/sitecustomize.py; no WNM-3D file is edited. Ours.

What is wrapped:
- gammanav.vln.model.wnm_3d.model.WNM3DModel.post_initialize (called once by WNM3DInferencePolicy.__init__, after the
  stage 3 load, eval(), requires_grad_(False) and the move to the GPU, before parallelize): first stop A's change on the
  loaded model, by the variant (Z0: stopa_patch.install_audio only, the audio modules without LoRA; Z: stopa_patch.install,
  LoRA then the audio modules then the freeze, as stop A trained), then the release's post_initialize, which casts the
  DiT (now holding the LoRA and the audio cross-attentions) to bf16; then the projector (on the action head, outside the
  DiT) is cast to the DiT's dtype, as stop A's measure did, and every parameter is frozen again;
- openpi_client.msgpack_numpy.unpackb (the server's request decoder, looked up at call time): the stope.* keys of an
  "infer" request are popped (stope_lib.pop_wire, which also re-hashes the tokens) before the release's converter sees
  the request, and kept for the next forward;
- the action head's lazy_joint_video_action, outside stop A's wrapper (stopa_patch.wrap_head): the kept tokens go into
  the action input as stop A's keys (stopa_audio_tokens (1, 10, 768), stopa_audio_present (1,)); stop A's wrapper pops
  them and sets the audio context for every denoising step and both CFG branches. A forward without kept audio is
  refused (stopa_patch.require_audio), so no query runs silently without sound. One server row per forward
  (stope_server_queries.jsonl): session, query index, frame index, sha256 sent and received, consumed.

The training build (CODE.md "Training build: closed loop with the second stream"; PLAN amendment 2026-12-07, A3 and
A4), only when the evaluation config has a features block (config-eval.yaml, whose server.stopa_config is
config-train.yaml with audio.features): every request must carry the raw ref/ild_ipd features (stope.audio_feats) and
their hash, which the server re-hashes (a mismatch is refused, ours) and injects as stopa_common.KEY_FEATS (1, 10, 192)
beside the tokens; stop A's branch (stopa_patch.AudioBranch) refuses tokens without features. Variant T is the trained
model: stop A's full change (stopa_patch.install), then stopa_patch.load_trainable_strict on the file the evaluation
config names (server.trained_weights), refused unless its sha256 equals the config's. Without a features block (stop
E's config-stope.yaml) every path is stop E's and a request carrying features is refused.

Variant T's checkpoint metadata (CODE.md "Closed-loop decoding of trained weights (audit 2026-12-20)"): the server's
--model-path is the release folder, whose experiment_cfg/metadata.json holds the release's statistics. For T,
runtime_from_env takes the training run's metadata.json, conf.yaml and config.json from the evaluation config
(server.trained_weights.metadata, .conf, .model_config, each {file, sha256}), install reads and checks them
(stope_ckpt.MetadataSwap) and replaces json in the two WNM-3D modules that read checkpoint metadata, so both read the
training run's metadata.json; the release's conf.yaml and config.json must equal the training run's where the server
builds from them. The first forward is refused until both modules have read.

Environment: STOPE_CONFIG, STOPE_VARIANT (Z0, Z or T), STOPE_RUN_DIR.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import stope_instruction as SI
import stope_lib as L

_TAG = "stope server"


def _say(msg: str) -> None:
    sys.stderr.write(f"[{_TAG}] {msg}\n")
    sys.stderr.flush()


VARIANTS = ("Z0", "Z", "T")


class Mailbox:
    """The audio of the request being served (rank 0 serves one request at a time)."""

    def __init__(self):
        self.item = None
        self.session = None

    def put(self, item: dict, session) -> None:
        if self.item is not None:
            raise RuntimeError("a previous request's audio was never used")
        self.item, self.session = item, session

    def take(self):
        item, sess = self.item, self.session
        self.item, self.session = None, None
        return item, sess


def load_trained(model, weights: dict) -> dict:
    """Variant T: the trained trainable file into the installed model, by stopa_patch.load_trainable_strict (every
    trainable parameter with its shape, nothing else), refused unless the file's sha256 equals the evaluation config's
    server.trained_weights.sha256 (checked before the load, and on the load's own report)."""
    import stopa_common as SC
    import stopa_patch as P
    path, want = (weights or {}).get("file"), (weights or {}).get("sha256")
    if not path or path == "pending" or not isinstance(want, str) or len(want) != 64:
        raise RuntimeError(f"server.trained_weights is not set: {weights!r}")
    got = SC.sha256_file(path)
    if got != want:
        raise RuntimeError(f"{path}: sha256 {got}, the evaluation config says {want}")
    rep = P.load_trainable_strict(model, path)
    if rep["sha256"] != want:
        raise RuntimeError(f"{path}: loaded file has sha256 {rep['sha256']}, the evaluation config says {want}")
    return rep


def install_variant(model, scfg: dict, variant: str, weights: dict = None) -> dict:
    """Stop A's change on a loaded WNM3DModel (before post_initialize). T also loads the trained weights (weights =
    {"file", "sha256"}); Z0 and Z take none."""
    import stopa_patch as P
    head = model.action_head
    if weights is not None and variant != "T":
        raise ValueError(f"trained weights given for variant {variant}")
    if variant == "Z":
        rep = P.install(model, scfg)
    elif variant == "T":
        rep = P.install(model, scfg)                    # stop A's full change, then the trained values
        rep["trained_weights"] = load_trained(model, weights)
    elif variant == "Z0":
        P.install_audio(head, scfg)
        rep = {"audio_blocks": [i for i, b in enumerate(P.core_model(head).blocks) if hasattr(b, "stopa_audio_attn")],
               "lora_modules": 0}
        if rep["audio_blocks"] != P.audio_blocks(scfg):
            raise RuntimeError(f"audio blocks {rep['audio_blocks']}, config {P.audio_blocks(scfg)}")
    else:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    P.require_audio(head, True)
    rep["variant"] = variant
    return rep


def after_post_initialize(model) -> dict:
    import stopa_patch as P
    head = model.action_head
    ref = next(P.core_model(head).parameters())
    head.stopa_audio.to(device=ref.device, dtype=ref.dtype)
    model.requires_grad_(False)
    dtypes = sorted({str(p.dtype) for n, p in head.named_parameters() if "stopa_audio" in n or "lora_" in n})
    return {"dit_dtype": str(ref.dtype), "audio_and_lora_dtypes": dtypes}


def inject(action_input, item: dict, device=None, features: bool = False) -> None:
    """Stop A's keys into the action input (one sample: tokens (1, n, d), present (1,)); with features configured
    also the raw features (1, 10, 192) under stopa_common.KEY_FEATS."""
    import torch
    import stopa_common as SC
    if SC.KEY_TOKENS in action_input or SC.KEY_PRESENT in action_input or SC.KEY_FEATS in action_input:
        raise RuntimeError("the action input already holds stop A's keys")
    if features and item.get("feats") is None:
        raise RuntimeError("features configured, but the request's audio carries no features")
    if not features and item.get("feats") is not None:
        raise RuntimeError("the request's audio carries features, but none are configured")
    action_input[SC.KEY_TOKENS] = torch.as_tensor(item["tokens"][None], dtype=torch.float32, device=device)
    action_input[SC.KEY_PRESENT] = torch.as_tensor([item["present"]], dtype=torch.float32, device=device)
    if features:
        action_input[SC.KEY_FEATS] = torch.as_tensor(item["feats"][None], dtype=torch.float32, device=device)


class Runtime:
    def __init__(self, scfg: dict, variant: str, run_dir, weights: dict = None, instruction: dict = None,
                 ckpt: dict = None):
        if ckpt is not None and variant != "T":
            raise ValueError(f"checkpoint files given for variant {variant}")
        self.scfg, self.variant, self.weights = scfg, variant, weights
        self.ckpt, self.swap = ckpt, None
        self.instruction = instruction
        self.features = bool((scfg.get("audio") or {}).get("features"))    # stopa_patch.features_configured
        self.box = Mailbox()
        self.out = Path(run_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.log = open(self.out / "stope_server_queries.jsonl", "a", encoding="utf-8", buffering=1)
        self.report = {}
        self.watch = SI.Watch(instruction, self.out, lambda: self.box.session) if instruction else None
        self.probe_log = (open(self.out / SI.PROBE_LOG_NAME, "a", encoding="utf-8", buffering=1)
                          if instruction else None)

    def close(self) -> None:
        self.log.close()
        if self.watch is not None:
            self.watch.close()
        if self.probe_log is not None:
            self.probe_log.close()

    # unpackb wrapper body
    def on_request(self, obs):
        if not isinstance(obs, dict):
            return obs
        item = L.pop_wire(obs)
        if obs.get("endpoint", "infer") in ("infer", "action", None):
            if item is None:
                raise RuntimeError("an inference request without audio (stope keys missing)")
            if self.features and "feats" not in item:
                raise RuntimeError("an inference request without the features (features configured)")
            if not self.features and "feats" in item:
                raise RuntimeError("an inference request with features, but none are configured")
            if "feats" in item and item["feats_sha_received"] != item["feats_sha_sent"]:
                raise RuntimeError("the features changed on the wire (hash differs)")       # ours: refused at once
            sess = obs.get("session_id")
            if isinstance(sess, bytes):
                sess = sess.decode()
            self.box.put(item, str(sess) if sess is not None else None)
        elif item is not None:
            raise RuntimeError("audio keys on a non-inference request")
        return obs

    # lazy_joint_video_action wrapper body
    def forward(self, head, orig, backbone_output, action_input, *a, **k):
        if self.ckpt is not None:
            if self.swap is None:
                raise RuntimeError("variant T's checkpoint files were never armed (install)")
            self.swap.require_complete()
        item, sess = self.box.take()
        if item is None:
            raise RuntimeError("a forward without the request's audio")
        before = dict(head.stopa_audio.counts)
        inject(action_input, item, device=getattr(head, "_device", None), features=self.features)
        t0 = time.perf_counter()
        out = orig(backbone_output, action_input, *a, **k)
        after = head.stopa_audio.counts
        consumed = after["forwards_with_audio"] == before["forwards_with_audio"] + 1
        row = {"session_id": sess, "query_index": item["query_index"], "frame_index": item["frame_index"],
               "sha_sent": item["sha_sent"], "sha_received": item["sha_received"], "present": item["present"],
               "consumed": bool(consumed), "t_head_s": time.perf_counter() - t0, "variant": self.variant,
               "time_unix": time.time(), "noise_seed": getattr(head, "seed", None)}
        if "feats" in item:
            row.update({"feats_sha_sent": item["feats_sha_sent"], "feats_sha_received": item["feats_sha_received"]})
        log = self.probe_log if (self.probe_log is not None and sess == SI.PROBE_SESSION) else self.log
        log.write(json.dumps(row) + "\n")
        if not consumed:
            raise RuntimeError("stop A's branch did not take the audio")
        return out


def install(rt: Runtime):
    import stope_importhook as ih

    def on_model(module):
        cls = module.WNM3DModel
        orig = cls.post_initialize

        def post_initialize(self):
            rt.report["install"] = install_variant(self, rt.scfg, rt.variant, weights=rt.weights)
            out = orig(self)
            rt.report["after"] = after_post_initialize(self)
            head = self.action_head
            inner = head.lazy_joint_video_action          # stop A's wrapper (an instance attribute)

            def lazy_joint_video_action(backbone_output, action_input, *a, **k):
                return rt.forward(head, inner, backbone_output, action_input, *a, **k)

            head.lazy_joint_video_action = lazy_joint_video_action
            (rt.out / "stope_server_install.json").write_text(json.dumps(rt.report, indent=1, default=str),
                                                               encoding="utf-8")
            _say(f"installed {rt.report}")
            return out

        cls.post_initialize = post_initialize
        _say("WNM3DModel.post_initialize wrapped")

    def on_msgpack(module):
        orig = module.unpackb

        def unpackb(*a, **k):
            return rt.on_request(orig(*a, **k))

        module.unpackb = unpackb
        _say("openpi_client.msgpack_numpy.unpackb wrapped")

    hooks = {"gammanav.vln.model.wnm_3d.model": on_model, "openpi_client.msgpack_numpy": on_msgpack}
    if rt.watch is not None:
        hooks.update(SI.targets(rt.watch, _say))
        _say(f"instruction hooks armed for variant {rt.variant}: {rt.instruction['sentence']!r}")
    if rt.ckpt is not None:
        import stope_ckpt as CK
        rt.swap = CK.MetadataSwap(rt.ckpt, rt.out)
        for name in CK.READERS:
            _chain(hooks, name, lambda m: CK.arm_reader(m, rt.swap))
        _say(f"checkpoint metadata of variant {rt.variant}: {rt.ckpt['metadata']['file']} for {list(CK.READERS)}")
    return ih.arm(hooks, _TAG)


def _chain(hooks: dict, name: str, fn) -> None:
    first = hooks.get(name)
    if first is None:
        hooks[name] = fn
        return

    def both(module):
        first(module)
        fn(module)

    hooks[name] = both


def runtime_from_env() -> Runtime:
    import stopa_common as SC
    import yaml
    p = Path(os.environ["STOPE_CONFIG"])
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not SC.confirmed_date(cfg.get("plan_confirmed")) or SC.pending_values(cfg):
        raise RuntimeError(f"{p}: not confirmed or values pending")
    variant = os.environ["STOPE_VARIANT"]
    if variant not in VARIANTS:
        raise RuntimeError(f"STOPE_VARIANT must be one of {VARIANTS}")
    scfg_path = p.parent / cfg["server"]["stopa_config"]
    if SC.sha256_file(scfg_path) != cfg["server"]["stopa_config_sha256"]:
        raise RuntimeError("config-stopa.yaml differs from the sha256 in config-stope.yaml")
    scfg = SC.load_config(scfg_path)
    return Runtime(scfg, variant, os.environ["STOPE_RUN_DIR"], weights=eval_weights(cfg, scfg, variant, p.parent),
                   instruction=SI.settings(cfg, variant, VARIANTS), ckpt=eval_checkpoint(cfg, variant, p.parent))


def eval_checkpoint(cfg: dict, variant: str, base: Path):
    """For T the training run's metadata.json, conf.yaml and config.json, named beside its weights
    (server.trained_weights.metadata, .conf, .model_config, each {file (absolute, or relative to the config's folder),
    sha256}; stope_ckpt.trained_files refuses a missing one), None for the other variants."""
    if variant != "T":
        return None
    import stope_ckpt as CK
    return CK.trained_files((cfg.get("server") or {}).get("trained_weights"), base)


def eval_weights(cfg: dict, scfg: dict, variant: str, base: Path):
    """The evaluation config's checks beyond stop E's (ours): its features block and the stop A config's
    audio.features both present or both absent; for T the trained weights {file (absolute, or relative to the config's
    folder), sha256}, None for the other variants."""
    if bool(cfg.get("features")) != bool((scfg.get("audio") or {}).get("features")):
        raise RuntimeError("the evaluation config's features block and the stop A config's audio.features disagree")
    if variant != "T":
        return None
    tw = (cfg.get("server") or {}).get("trained_weights") or {}
    f = tw.get("file")
    if not f or f == "pending":
        raise RuntimeError("variant T needs server.trained_weights.file")
    return {"file": str(f if Path(f).is_absolute() else Path(base) / f), "sha256": tw.get("sha256")}
