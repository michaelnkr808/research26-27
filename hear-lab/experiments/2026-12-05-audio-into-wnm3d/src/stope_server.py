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

Environment: STOPE_CONFIG, STOPE_VARIANT (Z0 or Z), STOPE_RUN_DIR.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import stope_lib as L

_TAG = "stope server"


def _say(msg: str) -> None:
    sys.stderr.write(f"[{_TAG}] {msg}\n")
    sys.stderr.flush()


VARIANTS = ("Z0", "Z")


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


def install_variant(model, scfg: dict, variant: str) -> dict:
    """Stop A's change on a loaded WNM3DModel (before post_initialize)."""
    import stopa_patch as P
    head = model.action_head
    if variant == "Z":
        rep = P.install(model, scfg)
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


def inject(action_input, item: dict, device=None) -> None:
    """Stop A's keys into the action input (one sample: tokens (1, n, d), present (1,))."""
    import torch
    import stopa_common as SC
    if SC.KEY_TOKENS in action_input or SC.KEY_PRESENT in action_input:
        raise RuntimeError("the action input already holds stop A's keys")
    action_input[SC.KEY_TOKENS] = torch.as_tensor(item["tokens"][None], dtype=torch.float32, device=device)
    action_input[SC.KEY_PRESENT] = torch.as_tensor([item["present"]], dtype=torch.float32, device=device)


class Runtime:
    def __init__(self, scfg: dict, variant: str, run_dir):
        self.scfg, self.variant = scfg, variant
        self.box = Mailbox()
        self.out = Path(run_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.log = open(self.out / "stope_server_queries.jsonl", "a", encoding="utf-8", buffering=1)
        self.report = {}

    def close(self) -> None:
        self.log.close()

    # unpackb wrapper body
    def on_request(self, obs):
        if not isinstance(obs, dict):
            return obs
        item = L.pop_wire(obs)
        if obs.get("endpoint", "infer") in ("infer", "action", None):
            if item is None:
                raise RuntimeError("an inference request without audio (stope keys missing)")
            sess = obs.get("session_id")
            if isinstance(sess, bytes):
                sess = sess.decode()
            self.box.put(item, str(sess) if sess is not None else None)
        elif item is not None:
            raise RuntimeError("audio keys on a non-inference request")
        return obs

    # lazy_joint_video_action wrapper body
    def forward(self, head, orig, backbone_output, action_input, *a, **k):
        item, sess = self.box.take()
        if item is None:
            raise RuntimeError("a forward without the request's audio")
        before = dict(head.stopa_audio.counts)
        inject(action_input, item, device=getattr(head, "_device", None))
        t0 = time.perf_counter()
        out = orig(backbone_output, action_input, *a, **k)
        after = head.stopa_audio.counts
        consumed = after["forwards_with_audio"] == before["forwards_with_audio"] + 1
        row = {"session_id": sess, "query_index": item["query_index"], "frame_index": item["frame_index"],
               "sha_sent": item["sha_sent"], "sha_received": item["sha_received"], "present": item["present"],
               "consumed": bool(consumed), "t_head_s": time.perf_counter() - t0, "variant": self.variant,
               "time_unix": time.time()}
        self.log.write(json.dumps(row) + "\n")
        if not consumed:
            raise RuntimeError("stop A's branch did not take the audio")
        return out


def install(rt: Runtime):
    import stope_importhook as ih

    def on_model(module):
        cls = module.WNM3DModel
        orig = cls.post_initialize

        def post_initialize(self):
            rt.report["install"] = install_variant(self, rt.scfg, rt.variant)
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

    return ih.arm({"gammanav.vln.model.wnm_3d.model": on_model, "openpi_client.msgpack_numpy": on_msgpack}, _TAG)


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
    return Runtime(SC.load_config(scfg_path), variant, os.environ["STOPE_RUN_DIR"])
