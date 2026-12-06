"""Zero-init diagnostic for stopa-v1 (the leads' request of 2026-12-05, after the zero-init check printed FAIL).

Which patch changes the arithmetic, on zero-init's own batch and seed (config measure.zeroinit_batch, measure.seed):
  released (twice), LoRA only, LoRA + audio ("both", with audio and without an audio context), both after a perturb and
  restore of one audio output weight and one LoRA B (zero-init's "restored"), and, on a second build, audio only (with
  audio and without an audio context: then only our copied block forward differs from the release).
Each compared with the released forward of the same build: the three losses (absolute and relative difference) and the
first returned action block (max abs difference, also relative to the block's own max abs value).
Where: forward hooks record block 0's input, its self_attn / cross_attn / ffn outputs and every block's output (first
call of each in a forward), so the first module whose output differs is reported.
Rounding or leak: everything again with the model in float32 (if it fits; the release's attention may still cast to
bf16 inside, recorded as is).
Writes <out>/diag.json after every stage, so a stop part way leaves what was done.
"""
import argparse
import gc
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stopa_common as C   # noqa: E402
import stopa_measure as M  # noqa: E402
import stopa_patch as P    # noqa: E402

ACT_KEYS = ("action_pred", "video_pred")


def _f(v):
    return np.asarray(M._np(v), dtype=np.float64)


def loss_diffs(ref: dict, other: dict) -> dict:
    out = {}
    for k in M.LOSS_KEYS:
        if k in ref and k in other:
            a, b = float(_f(ref[k])), float(_f(other[k]))
            out[k] = {"ref": a, "other": b, "abs_diff": abs(a - b), "rel_diff": abs(a - b) / abs(a) if a else None}
    return out


def block_diffs(ref, other) -> dict:
    if ref is None or other is None:
        return {"error": "action block not available"}
    out = {}
    for k in ACT_KEYS:
        if k in ref and k in other:
            a, b = _f(ref[k]), _f(other[k])
            if a.shape != b.shape:
                out[k] = {"error": f"shapes {a.shape} vs {b.shape}"}
                continue
            d, m = float(np.max(np.abs(a - b))), float(np.max(np.abs(a)))
            out[k] = {"max_abs_diff": d, "ref_max_abs": m, "rel_to_block_max": d / m if m else None,
                      "n_differ": int(np.sum(a != b)), "n": int(a.size)}
    return out


class Recorder:
    """First-call input of block 0, outputs of block 0's self_attn / cross_attn / ffn, and every block's output."""

    def __init__(self, core):
        self.rec, self.order, self.calls, self.handles = {}, [], {}, []
        blocks = core.blocks
        b0 = blocks[0]
        self.handles.append(b0.register_forward_pre_hook(self._pre("blocks.0.input"), with_kwargs=True))
        for name in ("self_attn", "cross_attn", "ffn"):
            self.handles.append(getattr(b0, name).register_forward_hook(self._post(f"blocks.0.{name}.output")))
        for i, b in enumerate(blocks):
            self.handles.append(b.register_forward_hook(self._post(f"blocks.{i}.output")))

    def _keep(self, name, t):
        self.calls[name] = self.calls.get(name, 0) + 1
        if name in self.rec or t is None or not hasattr(t, "detach"):
            return
        self.rec[name] = t.detach().float().cpu()
        self.order.append(name)

    def _pre(self, name):
        def hook(mod, args, kwargs):
            self._keep(name, args[0] if args else kwargs.get("x"))
        return hook

    def _post(self, name):
        def hook(mod, args, out):
            self._keep(name, out[0] if isinstance(out, (tuple, list)) else out)
        return hook

    def close(self):
        for h in self.handles:
            h.remove()


def where(ref: Recorder, other: Recorder) -> dict:
    rows, first = [], None
    for name in ref.order:
        a, b = ref.rec[name], other.rec.get(name)
        if b is None or a.shape != b.shape:
            rows.append({"module": name, "error": "missing or other shape"})
            continue
        d = float((a - b).abs().max())
        m = float(a.abs().max())
        rows.append({"module": name, "max_abs_diff": d, "rel_to_max": d / m if m else None})
        if first is None and d > 0:
            first = name
    return {"first_differing": first, "modules": rows, "calls_ref": ref.calls, "calls_other": other.calls}


def run(H, items, seed, core_fn, with_where=True):
    """One training forward (losses, with the hooks) and one action block, both on the same batch and seed."""
    rec = Recorder(core_fn()) if with_where else None
    try:
        out = H.forward(items, seed)
    finally:
        if rec is not None:
            rec.close()
    try:
        act = H.action_block(items, seed)
    except Exception as exc:  # noqa: BLE001
        act = None
        print("action block failed:", repr(exc))
    return {"out": out, "act": act, "rec": rec}


def compare(ref, other) -> dict:
    d = {"losses": loss_diffs(ref["out"], other["out"]), "action_block": block_diffs(ref["act"], other["act"]),
         "outputs_bit_identical": M.compare_outputs(ref["out"], other["out"])["all_equal"]}
    if ref["rec"] is not None and other["rec"] is not None:
        d["where"] = where(ref["rec"], other["rec"])
    return d


def free():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def unhook():
    """Undo the data hook a Harness installs on the mixture class, so the next Harness can install it again."""
    from gammanav.vln.data.dataset import lerobot as LR
    cls = LR.LeRobotMixtureDataset
    if getattr(cls, "_stopa_hooked", False):
        cls.__getitem__ = cls._stopa_orig_getitem
        cls._stopa_hooked = False


def stage(a, dtype: str, rep: dict, out_path: Path):
    import torch
    orig = C.load_config

    def load_config(path=None, allow_pending=False):
        cfg = orig(path, allow_pending)
        cfg["measure"]["param_dtype"] = dtype
        return cfg
    C.load_config = load_config
    H = R = R2 = head = None
    try:
        res = rep.setdefault(dtype, {})
        # ---- build A: released, LoRA only, both, restored
        t0 = time.time()
        if "gammanav" in sys.modules:
            unhook()
        H = M.Harness(a)
        scfg = H.scfg
        seed, n = int(scfg["measure"]["seed"]), int(scfg["measure"]["zeroinit_batch"])
        items = [H.dataset[i] for i in range(n)]
        released = [M.condition_item(it, "released") for it in items]
        intact = [M.condition_item(it, "intact") for it in items]
        head = H.model.action_head
        core = lambda: P.core_model(head)  # noqa: E731
        res["samples"] = [H.key_of(i) for i in range(n)]
        R = run(H, released, seed, core)
        res["released_repeat"] = compare(R, run(H, released, seed, core))
        C.write_json(out_path, rep)
        P.apply_lora(head, scfg)
        H.model.to(device=H.device, dtype=H.dtype)
        H.model.train()
        res["lora_only"] = compare(R, run(H, released, seed, core))
        C.write_json(out_path, rep)
        P.install_audio(head, scfg)
        H.model.to(device=H.device, dtype=H.dtype)
        H.model.train()
        res["both_with_audio"] = compare(R, run(H, intact, seed, core))
        res["both_no_audio_context"] = compare(R, run(H, released, seed, core))
        att = core().blocks[P.audio_blocks(scfg)[0]].stopa_audio_attn
        lb = next(m for n_, m in head.model.named_modules() if n_.endswith("blocks.0.self_attn.q") and hasattr(m, "lora_B"))
        g = torch.Generator(device="cpu").manual_seed(seed)
        for w in (att.to_out.weight, lb.lora_B["default"].weight):
            saved = w.detach().clone()
            with torch.no_grad():
                w.copy_((torch.randn(saved.shape, generator=g) * 1e-2).to(saved))
                w.copy_(saved)
        res["both_restored"] = compare(R, run(H, intact, seed, core))
        res["build_a_s"] = time.time() - t0
        C.write_json(out_path, rep)
        H = R = head = att = lb = None
        free()
        # ---- build B: released again (a rebuild), audio only
        t0 = time.time()
        unhook()
        H = M.Harness(a)
        head = H.model.action_head
        core = lambda: P.core_model(head)  # noqa: E731
        R2 = run(H, released, seed, core)
        P.install_audio(head, scfg)
        H.model.to(device=H.device, dtype=H.dtype)
        H.model.train()
        res["audio_only_with_audio"] = compare(R2, run(H, intact, seed, core))
        res["audio_only_no_audio_context"] = compare(R2, run(H, released, seed, core))
        res["build_b_s"] = time.time() - t0
        C.write_json(out_path, rep)
        H = R2 = head = None
        free()
    except Exception as exc:  # noqa: BLE001 - recorded; the next stage still runs
        rep.setdefault(dtype, {})["error"] = repr(exc)
        rep[dtype]["traceback"] = traceback.format_exc()[-4000:]
        C.write_json(out_path, rep)
        H = R = R2 = head = None
        free()
    finally:
        C.load_config = orig


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--wnm3d-root", required=True)
    ap.add_argument("--dry-run-log", required=True)
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--out", required=True, help="the zeroinit folder; diag.json goes there")
    ap.add_argument("--dtypes", default="bfloat16,float32")
    a = ap.parse_args(argv)
    out_path = Path(a.out) / "diag.json"
    if out_path.exists():
        raise SystemExit(f"exists: {out_path}")
    a.out = str(Path(a.out) / "diag_build")
    Path(a.out).mkdir(parents=True, exist_ok=False)
    rep = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "dtypes": a.dtypes.split(",")}
    for dt in rep["dtypes"]:
        stage(a, dt, rep, out_path)
    rep["ended"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    C.write_json(out_path, rep)
    for dt in rep["dtypes"]:
        r = rep.get(dt, {})
        if "error" in r:
            print(dt, "ERROR", r["error"])
        for k, v in r.items():
            if isinstance(v, dict) and "losses" in v:
                lo = {kk: vv["abs_diff"] for kk, vv in v["losses"].items()}
                ab = {kk: (vv.get("max_abs_diff"), vv.get("rel_to_block_max")) for kk, vv in v["action_block"].items()
                      if isinstance(vv, dict)}
                print(dt, k, "identical" if v["outputs_bit_identical"] else "differs", lo, ab,
                      "first differing:", v.get("where", {}).get("first_differing"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
