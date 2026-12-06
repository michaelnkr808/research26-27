"""Zero-init diagnostic, follow-up (the experiment lead's request of 2026-12-05, after stopa_diag.py found that LoRA
alone changes the arithmetic from block 0's self-attention on, and that audio alone does not).

(a) after the release's add_lora_to_model (which sets param.data = param.to(float32) on the whole DiT) and our cast back
    to the run dtype: is each DiT parameter and buffer bit-equal to before, with the same dtype, strides, contiguity and
    storage offset? Also the LoRA layers' state (lora_B all zero, scaling, dropout, merged, disable flag).
(b) hooks on block 0's self_attn q, k, v, o (and norm_q, norm_k): which projection's output differs first between the
    released forward and LoRA only; then LoRA only with every LoRA layer's disable_adapters set (peft then runs only the
    base F.linear) and, if (a) found layout changes, with the original strides restored.
(c) the DiT (action_head.model) in float32 with autocast off around its forward (the release otherwise runs it under
    bf16 autocast; inputs cast to float32, outputs left float32; the release's flash attention still casts q, k, v to
    bf16 inside): released vs LoRA only, losses and first action block, also relative to the block's max abs.
Writes <out>/diag_followup.json after every stage.
"""
import argparse
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stopa_common as C   # noqa: E402
import stopa_measure as M  # noqa: E402
import stopa_patch as P    # noqa: E402
import stopa_diag as D     # noqa: E402


class ModRecorder:
    def __init__(self, mods: dict):
        self.rec, self.order, self.calls, self.handles = {}, [], {}, []
        for name, m in mods.items():
            self.handles.append(m.register_forward_hook(self._post(name)))

    def _post(self, name):
        def hook(mod, args, out):
            self.calls[name] = self.calls.get(name, 0) + 1
            t = out[0] if isinstance(out, (tuple, list)) else out
            if name not in self.rec and hasattr(t, "detach"):
                self.rec[name] = t.detach().float().cpu()
                self.order.append(name)
        return hook

    def close(self):
        for h in self.handles:
            h.remove()


def attn_mods(core) -> dict:
    sa = core.blocks[0].self_attn
    out = {}
    for n in ("norm_q", "norm_k", "q", "k", "v", "o"):
        if hasattr(sa, n):
            out[f"blocks.0.self_attn.{n}"] = getattr(sa, n)
    out["blocks.0.self_attn"] = sa
    return out


def run_rec(H, items, seed, mods_fn, with_act=True):
    rec = ModRecorder(mods_fn())
    try:
        out = H.forward(items, seed)
    finally:
        rec.close()
    act = None
    if with_act:
        try:
            act = H.action_block(items, seed)
        except Exception as exc:  # noqa: BLE001
            print("action block failed:", repr(exc))
    return {"out": out, "act": act, "rec": rec}


def snapshot(core) -> dict:
    snap = {}
    for kind, it in (("param", core.named_parameters()), ("buffer", core.named_buffers())):
        for n, t in it:
            snap[n] = {"kind": kind, "data": t.detach().cpu().clone(), "dtype": str(t.dtype),
                       "stride": list(t.stride()), "contig": bool(t.is_contiguous()),
                       "offset": int(t.storage_offset())}
    return snap


def strip(n: str) -> str:
    for pre in ("base_model.model.", "model."):
        if n.startswith(pre):
            n = n[len(pre):]
    return n


def compare_snapshot(before: dict, core) -> dict:
    import torch
    now = {}
    for it in (core.named_parameters(), core.named_buffers()):
        for n, t in it:
            now[n] = t
    rows, n_val, n_lay, n_dtype, missing = [], 0, 0, 0, []
    for n, b in before.items():
        t = now.get(n)
        if t is None:
            missing.append(n)
            continue
        same_dtype = str(t.dtype) == b["dtype"]
        tc = t.detach().cpu()
        eq = bool(same_dtype and tc.shape == b["data"].shape and torch.equal(tc, b["data"]))
        lay = (list(t.stride()) != b["stride"] or bool(t.is_contiguous()) != b["contig"]
               or int(t.storage_offset()) != b["offset"])
        n_val += (not eq)
        n_lay += bool(lay)
        n_dtype += (not same_dtype)
        if (not eq or lay) and len(rows) < 40:
            rows.append({"name": n, "kind": b["kind"], "dtype_before": b["dtype"], "dtype_after": str(t.dtype),
                         "values_equal": eq, "stride_before": b["stride"], "stride_after": list(t.stride()),
                         "contig_before": b["contig"], "contig_after": bool(t.is_contiguous()),
                         "offset_before": b["offset"], "offset_after": int(t.storage_offset())})
    return {"n_compared": len(before) - len(missing), "n_missing_after": len(missing), "missing_first": missing[:10],
            "n_values_changed": n_val, "n_layout_changed": n_lay, "n_dtype_changed": n_dtype, "examples": rows}


def lora_state(head) -> dict:
    import torch
    mods = [(n, m) for n, m in head.model.named_modules() if hasattr(m, "lora_A") and hasattr(m, "lora_B")
            and not isinstance(m, (torch.nn.ModuleDict,))]
    b_zero = all(float(m.lora_B["default"].weight.abs().max()) == 0.0 for _, m in mods)
    n0, m0 = mods[0]
    return {"n_modules": len(mods), "all_lora_B_zero": b_zero, "first": n0,
            "scaling": {k: float(v) for k, v in getattr(m0, "scaling", {}).items()},
            "dropout": repr(m0.lora_dropout["default"]) if hasattr(m0, "lora_dropout") else None,
            "merged": getattr(m0, "merged", None), "disable_adapters": getattr(m0, "disable_adapters", None),
            "fan_in_fan_out": getattr(m0, "fan_in_fan_out", None), "class": type(m0).__module__ + "." + type(m0).__name__,
            "lora_A_dtype": str(m0.lora_A["default"].weight.dtype), "base_weight_dtype": str(m0.weight.dtype)}


def cmp_rec(R, X) -> dict:
    d = D.compare(R, X)
    if R["rec"] is not None and X["rec"] is not None:
        d["where_attn"] = D.where(R["rec"], X["rec"])
    return d


def fp32_dit(core):
    """Run core's forward with autocast off, floating inputs cast to float32 (diagnostic only)."""
    import torch
    orig = core.forward

    def cast(x):
        if torch.is_tensor(x):
            return x.float() if x.is_floating_point() else x
        if isinstance(x, (list, tuple)):
            return type(x)(cast(v) for v in x)
        if isinstance(x, dict):
            return {k: cast(v) for k, v in x.items()}
        return x

    def forward(*args, **kw):
        with torch.autocast(device_type="cuda", enabled=False):
            return orig(*cast(args), **cast(kw))
    core.forward = forward


def main(argv=None) -> int:
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--wnm3d-root", required=True)
    ap.add_argument("--dry-run-log", required=True)
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--out", required=True, help="the zeroinit folder; diag_followup.json goes there")
    a = ap.parse_args(argv)
    out_path = Path(a.out) / "diag_followup.json"
    if out_path.exists():
        raise SystemExit(f"exists: {out_path}")
    a.out = str(Path(a.out) / "diag_followup_build")
    Path(a.out).mkdir(parents=True, exist_ok=False)
    rep = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    H = R = None
    # ---------------------------------------------------------------- (a) and (b), bf16 (the run's dtype)
    try:
        if "gammanav" in sys.modules:
            D.unhook()
        H = M.Harness(a)
        scfg = H.scfg
        seed, n = int(scfg["measure"]["seed"]), int(scfg["measure"]["zeroinit_batch"])
        items = [H.dataset[i] for i in range(n)]
        released = [M.condition_item(it, "released") for it in items]
        head = H.model.action_head
        core = P.core_model(head)
        mods = lambda: attn_mods(P.core_model(head))  # noqa: E731
        R = run_rec(H, released, seed, mods)
        before = snapshot(core)
        P.apply_lora(head, scfg)
        rep["a_after_add_lora_before_recast"] = compare_snapshot(before, P.core_model(head))
        H.model.to(device=H.device, dtype=H.dtype)
        H.model.train()
        rep["a_after_recast"] = compare_snapshot(before, P.core_model(head))
        rep["a_lora_state"] = lora_state(head)
        C.write_json(out_path, rep)
        L = run_rec(H, released, seed, mods)
        rep["b_lora_only"] = cmp_rec(R, L)
        C.write_json(out_path, rep)
        loras = [m for _, m in head.model.named_modules() if hasattr(m, "lora_A") and hasattr(m, "disable_adapters")]
        try:
            for m in loras:
                m.disable_adapters = True
            rep["b_lora_disabled"] = cmp_rec(R, run_rec(H, released, seed, mods))
        except Exception as exc:  # noqa: BLE001
            rep["b_lora_disabled_error"] = repr(exc)
        finally:
            for m in loras:
                try:
                    m.disable_adapters = False
                except Exception:  # noqa: BLE001
                    pass
        C.write_json(out_path, rep)
        if rep["a_after_recast"]["n_layout_changed"]:
            now = dict(P.core_model(head).named_parameters())
            k = 0
            for nme, b in before.items():
                t = now.get(nme)
                if t is None or b["kind"] != "param":
                    continue
                if list(t.stride()) != b["stride"] or int(t.storage_offset()) != b["offset"]:
                    st = torch.empty_strided(t.shape, b["stride"], dtype=t.dtype, device=t.device)
                    st.copy_(t.data)
                    t.data = st
                    k += 1
            rep["b_strides_restored_n"] = k
            rep["b_lora_strides_restored"] = cmp_rec(R, run_rec(H, released, seed, mods))
            C.write_json(out_path, rep)
        del before
    except Exception as exc:  # noqa: BLE001
        rep["ab_error"] = repr(exc)
        rep["ab_traceback"] = traceback.format_exc()[-4000:]
        C.write_json(out_path, rep)
    H = R = L = head = core = None
    D.free()
    # ---------------------------------------------------------------- (c) the DiT in float32, autocast off around it
    try:
        D.unhook()
        H = M.Harness(a)
        scfg = H.scfg
        seed, n = int(scfg["measure"]["seed"]), int(scfg["measure"]["zeroinit_batch"])
        items = [H.dataset[i] for i in range(n)]
        released = [M.condition_item(it, "released") for it in items]
        head = H.model.action_head
        core = P.core_model(head)
        mods = lambda: attn_mods(P.core_model(head))  # noqa: E731
        Rb = run_rec(H, released, seed, mods)
        core.to(dtype=torch.float32)
        fp32_dit(core)
        R32 = run_rec(H, released, seed, mods)
        rep["c_released_fp32_vs_bf16"] = cmp_rec(Rb, R32)
        rep["c_released_fp32_repeat"] = cmp_rec(R32, run_rec(H, released, seed, mods))
        C.write_json(out_path, rep)
        P.apply_lora(head, scfg)
        P.core_model(head).to(dtype=torch.float32)
        H.model.train()
        rep["c_lora_state"] = lora_state(head)
        rep["c_lora_only_fp32"] = cmp_rec(R32, run_rec(H, released, seed, mods))
        C.write_json(out_path, rep)
    except Exception as exc:  # noqa: BLE001
        rep["c_error"] = repr(exc)
        rep["c_traceback"] = traceback.format_exc()[-4000:]
    rep["ended"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    C.write_json(out_path, rep)
    for k, v in rep.items():
        if isinstance(v, dict) and "losses" in v:
            lo = {kk: vv["abs_diff"] for kk, vv in v["losses"].items()}
            ab = {kk: (vv.get("max_abs_diff"), vv.get("rel_to_block_max")) for kk, vv in v["action_block"].items()
                  if isinstance(vv, dict)}
            print(k, "identical" if v["outputs_bit_identical"] else "differs", lo, ab,
                  "first attn module differing:", v.get("where_attn", {}).get("first_differing"))
        elif k.startswith("a_after"):
            print(k, {kk: v[kk] for kk in ("n_compared", "n_values_changed", "n_layout_changed", "n_dtype_changed")})
        elif k.endswith("error"):
            print(k, v)
    return 0


if __name__ == "__main__":
    sys.exit(main())
