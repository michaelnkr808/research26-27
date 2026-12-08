"""GPU done checks for the smoke Job of experiments/2026-12-07-future-conditioning-diagnosis (PLAN "Hand-off" (i), (iii),
(vi)), on one real joint-mask checkpoint, on the L4. Run in the smoke pod before the rollout smoke (RUN.md step 3):

  python /src/gpu_checks.py --run-dir RUN --base /src/proxy_wam_base.py

/src/proxy_wam_base.py is src/proxy_wam.py at BASE (5468297, the code before the switch; RUN.md says how the ConfigMap key is
made and its sha256 is pinned in the manifest). Inputs are random tensors of the rollout's shapes (B = 1 and 4, the
rollout's 4 envs), with starting noise from rollout.request_noise(41 + b, channels), as the rollouts draw it; the
checkpoint's own weights. Exactly what it prints:

  "(i) eager B=<b>: t_d None <d1>, t_d 10 <d2>"      largest absolute difference of infer_actions(t_d=None / 10) against
                                                       BASE's infer_actions, bf16 autocast as Policy.act; expected 0
  "(i) graph B=<b>: t_d None <d1>, t_d 10 <d2>"      the same through rollout.GraphedInfer against a GraphedInfer whose
                                                       loop is BASE's (same capture code); expected 0
  "(i) graph vs eager B=<b>: <d>"                     descriptive only (no bar: the two paths were never bit-equal by design)
  "(i) held path graph vs eager B=<b>: t_d None <d0>, t_d 10 <d10>, t_d 1 <d1>, t_d 5 <d5>, t_d 8 <d8>"
                                                       GraphedInfer(t_d) against eager infer_actions(t_d) on the same
                                                       inputs and noise, bf16 autocast; descriptive, no bar, as
                                                       src/profile_policy.py's graph_vs_eager (it reports the largest
                                                       difference and sets no tolerance); a held-path figure far above
                                                       the t_d None one is for the lead to look at before any Job.
                                                       Non-finite actions fail the check.
  "(iii) <variant>, <precision>: video-expert modules <n>, largest |change| <d> (at <module>), video prediction <dv>,
   action prediction <da>"                           variants: only the action latents changed, only the action timestep
                                                       changed; fp32 and bf16 autocast; expected 0 (action prediction > 0)
  "(iii) control: future video changed: <d>"          must be > 0
  "(vi) infer_actions ms per call, B=4, graph: t_d None <a>, t_d 1 <b>"   median of 20 calls after warm-up
  "GPU CHECKS OK" and exit 0, or "GPU CHECK FAILED: <what>" and exit 3. Any failure is a stop before any evaluation Job
  (PLAN Hand-off: (i) is what lets the t_d = K results be reused; (iii) nonzero is a stop-and-ask to the planning lead).
"""

import argparse
import importlib.util
import statistics
import sys
import time
from pathlib import Path

import torch

import proxy_wam as PW
import rollout as RO
from fastwam.models.wan22.wan_video_dit import WanVideoDiT


class Failed(Exception):
    pass


def load_base(path):
    spec = importlib.util.spec_from_file_location("proxy_wam_base", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if hasattr(mod, "check_t_d"):
        raise Failed(f"{path} already has the switch: not the code before it")
    return mod


class BaseGraphed(RO.GraphedInfer):
    """rollout.GraphedInfer with BASE's loop: the same capture and replay, BASE's infer_actions inside."""

    def __init__(self, model, base):
        super().__init__(model)
        self.base = base

    def _run(self, current, ctx, cmask, prop, lat, a):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return self.base.infer_actions(self.model, current, ctx, cmask, prop, noise=(lat, a))


def inputs(in_dim, B, dev, seed=7):
    g = torch.Generator().manual_seed(seed)
    current = torch.randn(B, in_dim, 1, *PW.GRID, generator=g).to(dev)
    ctx = torch.randn(B, 64, PW.TEXT_DIM, generator=g).to(dev)
    cmask = torch.ones(B, 64, dtype=torch.bool, device=dev)
    prop = torch.randn(B, 8, generator=g).to(dev)
    ns = [RO.request_noise(41 + b, in_dim) for b in range(B)]
    noise = (torch.stack([n[0] for n in ns]).to(dev), torch.stack([n[1] for n in ns]).to(dev))
    return current, ctx, cmask, prop, noise


def md(a, b):
    return float((a.float() - b.float()).abs().max())


def check_i(model, base, in_dim, dev):
    for B in (1, 4):
        cur, ctx, cm, prop, noise = inputs(in_dim, B, dev)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            ref = base.infer_actions(model, cur, ctx, cm, prop, noise=noise)
            e = {td: PW.infer_actions(model, cur, ctx, cm, prop, noise=noise, t_d=td) for td in (None, PW.INFER_STEPS)}
        print(f"(i) eager B={B}: t_d None {md(ref, e[None]):.3g}, t_d 10 {md(ref, e[PW.INFER_STEPS]):.3g}", flush=True)
        gref = BaseGraphed(model, base)(cur, ctx, cm, prop, noise)
        g = {td: RO.GraphedInfer(model, td)(cur, ctx, cm, prop, noise) for td in (None, PW.INFER_STEPS)}
        print(f"(i) graph B={B}: t_d None {md(gref, g[None]):.3g}, t_d 10 {md(gref, g[PW.INFER_STEPS]):.3g}", flush=True)
        print(f"(i) graph vs eager B={B}: {md(gref, ref):.3g}", flush=True)
        # the held path through the CUDA graph (t_d < K): GraphedInfer(t_d) against eager infer_actions(t_d), same inputs
        # and noise, bf16 autocast; reported beside the t_d = None figure, with no bar (profile_policy.py's graph_vs_eager,
        # the rule used for the graph so far, reports max_abs_diff, identical and gripper sign flips and sets no tolerance)
        held = {None: md(g[None], e[None]), PW.INFER_STEPS: md(g[PW.INFER_STEPS], e[PW.INFER_STEPS])}
        for td in (1, 5, 8):
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                eh = PW.infer_actions(model, cur, ctx, cm, prop, noise=noise, t_d=td)
            gh = RO.GraphedInfer(model, td)(cur, ctx, cm, prop, noise)
            held[td] = md(gh, eh)
            if not torch.isfinite(gh).all():
                raise Failed(f"(i) held path t_d {td} B={B}: non-finite actions from the CUDA graph")
        print(f"(i) held path graph vs eager B={B}: t_d None {held[None]:.3g}, t_d 10 {held[PW.INFER_STEPS]:.3g}, "
              f"t_d 1 {held[1]:.3g}, t_d 5 {held[5]:.3g}, t_d 8 {held[8]:.3g}", flush=True)
        for name, a, b in (("eager", ref, e[None]), ("eager t_d 10", ref, e[PW.INFER_STEPS]), ("graph", gref, g[None]),
                           ("graph t_d 10", gref, g[PW.INFER_STEPS])):
            if not torch.equal(a, b):
                raise Failed(f"(i) {name} B={B}: differs from BASE by {md(a, b)}")


def video_outputs(model, video, kw):
    rec, hooks = {}, []
    for name, m in video.named_modules():
        def hook(mod, inp, out, name=name):
            outs = out if isinstance(out, (tuple, list)) else (out,)
            rec.setdefault(name or "<video expert>", []).append([o.detach().float().clone() for o in outs
                                                                  if torch.is_tensor(o)])
        hooks.append(m.register_forward_hook(hook))
    try:
        with torch.no_grad():
            pv, pa = model._joint_denoise_core(**kw)
    finally:
        for h in hooks:
            h.remove()
    return rec, pv.float(), pa.float()


def compare(r0, r1):
    if r0.keys() != r1.keys():
        raise Failed("(iii) the hooked modules differ between calls")
    worst, where = 0.0, None
    for k in r0:
        for xs, ys in zip(r0[k], r1[k]):
            for a, b in zip(xs, ys):
                d = float((a - b).abs().max()) if a.numel() else 0.0
                if d > worst:
                    worst, where = d, k
    return worst, where


def check_iii(model, in_dim, dev):
    if getattr(model, "action_mask", "all") != "all":
        raise Failed("(iii) needs a joint-mask checkpoint")
    video = [m for m in model.modules() if isinstance(m, WanVideoDiT)]
    if len(video) != 1:
        raise Failed(f"(iii) {len(video)} WanVideoDiT modules, expected 1")
    video = video[0]
    B = 2
    cur, ctx, cm, prop, noise = inputs(in_dim, B, dev)
    ctx2, cm2 = model._append_proprio_to_context(ctx, cm, prop)
    lat = noise[0].clone()
    lat[:, :, 0:1] = cur
    g = torch.Generator().manual_seed(5)
    base = dict(latents_video=lat, latents_action=noise[1].clone(),
                timestep_video=torch.tensor([978.26, 500.0], device=dev),
                timestep_action=torch.tensor([700.0, 300.0], device=dev), context=ctx2, context_mask=cm2,
                attention_mask=PW._mask(model, B, dev), fuse_vae_embedding_in_latents=True, action_condition=None)
    variants = {"only the action latents changed": dict(base, latents_action=(torch.randn(noise[1].shape, generator=g)
                                                                              * 3).to(dev)),
                "only the action timestep changed": dict(base, timestep_action=torch.tensor([20.0, 990.0], device=dev))}
    fut = lat.clone()
    fut[:, :, 1:] = torch.randn(fut[:, :, 1:].shape, generator=g).to(dev)
    worst = 0.0
    for bf16 in (False, True):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bf16):
            r0, pv0, pa0 = video_outputs(model, video, base)
            for vname, kw in variants.items():
                r1, pv1, pa1 = video_outputs(model, video, kw)
                w, where = compare(r0, r1)
                dv, da = md(pv0, pv1), md(pa0, pa1)
                print(f"(iii) {vname}, {'bf16 autocast' if bf16 else 'fp32'}: video-expert modules {len(r0)}, largest "
                      f"|change| {w:.3g}" + (f" (at {where})" if where else "") + f", video prediction {dv:.3g}, "
                      f"action prediction {da:.3g}", flush=True)
                if da == 0:
                    raise Failed(f"(iii) {vname}: the action prediction did not change, the check sees nothing")
                worst = max(worst, w, dv)
            rc, pvc, _ = video_outputs(model, video, dict(base, latents_video=fut))
            wc, _ = compare(r0, rc)
            print(f"(iii) control: future video changed: {max(wc, md(pv0, pvc)):.3g}", flush=True)
            if wc == 0:
                raise Failed("(iii) control: changing the future video changed nothing on the video side")
    if worst != 0:
        raise Failed(f"(iii) the video side changed by {worst} when only the action side changed: STOP-AND-ASK the "
                     f"planning lead (PLAN Hand-off (iii))")


def check_vi(model, in_dim, dev):
    cur, ctx, cm, prop, noise = inputs(in_dim, 4, dev)
    out = {}
    for td in (None, 1):
        gi = RO.GraphedInfer(model, td)
        for _ in range(3):
            gi(cur, ctx, cm, prop, noise)
        ts = []
        for _ in range(20):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            gi(cur, ctx, cm, prop, noise)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
        out[td] = statistics.median(ts)
    print(f"(vi) infer_actions ms per call, B=4, graph: t_d None {out[None]:.1f}, t_d 1 {out[1]:.1f}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run-dir", required=True)
    p.add_argument("--base", required=True, help="src/proxy_wam.py at BASE")
    a = p.parse_args(argv)
    try:
        if not torch.cuda.is_available():
            raise Failed("no CUDA device")
        dev = "cuda"
        print(f"GPU {torch.cuda.get_device_name(0)}, torch {torch.__version__}", flush=True)
        base = load_base(a.base)
        ck = torch.load(Path(a.run_dir) / "model.pt", map_location="cpu", weights_only=False)
        cfg = ck["config"]
        model = PW.build_model(cfg["in_dim"], dev, **cfg["model_kw"])
        model.load_state_dict(ck["model"])
        model = model.to(dev).eval()
        del ck
        print(f"checkpoint {a.run_dir}: config {cfg.get('config')}, in_dim {cfg['in_dim']}, mask "
              f"{getattr(model, 'action_mask', 'all')}", flush=True)
        check_i(model, base, cfg["in_dim"], dev)
        check_iii(model, cfg["in_dim"], dev)
        check_vi(model, cfg["in_dim"], dev)
    except Failed as e:
        print(f"GPU CHECK FAILED: {e}", flush=True)
        return 3
    print("GPU CHECKS OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
