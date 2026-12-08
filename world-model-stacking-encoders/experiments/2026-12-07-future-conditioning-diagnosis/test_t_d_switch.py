"""CPU done checks (i) to (iv) of experiments/2026-12-07-future-conditioning-diagnosis (PLAN "Hand-off") for the t_d
switch in src/proxy_wam.py (infer_actions(t_d=...), check_t_d), on a tiny randomly initialised FastWAMJoint.

Needs FastWAM 7faa711 importable (pip install --no-deps, as src/test_action_mask.py) and git: check (i) loads
src/proxy_wam.py as it was at BASE (5468297, origin/main when the switch was written) from git, as test_action_mask.py
does. It stops at once, with that message, if FastWAM is not importable: these checks need Fast-WAM's own modules.
Run (Mac): /opt/homebrew/bin/python3.11 test_t_d_switch.py   (from this folder)

(i)   t_d = K equals today's inference: infer_actions(t_d=None) and (t_d=10) against BASE's infer_actions on the same
      inputs and starting noise, eager, fp32 and under bf16 autocast (CPU), joint and first-frame masks, one and two
      encoder sources; largest absolute difference printed, asserted 0 (torch.equal). The CUDA-graph path is checked on
      the L4 by gpu_checks.py (smoke Job).
(ii)  t_d < K does what it says: a spy on _joint_denoise_core records every call; for each t_d in 1..9, at every step
      k > t_d the video latents and the video timestep passed equal (torch.equal) those passed at step t_d; steps 1..t_d
      equal the t_d = None run's calls; the action timesteps follow the schedule at every step; and at t_d = 1 the actions
      equal imagined_future_test.denoise arm N on the same inputs and noise (fp32 and bf16 autocast; expected 0).
(iii) holding the inputs holds the features (joint mask): changing only the action latents, or only the action timestep,
      leaves the video expert's output and the output of every submodule of the video expert (WanVideoDiT: every layer's
      key, value and query projections, attention, feed-forward, norms and head) unchanged. Largest absolute difference
      printed (fp32; bf16 autocast printed too); asserted 0 in fp32. A positive control: changing the future video latents
      does change them. A nonzero value is a stop-and-ask to the planning lead before any Job (PLAN Hand-off (iii)).
(iv)  refusal: check_t_d and infer_actions refuse t_d < 10 for a model whose stored mask is first_frame; t_d = 10 and
      None pass; out-of-range t_d is refused for any model.
"""

import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "src"
DIAG = HERE.parents[0] / "2026-11-15-pretrained-start-pairings" / "diagnosis"
sys.path.insert(0, str(SRC))
sys.path.insert(1, str(DIAG))

try:
    import fastwam  # noqa: F401
    from fastwam.models.wan22.wan_video_dit import WanVideoDiT
except ImportError as e:
    sys.exit(f"STOP: Fast-WAM 7faa711 is not importable ({e}). These checks need its modules (no stand-in is used): "
             f"install it with --no-deps as src/setup_env.sh does, then rerun.")

import torch  # noqa: E402

import proxy_wam as P  # noqa: E402
import imagined_future_test as IFT  # noqa: E402

BASE = "5468297f7ea74e7b93b8a8e071c8c9b6481d60ac"
TINY = {"hidden": 48, "action_hidden": 16, "layers": 2, "heads": 2, "head_dim": 24}
DIMS = {1: (56, {"vae": slice(0, 48), "dinov3": slice(48, 56)}),
        2: (68, {"vae": slice(0, 48), "dinov3": slice(48, 56), "c-radiov4": slice(56, 68)})}


def base_proxy_wam():
    """src/proxy_wam.py at BASE, imported as its own module (the pattern of src/test_action_mask.py)."""
    top = Path(subprocess.check_output(["git", "-C", str(SRC), "rev-parse", "--show-toplevel"], text=True).strip())
    rel = (SRC / "proxy_wam.py").relative_to(top)
    src = subprocess.check_output(["git", "-C", str(SRC), "show", f"{BASE}:{rel.as_posix()}"], text=True)
    assert "check_t_d" not in src, "BASE already has the switch"
    path = Path(tempfile.mkdtemp()) / "proxy_wam_base.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location("proxy_wam_base", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(in_dim, seed=0, **kw):
    torch.manual_seed(seed)
    return P.build_model(in_dim, "cpu", **TINY, **kw).eval()


def inputs(in_dim, seed=1, B=2):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)
    x = r(B, in_dim, P.LATENT_T, *P.GRID)
    ctx, cmask, prop = r(B, 16, P.TEXT_DIM), torch.ones(B, 16, dtype=torch.bool), r(B, 8)
    noise = (r(B, in_dim, P.LATENT_T, *P.GRID), r(B, P.HORIZON, 7))
    return x, ctx, cmask, prop, noise


def autocast(on):
    return torch.autocast("cpu", dtype=torch.bfloat16, enabled=on)


def maxdiff(a, b):
    return float((a.float() - b.float()).abs().max())


def check_i(O):
    worst = 0.0
    for n_src, (in_dim, _) in DIMS.items():
        for mask in ("all", "first_frame"):
            model = build(in_dim, action_mask=mask)
            x, ctx, cmask, prop, noise = inputs(in_dim)
            for bf16 in (False, True):
                with torch.no_grad(), autocast(bf16):
                    ref = O.infer_actions(model, x[:, :, 0:1], ctx, cmask, prop, noise=noise)
                    for td in (None, P.INFER_STEPS):
                        got = P.infer_actions(model, x[:, :, 0:1], ctx, cmask, prop, noise=noise, t_d=td)
                        d = maxdiff(ref, got)
                        worst = max(worst, d)
                        assert torch.equal(ref, got), (n_src, mask, bf16, td, d)
                    # the default call (no t_d argument) as rollout.py and the imagined-future test make it
                    assert torch.equal(ref, P.infer_actions(model, x[:, :, 0:1], ctx, cmask, prop, noise=noise))
    print(f"(i) ok: infer_actions(t_d=None) and (t_d=10) equal proxy_wam.py at {BASE[:7]}, eager fp32 and bf16 "
          f"autocast (CPU), joint and first-frame masks, 1 and 2 sources: largest absolute difference {worst:.3g}")


class Spy:
    def __init__(self, model):
        self.model, self.orig, self.calls = model, model._joint_denoise_core, []
        model._joint_denoise_core = self

    def __call__(self, **kw):
        self.calls.append({k: kw[k].clone() for k in ("latents_video", "timestep_video", "latents_action",
                                                       "timestep_action")})
        return self.orig(**kw)

    def remove(self):
        del self.model._joint_denoise_core


def check_ii():
    in_dim, _ = DIMS[1]
    model = build(in_dim)
    x, ctx, cmask, prop, noise = inputs(in_dim)
    K = P.INFER_STEPS
    ta, _ = model.infer_action_scheduler.build_inference_schedule(K, device="cpu", dtype=noise[1].dtype)
    spy = Spy(model)
    with torch.no_grad():
        P.infer_actions(model, x[:, :, 0:1], ctx, cmask, prop, noise=noise)
    ref = spy.calls
    assert len(ref) == K
    for td in range(1, K):
        spy.calls = []
        with torch.no_grad():
            P.infer_actions(model, x[:, :, 0:1], ctx, cmask, prop, noise=noise, t_d=td)
        c = spy.calls
        assert len(c) == K, (td, len(c))
        for k in range(1, K + 1):
            cur = c[k - 1]
            assert torch.equal(cur["timestep_action"], ta[k - 1].expand(2)), (td, k)
            if k <= td:
                assert torch.equal(cur["latents_video"], ref[k - 1]["latents_video"]) and \
                    torch.equal(cur["timestep_video"], ref[k - 1]["timestep_video"]), (td, k)
            else:
                assert torch.equal(cur["latents_video"], c[td - 1]["latents_video"]) and \
                    torch.equal(cur["timestep_video"], c[td - 1]["timestep_video"]), (td, k)
        if td == 1:
            assert torch.equal(c[0]["latents_video"][:, :, 1:], noise[0][:, :, 1:])
            assert torch.equal(c[0]["latents_video"][:, :, 0:1], x[:, :, 0:1])
    spy.remove()
    worst = 0.0
    for bf16 in (False, True):
        with torch.no_grad(), autocast(bf16):
            a1 = P.infer_actions(model, x[:, :, 0:1], ctx, cmask, prop, noise=noise, t_d=1)
            aN, _ = IFT.denoise(model, x[:, :, 0:1], ctx, cmask, prop, noise, P._mask, arm="N", steps=K)
        d = maxdiff(a1, aN)
        worst = max(worst, d)
        assert torch.equal(a1, aN), (bf16, d)
    print(f"(ii) ok: for t_d 1..9 every step k > t_d gets the video latents and timestep of step t_d (exact), steps "
          f"<= t_d equal the default run's, the action timesteps follow the schedule; t_d = 1 vs imagined-future arm N "
          f"(fp32 and bf16 autocast): largest absolute difference {worst:.3g}")


def video_outputs(model, video, **kw):
    """Every submodule output of the video expert (in call order per module) and the video prediction."""
    rec, hooks = {}, []
    for name, m in video.named_modules():
        def hook(mod, inp, out, name=name):
            outs = out if isinstance(out, (tuple, list)) else (out,)
            rec.setdefault(name or "<video expert>", []).append(
                [o.detach().float().clone() for o in outs if torch.is_tensor(o)])
        hooks.append(m.register_forward_hook(hook))
    try:
        with torch.no_grad():
            pv, pa = model._joint_denoise_core(**kw)
    finally:
        for h in hooks:
            h.remove()
    return rec, pv.float(), pa.float()


def projections(video):
    names = sorted(k for k, _ in video.named_modules() if k.split(".")[-1] in ("k", "v", "q", "o"))
    assert names, "no q/k/v/o projection found in the video expert: the module names changed, (iii) would see nothing"
    return names


def assert_projections_fired(video, rec, what):
    """Every hooked q/k/v/o projection of the video expert ran at least once in this forward (its call count from the
    hook record), so a Fast-WAM change that routes around them fails here instead of passing (iii) vacuously."""
    calls = {n: len(rec.get(n, [])) for n in projections(video)}
    silent = [n for n, c in calls.items() if c < 1]
    assert not silent, f"{what}: projections that never ran: {silent[:6]}"
    return calls


def compare(r0, r1):
    assert r0.keys() == r1.keys(), sorted(set(r0) ^ set(r1))
    worst, where, n = 0.0, None, 0
    for k in r0:
        assert len(r0[k]) == len(r1[k]), k
        for a_, b_ in zip(r0[k], r1[k]):
            for a, b in zip(a_, b_):
                n += 1
                d = float((a - b).abs().max()) if a.numel() else 0.0
                if d > worst:
                    worst, where = d, k
    return worst, where, n


def check_iii():
    worst_all = {}
    for n_src, (in_dim, _) in DIMS.items():
        model = build(in_dim)                                          # joint mask
        video = [m for m in model.modules() if isinstance(m, WanVideoDiT)]
        assert len(video) == 1, len(video)
        video = video[0]
        x, ctx, cmask, prop, noise = inputs(in_dim)
        B = x.shape[0]
        ctx2, cm2 = model._append_proprio_to_context(ctx, cmask, prop)
        g = torch.Generator().manual_seed(5)
        base = dict(latents_video=noise[0].clone(), latents_action=noise[1].clone(),
                    timestep_video=torch.tensor([978.26, 500.0]), timestep_action=torch.tensor([700.0, 300.0]),
                    context=ctx2, context_mask=cm2, attention_mask=P._mask(model, B, "cpu"),
                    fuse_vae_embedding_in_latents=True, action_condition=None)
        base["latents_video"][:, :, 0:1] = x[:, :, 0:1]
        variants = {"action latents": dict(base, latents_action=torch.randn(noise[1].shape, generator=g) * 3),
                    "action timestep": dict(base, timestep_action=torch.tensor([20.0, 990.0]))}
        fut = base["latents_video"].clone()
        fut[:, :, 1:] = torch.randn(fut[:, :, 1:].shape, generator=g)
        control = dict(base, latents_video=fut)
        for bf16 in (False, True):
            with autocast(bf16):
                r0, pv0, pa0 = video_outputs(model, video, **base)
                calls = assert_projections_fired(video, r0, "base")
                for vname, kw in variants.items():
                    r1, pv1, pa1 = video_outputs(model, video, **kw)
                    assert_projections_fired(video, r1, vname)
                    w, where, n = compare(r0, r1)
                    dpv = maxdiff(pv0, pv1)
                    worst_all[(n_src, vname, bf16)] = max(w, dpv)
                    print(f"(iii) {n_src} source(s), {'bf16 autocast' if bf16 else 'fp32'}, only the {vname} changed: "
                          f"largest |change| over {len(r0)} video-expert modules ({n} outputs) {w:.3g}"
                          + (f" (at {where})" if where else "") + f", video prediction {dpv:.3g}, action prediction "
                          f"{maxdiff(pa0, pa1):.3g} (it should change)")
                    if not bf16:
                        assert maxdiff(pa0, pa1) > 0, "the variant did not reach the action side: the check sees nothing"
                rc, pvc, _ = video_outputs(model, video, **control)
                assert_projections_fired(video, rc, "control")
                wc, _, _ = compare(r0, rc)
                assert wc > 0 and maxdiff(pv0, pvc) > 0, "control: the future video did not change the video side"
    names = projections(video)
    print(f"(iii) hooked video-expert projections (named q/k/v/o): {len(names)}, each ran in every forward (calls per "
          f"forward: min {min(calls.values())}, max {max(calls.values())}), e.g. {names[:4]}")
    fp32 = {k: v for k, v in worst_all.items() if not k[2]}
    bad = {k: v for k, v in fp32.items() if v != 0}
    if bad:
        raise SystemExit(f"STOP-AND-ASK (PLAN Hand-off (iii)): the video side reads the action side: {bad}")
    print(f"(iii) ok: fp32, changing only the action latents or only the action timestep changes no video-expert "
          f"output (largest {max(fp32.values()):.3g}); bf16 autocast largest "
          f"{max(v for k, v in worst_all.items() if k[2]):.3g}")


def check_iv():
    K = P.INFER_STEPS
    in_dim, _ = DIMS[1]
    ff, joint = build(in_dim, action_mask="first_frame"), build(in_dim)
    x, ctx, cmask, prop, noise = inputs(in_dim)
    for td in range(1, K):
        try:
            P.infer_actions(ff, x[:, :, 0:1], ctx, cmask, prop, noise=noise, t_d=td)
            raise AssertionError(f"t_d {td} accepted for a first_frame model")
        except ValueError as e:
            assert "first_frame" in str(e)
        assert P.check_t_d(joint, td) == td
    assert P.check_t_d(ff, K) == K and P.check_t_d(ff, None) is None
    P.infer_actions(ff, x[:, :, 0:1], ctx, cmask, prop, noise=noise, t_d=K)
    for bad in (0, 11, -1, 2.5, True, "1"):
        try:
            P.check_t_d(joint, bad)
            raise AssertionError(f"t_d {bad!r} accepted")
        except (ValueError, TypeError):
            pass
    print("(iv) ok: t_d 1..9 refused for a first_frame model (ValueError), accepted for the joint one; t_d 10 and None "
          "pass; 0, 11, -1, 2.5, True, '1' refused")


if __name__ == "__main__":
    O = base_proxy_wam()
    check_i(O)
    check_ii()
    check_iii()
    check_iv()
    print("all ok")
