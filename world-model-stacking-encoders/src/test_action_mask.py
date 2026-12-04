"""CPU checks for the action-mask switch: proxy_wam.build_model(action_mask=...) and pretrained_train --action-mask
(experiments/2026-11-30-action-first-frame-mask). Run from src/: python test_action_mask.py

Needs FastWAM 7faa711 importable (pip install --no-deps), as test_proxy_wam.py, and git: check 1 loads proxy_wam.py as
it was at BASE, the commit before the switch. Equalities are exact (torch.equal), fixed before the first run.

1. Switch off equals the code before the switch: proxy_wam.py at BASE and today's, same seed, inputs, draws and noise:
   equal state dicts, masks, training losses and gradients, and infer_actions outputs.
2. Masks. Switch on: equal to Fast-WAM base's own FastWAM._build_mot_attention_mask (fw:fastwam.py:397-418); video
   rows equal to the joint mask's; action rows True on the action tokens and the first latent frame's video tokens
   only. Switch off: equal to FastWAMJoint's (fw:fastwam_joint.py:28-49), action rows True on every video token.
3. Switch on: new values in the future video latents (latent steps 1 and 2) and a new video timestep leave the action
   prediction of _joint_denoise_core unchanged, and infer_actions from different video starting noise gives the same
   actions (largest absolute differences printed; also under bf16 autocast, printed only). Switch off: both change,
   so the check can see a difference.
4. Training smoke: pretrained_train.main on the tiny model and fake cache, 2 optimizer steps, --action-mask
   first_frame: exit 0, finite losses, model.pt config model_kw["action_mask"] == "first_frame", and a model rebuilt
   from that config the way rollout.Policy.load does (build_model(cfg["in_dim"], device, **cfg["model_kw"])) carries
   the mask and loads the weights strictly. A default run's model_kw has no action_mask key (config as before).
5. Two encoder sources (experiments/2026-12-04-first-frame-mask-pair, Hand-off (ii)): check 3 again on a model whose input
   carries two sources (48 VAE + 8 + 12 channels), and the training smoke of check 4 with --config dinov3+c-radiov4 on a
   fake two-source cache (fake channel widths, not the real 1,024 and 1,152).
"""

import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

import proxy_wam as P
from fastwam.models.wan22.fastwam import FastWAM
from fastwam.models.wan22.fastwam_joint import FastWAMJoint

BASE = "25438b61efa0c6b68378b603bc5935cfc1002643"
HERE = Path(__file__).resolve().parent
TINY = {"hidden": 48, "action_hidden": 16, "layers": 2, "heads": 2, "head_dim": 24}
IN_DIM = 56                     # 48 VAE channels + one 8-channel source
SLICES = {"vae": slice(0, 48), "src": slice(48, 56)}
TPF = (P.GRID[0] // P.PATCH[1]) * (P.GRID[1] // P.PATCH[2])
SV = P.LATENT_T * TPF


def base_proxy_wam():
    """proxy_wam.py at BASE, imported as its own module."""
    rel = (HERE / "proxy_wam.py").relative_to(Path(subprocess.check_output(
        ["git", "-C", str(HERE), "rev-parse", "--show-toplevel"], text=True).strip()))
    src = subprocess.check_output(["git", "-C", str(HERE), "show", f"{BASE}:{rel.as_posix()}"], text=True)
    assert "action_mask" not in src, "BASE already has the switch"
    path = Path(tempfile.mkdtemp()) / "proxy_wam_base.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location("proxy_wam_base", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(mod, seed=0, **kw):
    torch.manual_seed(seed)
    return mod.build_model(IN_DIM, "cpu", **TINY, **kw)


def inputs(seed=1, B=2):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)
    bt = {"latents": r(B, IN_DIM, P.LATENT_T, *P.GRID), "action": r(B, P.HORIZON, 7),
          "context": r(B, 16, P.TEXT_DIM), "context_mask": torch.ones(B, 16, dtype=torch.bool), "proprio": r(B, 8),
          "latent_is_pad": torch.zeros(B, P.LATENT_T - 1, dtype=torch.bool),
          "action_is_pad": torch.zeros(B, P.HORIZON, dtype=torch.bool)}
    bt["action_is_pad"][1, -5:] = True
    draws = (r(*bt["latents"].shape), torch.tensor([700.0, 150.0]), r(*bt["action"].shape), torch.tensor([300.0, 900.0]))
    noise = (r(B, IN_DIM, P.LATENT_T, *P.GRID), r(B, P.HORIZON, 7))
    return bt, draws, noise


def loss_and_grads(mod, model, bt, draws):
    model.zero_grad(set_to_none=True)
    loss, parts = mod.training_loss(model, bt, SLICES, draws=draws)
    loss.backward()
    return loss.detach(), {k: float(v) for k, v in parts.items()}, [p.grad.clone() for p in model.parameters()]


def infer(model, bt, noise):
    return P.infer_actions(model, bt["latents"][:, :, 0:1], bt["context"], bt["context_mask"], bt["proprio"],
                           noise=noise)


def check1():
    O = base_proxy_wam()
    bt, draws, noise = inputs()
    mo, mn, md = build(O), build(P, action_mask="all"), build(P)
    so, sn, sd = mo.state_dict(), mn.state_dict(), md.state_dict()
    assert so.keys() == sn.keys() == sd.keys() and all(torch.equal(so[k], sn[k]) and torch.equal(so[k], sd[k]) for k in so)
    assert torch.equal(O._mask(mo, 2, "cpu"), P._mask(mn, 2, "cpu")) and torch.equal(O._mask(mo, 2, "cpu"), P._mask(md, 2, "cpu"))
    lo, po, go = loss_and_grads(O, mo, bt, draws)
    ln, pn, gn = loss_and_grads(P, mn, bt, draws)
    assert torch.equal(lo, ln) and po == pn and all(torch.equal(a, b) for a, b in zip(go, gn)), (lo, ln)
    with torch.no_grad():
        ao = O.infer_actions(mo, bt["latents"][:, :, 0:1], bt["context"], bt["context_mask"], bt["proprio"], noise=noise)
        an = infer(mn, bt, noise)
    assert torch.equal(ao, an)
    print(f"1 ok: switch off equals proxy_wam.py at {BASE[:7]}: state dict, mask, loss {float(lo):.6f} and all "
          f"{len(go)} gradients, infer_actions (exact)")


def check2():
    on, off = build(P, action_mask="first_frame"), build(P)
    m_on, m_off = P._mask(on, 2, "cpu"), P._mask(off, 2, "cpu")
    kw = dict(video_seq_len=SV, action_seq_len=P.HORIZON, video_tokens_per_frame=TPF, device="cpu")
    assert torch.equal(m_on, FastWAM._build_mot_attention_mask(on, **kw))
    assert isinstance(off, FastWAMJoint) and torch.equal(m_off, FastWAMJoint._build_mot_attention_mask(off, **kw))
    assert torch.equal(m_on[:SV], m_off[:SV])                   # video rows (video -> video, video -/-> action)
    assert m_on[SV:, :TPF].all() and not m_on[SV:, TPF:SV].any() and m_on[SV:, SV:].all()
    assert m_off[SV:].all()
    assert not m_on[:SV, SV:].any() and not m_on[:TPF, TPF:SV].any()   # video never sees action; frame 0 sees itself
    try:
        build(P, action_mask="first")
        raise AssertionError("a bad action_mask was accepted")
    except ValueError:
        pass
    print(f"2 ok: masks; {TPF} tokens per latent frame, {SV} video + {P.HORIZON} action tokens; switch on = "
          f"FastWAM._build_mot_attention_mask (action rows: {int(m_on[SV:].sum(1)[0])} of {SV + P.HORIZON} keys), "
          f"switch off = FastWAMJoint's (all {SV + P.HORIZON})")


def future_effect(model, bt, noise, autocast=False):
    """Largest absolute change of the action output when only future video inputs change."""
    B = bt["latents"].shape[0]
    g = torch.Generator().manual_seed(9)
    lat2 = bt["latents"].clone()
    lat2[:, :, 1:] = torch.randn(lat2[:, :, 1:].shape, generator=g) * 3
    ctx, cmask = model._append_proprio_to_context(bt["context"], bt["context_mask"], bt["proprio"])
    a = noise[1]
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        outs = []
        for lat, tv in ((bt["latents"], torch.tensor([700.0, 150.0])), (lat2, torch.tensor([20.0, 990.0]))):
            _, pa = model._joint_denoise_core(latents_video=lat, latents_action=a, timestep_video=tv,
                                              timestep_action=torch.tensor([500.0, 500.0]), context=ctx,
                                              context_mask=cmask, attention_mask=P._mask(model, B, "cpu"),
                                              fuse_vae_embedding_in_latents=True, action_condition=None)
            outs.append(pa.float())
        nv = noise[0].clone()
        nv[:, :, 1:] = torch.randn(nv[:, :, 1:].shape, generator=g)
        x1, x2 = infer(model, bt, noise).float(), infer(model, bt, (nv, noise[1])).float()
    return float((outs[0] - outs[1]).abs().max()), float((x1 - x2).abs().max())


def check3():
    bt, _, noise = inputs()
    on, off = build(P, action_mask="first_frame"), build(P)
    for m in (on, off):
        m.eval()
    d_core_on, d_inf_on = future_effect(on, bt, noise)
    d_core_off, d_inf_off = future_effect(off, bt, noise)
    b_core_on, b_inf_on = future_effect(on, bt, noise, autocast=True)
    print(f"3: largest |change| of the action output when only the future video changes: switch on "
          f"core {d_core_on:.3g}, infer_actions {d_inf_on:.3g} (bf16 autocast: {b_core_on:.3g}, {b_inf_on:.3g}); "
          f"switch off core {d_core_off:.3g}, infer_actions {d_inf_off:.3g}")
    assert d_core_on == 0 and d_inf_on == 0, "switch on: action output depends on the future video"
    assert d_core_off > 0 and d_inf_off > 0, "switch off: no dependence seen, so the check cannot see one"
    print("3 ok: switch on, the action output does not depend on the future video tokens (exact, fp32 CPU)")


def check4(sources=(), config=None):
    import pretrained_train as T
    import pretrained_sizing as S
    from test_pretrained_train import SUITES, LENGTHS, argv, run, model_pt
    from test_pretrained_sizing import TINY as STINY, fake_wan
    from test_proxy_wam import fake_cache
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        fake_cache(d, SUITES.split(","), list(sources), np.random.default_rng(0), n_eps=3, lengths=LENGTHS)
        fake_wan(d / "wan", n_blocks=4)
        cf = ["--config", config] if config else []
        rc, log = run(argv(d, "M", "--max-steps", "2", "--action-mask", "first_frame", *cf))
        assert rc == 0, log[-3000:]
        rc0, log0 = run(argv(d, "D", "--max-steps", "2", *cf))
        assert rc0 == 0, log0[-3000:]
        losses = [json.loads(l[l.index("{"):])["loss"] for l in log.splitlines()
                  if l.startswith("[train") and '{"step"' in l and '"loss"' in l]
        assert losses and all(np.isfinite(losses)), losses
        M, D = model_pt(d, "M"), model_pt(d, "D")
        cfg = M["config"]
        assert cfg["model_kw"].get("action_mask") == "first_frame", cfg["model_kw"]
        assert "action_mask" not in D["config"]["model_kw"], D["config"]["model_kw"]
        assert "action_mask" not in D["config"] and cfg.get("action_mask") == "first_frame"
        cj = (d / "M" / "config.json").read_text()
        assert '"action_mask": "first_frame"' in cj and "action_mask" not in (d / "D" / "config.json").read_text()
        model = P.build_model(cfg["in_dim"], "cpu", **cfg["model_kw"])
        model.load_state_dict(M["model"], strict=True)
        assert model.action_mask == "first_frame"
        if config:
            assert cfg["config"] == config and cfg["in_dim"] == 48 + sum(8 + 4 * i for i in range(len(sources))), cfg
        assert torch.equal(P._mask(model, 1, "cpu"), FastWAM._build_mot_attention_mask(
            model, video_seq_len=SV, action_seq_len=P.HORIZON, video_tokens_per_frame=TPF, device="cpu"))
        diff = max(float((M["model"][k].float() - D["model"][k].float()).abs().max()) for k in M["model"])
        print(f"4 ok ({config or 'none'}, in_dim {cfg['in_dim']}): training smoke, 2 optimizer steps with --action-mask first_frame, exit 0, losses {losses}; "
              f"model.pt config carries the mask and rebuilds strictly; default run's model_kw unchanged "
              f"{sorted(D['config']['model_kw'])}; largest weight difference between the two runs {diff:.3g}")


def check5():
    global IN_DIM, SLICES
    keep = IN_DIM, SLICES
    IN_DIM, SLICES = 68, {"vae": slice(0, 48), "dinov3": slice(48, 56), "c-radiov4": slice(56, 68)}
    try:
        print("5: check 3 with two encoder sources (in_dim 68):")
        check3()
    finally:
        IN_DIM, SLICES = keep
    print("5: check 4 with --config dinov3+c-radiov4:")
    check4(sources=("dinov3", "c-radiov4"), config="dinov3+c-radiov4")
    print("5 ok: two encoder sources")


if __name__ == "__main__":
    check1()
    check2()
    check3()
    check4()
    check5()
    print("all ok")
