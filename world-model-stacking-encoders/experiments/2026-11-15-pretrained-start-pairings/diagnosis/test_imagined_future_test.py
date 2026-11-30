"""Mac tests of imagined_future_test.py on a tiny synthetic model and synthetic data (no Fast-WAM, no cluster data).

Covers the plan's clip draw; the noise generators per SeedSequence([s, i, k]); arm I equal to proxy_wam.infer_actions
bit for bit (also through run_batch, the path run() takes); arms M and N writing only latent steps 1 and 2, with the
video timestep the plan names, the action schedule unchanged and both scheduler steps called every step; the
rollout-noise tensor shared by every clip; the action error masking and the gripper sign agreement; the imagination
error sums; Q, Q_A, Q_B, G, Q_N and the task-level bootstrap; the reading-rule zones, firmness and step 2; the order of
the outcome cases; the read-ahead host batches against the serial ones; the exact card name; the per-checkpoint metrics
files; the input check and the training data path on a synthetic cache in extract_fastwam.py's layout; the
correlate step on fake records.

Fast-WAM is not installed on the Mac: its four modules are replaced by empty stand-ins before proxy_wam is imported
(proxy_wam uses them only in build_model, which these tests never call). The model is a small deterministic module
with FastWAMJoint's inference interface (FakeModel below), not the trained model.

Run on the Mac (from the repository root):
  /opt/homebrew/bin/python3.11 -I -m pytest world-model-stacking-encoders/experiments/2026-11-15-pretrained-start-pairings/diagnosis/test_imagined_future_test.py
or /opt/homebrew/bin/python3.11 -I <this file>
"""

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "src"
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(SRC))


def _stub_fastwam():
    """Empty stand-ins for the Fast-WAM modules proxy_wam imports at the top (used only by build_model)."""
    try:
        import fastwam  # noqa: F401
        return
    except ImportError:
        pass
    mods = {"fastwam": None, "fastwam.models": None, "fastwam.models.wan22": None,
            "fastwam.models.wan22.action_dit": "ActionDiT", "fastwam.models.wan22.fastwam_joint": "FastWAMJoint",
            "fastwam.models.wan22.mot": "MoT", "fastwam.models.wan22.wan_video_dit": "WanVideoDiT"}
    for name, cls in mods.items():
        m = types.ModuleType(name)
        if cls:
            setattr(m, cls, type(cls, (), {}))
        sys.modules[name] = m


_stub_fastwam()
import torch  # noqa: E402
import imagined_future_test as T  # noqa: E402
import proxy_wam as PW  # noqa: E402
import rollout  # noqa: E402


# ---------------------------------------------------------------------------
# A tiny synthetic model with FastWAMJoint's inference interface
# ---------------------------------------------------------------------------

class FakeSched:
    """Flow-matching scheduler with the methods the arms call: build_inference_schedule (timesteps in [0, 1000],
    shifted sigmas), step (x + delta * pred), add_noise ((1 - sigma) x + sigma noise). Counts its step calls."""

    def __init__(self, shift):
        self.shift, self.num_train_timesteps, self.steps = shift, 1000, []

    def _phi(self, u, shift):
        return shift * u / (1 + (shift - 1) * u)

    def build_inference_schedule(self, steps, device=None, dtype=torch.float32):
        sig = self._phi(torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64), self.shift)
        return (sig[:-1] * 1000).to(device=device, dtype=dtype), (sig[1:] - sig[:-1]).to(device=device, dtype=dtype)

    def step(self, pred, delta, x):
        self.steps.append(tuple(x.shape))
        return x + delta * pred

    def add_noise(self, x, noise, t):
        s = (t / self.num_train_timesteps).view(-1, *([1] * (x.dim() - 1))).to(x.dtype)
        return (1 - s) * x + s * noise


class FakeModel(torch.nn.Module):
    """Deterministic stand-in: the action prediction depends on the future latent steps, the timesteps and the
    context, so a change in any of them changes the actions. Records every call's inputs."""

    def __init__(self, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.w = torch.randn(7, generator=g)
        self.infer_video_scheduler, self.infer_action_scheduler = FakeSched(5.0), FakeSched(1.0)
        self.train_video_scheduler = FakeSched(5.0)
        self.calls = []

    def _append_proprio_to_context(self, context, context_mask, proprio):
        return context + proprio.mean(1)[:, None, None], context_mask

    def _build_mot_attention_mask(self, video_seq_len, action_seq_len, video_tokens_per_frame, device):
        return None

    def _joint_denoise_core(self, latents_video, latents_action, timestep_video, timestep_action, context,
                            context_mask, attention_mask, fuse_vae_embedding_in_latents, action_condition):
        self.calls.append({"lat": latents_video.clone(), "a": latents_action.clone(), "tv": timestep_video.clone(),
                           "ta": timestep_action.clone()})
        B = latents_video.shape[0]
        fut = latents_video[:, :, 1:].mean(dim=(1, 2, 3, 4))
        c = context.float().mean(dim=(1, 2))
        t = timestep_video.float() / 1000
        pv = torch.tanh(0.5 * latents_video) + 0.1 * t.view(B, 1, 1, 1, 1)
        pa = -latents_action + (fut + c + t + timestep_action.float() / 1000)[:, None, None] * self.w
        return pv, pa


def fake_inputs(B=3, C=52, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((B, C, 3, 14, 28), generator=g)
    return {"latents": x, "context": torch.randn((B, 4, 8), generator=g),
            "context_mask": torch.ones((B, 4), dtype=torch.bool), "proprio": torch.randn((B, 8), generator=g)}


# ---------------------------------------------------------------------------
# Clips
# ---------------------------------------------------------------------------

def test_clip_draw_order_rng_and_windows():
    # episodes out of order; task ids index task_names; one task with 7 episodes, one with 5, one with 3
    names = ["pick b", "open a", "stack c"]
    eps = [("libero_goal", 9, 30, 0), ("libero_goal", 2, 31, 0), ("libero_goal", 4, 32, 0), ("libero_goal", 7, 33, 0),
           ("libero_goal", 1, 34, 0), ("libero_goal", 5, 35, 0), ("libero_goal", 3, 36, 0),
           ("libero_goal", 11, 40, 1), ("libero_goal", 12, 41, 1), ("libero_goal", 10, 42, 1),
           ("libero_goal", 14, 43, 1), ("libero_goal", 13, 44, 1),
           ("libero_10", 0, 60, 2), ("libero_10", 2, 61, 2), ("libero_10", 1, 62, 2)]
    tasks, clips = T.draw_clips(eps, names)
    assert tasks == [("libero_10", "stack c"), ("libero_goal", "open a"), ("libero_goal", "pick b")]
    rng = np.random.default_rng(0)
    exp = []
    lists = [[(0, 60), (1, 62), (2, 61)], [(10, 42), (11, 40), (12, 41), (13, 44), (14, 43)],
             [(1, 34), (2, 31), (3, 36), (4, 32), (5, 35), (7, 33), (9, 30)]]
    for k, lst in enumerate(lists):
        pick = rng.permutation(len(lst))[:5]
        for e, n in sorted(lst[j] for j in pick):
            for w, t in enumerate((0, n // 3, 2 * n // 3)):
                exp.append((k, e, n, w, t))
    got = [(c["task"], c["episode_id"], c["length"], c["window"], c["t"]) for c in clips]
    assert got == exp
    assert [c["clip"] for c in clips] == list(range(len(clips)))
    assert len(clips) == 3 * (3 + 5 + 5)                          # a task with fewer than 5 gives all of them
    assert all(eps[c["ep_index"]][1] == c["episode_id"] for c in clips)
    # the draw does not depend on the order of the episode list (only on tasks and episode ids)
    perm = list(reversed(eps))
    _, clips2 = T.draw_clips(perm, names)
    assert T.clip_identity(clips2) == T.clip_identity(clips)


# ---------------------------------------------------------------------------
# Noise
# ---------------------------------------------------------------------------

def test_noise_generators_per_seed_sequence():
    dims = {"vae": 48, "dinov3": 3, "c-radiov4": 2, "siglip2": 4}
    s, i = 1, 17
    seed = lambda k: int(np.random.SeedSequence([s, i, k]).generate_state(1)[0])
    assert T.gen_seed(s, i, 2) == seed(2)
    g0 = torch.Generator().manual_seed(seed(0))
    v_exp = torch.randn((48, 3, 14, 28), generator=g0)
    a_exp = torch.randn((32, 7), generator=g0)                    # action noise drawn after the VAE noise, same gen
    g1 = torch.Generator().manual_seed(seed(1))
    d_exp = torch.randn((3, 3, 14, 28), generator=g1)
    g3 = torch.Generator().manual_seed(seed(3))
    l_exp = torch.randn((4, 3, 14, 28), generator=g3)
    v, a = T.clip_noise(s, i, [], dims)
    assert torch.equal(v, v_exp) and torch.equal(a, a_exp)
    v2, a2 = T.clip_noise(s, i, ["dinov3", "siglip2"], dims)
    assert torch.equal(v2[:48], v_exp) and torch.equal(a2, a_exp)   # same VAE and action noise for every checkpoint
    assert torch.equal(v2[48:51], d_exp) and torch.equal(v2[51:], l_exp)
    v3, _ = T.clip_noise(s, i, ["dinov3"], dims)
    assert torch.equal(v3[48:], d_exp)                              # dinov3 noise the same in dinov3 and the pair
    vo, _ = T.clip_noise(0, i, [], dims)
    vi, _ = T.clip_noise(s, i + 1, [], dims)
    assert not torch.equal(vo, v_exp) and not torch.equal(vi, v_exp)
    bv, ba = T.batch_noise(s, [i, 3], ["dinov3"], dims)
    assert bv.shape == (2, 51, 3, 14, 28) and torch.equal(bv[0], v3) and torch.equal(ba[0], a_exp)


def test_rollout_noise_is_request_noise_for_every_clip():
    v, a = T.rollout_batch_noise(rollout.request_noise, 42, 52, 3)
    rv, ra = rollout.request_noise(42, 52)
    assert v.shape == (3, 52, 3, 14, 28) and a.shape == (3, 32, 7)
    assert all(torch.equal(v[b], rv) and torch.equal(a[b], ra) for b in range(3))


# ---------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------

def _run_arm(model, inp, noise, arm):
    x = inp["latents"]
    return T.denoise(model, x[:, :, 0:1], inp["context"], inp["context_mask"], inp["proprio"], noise, PW._mask,
                     arm=arm, future=x if arm == "M" else None, steps=PW.INFER_STEPS)


def test_arm_I_equals_infer_actions_bit_for_bit():
    model, inp = FakeModel(), fake_inputs()
    noise = T.batch_noise(0, [0, 1, 2], ["dinov3"], {"dinov3": 4})
    a, lat = _run_arm(model, inp, noise, "I")
    x = inp["latents"]
    ref = PW.infer_actions(model, x[:, :, 0:1], inp["context"], inp["context_mask"], inp["proprio"], noise=noise)
    assert torch.equal(a, ref)
    assert torch.equal(lat[:, :, 0:1], x[:, :, 0:1])               # observation reset after the last step
    assert len(model.calls) == 2 * PW.INFER_STEPS
    # the starting noise is not modified by the arms (both are cloned)
    assert torch.equal(noise[0], T.batch_noise(0, [0, 1, 2], ["dinov3"], {"dinov3": 4})[0])


def test_arms_M_and_N_write_only_latent_steps_1_and_2():
    inp = fake_inputs()
    x = inp["latents"]
    noise = T.batch_noise(1, [5, 6, 7], ["dinov3"], {"dinov3": 4})
    z = noise[0]
    outs = {}
    for arm in T.ARMS:
        model = FakeModel()
        outs[arm] = _run_arm(model, inp, noise, arm)
        tv, _ = model.infer_video_scheduler.build_inference_schedule(PW.INFER_STEPS, dtype=torch.float32)
        ta, _ = model.infer_action_scheduler.build_inference_schedule(PW.INFER_STEPS, dtype=torch.float32)
        assert len(model.calls) == PW.INFER_STEPS
        # both scheduler steps every step, the video one on the whole tensor
        assert model.infer_video_scheduler.steps == [tuple(x.shape)] * PW.INFER_STEPS
        assert model.infer_action_scheduler.steps == [(3, 32, 7)] * PW.INFER_STEPS
        for k, call in enumerate(model.calls):
            assert torch.equal(call["lat"][:, :, 0:1], x[:, :, 0:1])          # step 0 = observation, every arm
            assert torch.equal(call["ta"], ta[k].expand(3))                   # action schedule unchanged
            if arm == "M":
                want = model.train_video_scheduler.add_noise(x, z, tv[k].expand(3))[:, :, 1:]
                assert torch.equal(call["lat"][:, :, 1:], want)
                assert torch.equal(call["tv"], tv[k].expand(3))
            elif arm == "N":
                assert torch.equal(call["lat"][:, :, 1:], z[:, :, 1:])
                assert torch.equal(call["tv"], tv[0].expand(3))
            else:
                assert torch.equal(call["tv"], tv[k].expand(3))
                if k == 0:
                    assert torch.equal(call["lat"][:, :, 1:], z[:, :, 1:])
                else:                       # the model's own partly denoised guess, not the true future or z
                    assert not torch.equal(call["lat"][:, :, 1:], z[:, :, 1:])
        if arm != "I":
            assert torch.equal(model.calls[0]["a"], noise[1])                # same starting action noise
    # the future's content changes the actions in this model, so the three arms differ
    assert not torch.equal(outs["I"][0], outs["M"][0]) and not torch.equal(outs["I"][0], outs["N"][0])
    # with the true future fully clean at every level the add_noise write is the cached future itself
    s = FakeSched(5.0)
    assert torch.equal(s.add_noise(x, z, torch.zeros(3)), x)


def test_imagination_sums_masks_padded_future_steps():
    x = torch.zeros((2, 5, 3, 14, 28))
    lat = torch.zeros_like(x)
    lat[:, :2, 1] = 1.0                       # group a, step 1: error 1 per value
    lat[:, 2:, 2] = 2.0                       # group b, step 2: error 4 per value
    x[:, 2:, 2] = 3.0
    pad = torch.tensor([[False, False], [False, True]])
    out = T.imagination_sums(lat, x, pad, {"a": slice(0, 2), "b": slice(2, 5)})
    cells = 14 * 28
    sq, n, tr = out["a"]
    assert list(sq) == [2 * cells, 2 * cells] and list(n) == [4 * cells, 2 * cells] and list(tr) == [0, 0]
    sq, n, tr = out["b"]                      # (2 - 3)^2 = 1; clip 1's step 2 is padding
    assert list(sq) == [3 * cells, 0] and list(n) == [6 * cells, 3 * cells] and list(tr) == [27 * cells, 0]


# ---------------------------------------------------------------------------
# Action error
# ---------------------------------------------------------------------------

def test_action_error_masks_dims_and_padded_steps():
    demo = np.zeros((3, 32, 7))
    pred = np.zeros((3, 32, 7))
    pred[:, :, :6] = 1.0                      # motion error 1 per value
    pred[:, :, 6] = 3.0                       # gripper error 9: left out of the primary error
    pred[:, 10:, :6] = 5.0                    # steps past the first 10: out of the primary error
    pad = np.zeros((3, 32), bool)
    pad[1, 4:] = True                         # 4 valid steps among the first 10
    pad[2, :] = True                          # no valid step: NaN (dropped)
    e = T.masked_sq_error(pred, demo, pad)
    assert e[0] == 1.0 and e[1] == 1.0 and np.isnan(e[2])
    pred[1, 5, :6] = 100.0                    # a padded step changes nothing
    assert T.masked_sq_error(pred, demo, pad)[1] == 1.0
    e7 = T.masked_sq_error(pred, demo, pad, 10, 7)
    assert abs(e7[0] - (6 * 1 + 9) / 7) < 1e-12
    e32 = T.masked_sq_error(pred, demo, pad, 32, 6)
    assert abs(e32[0] - (10 * 1 + 22 * 25) / 32) < 1e-12 and e32[1] == T.masked_sq_error(pred, demo, pad)[1]
    m = T.clip_metrics(pred, demo, pad, lambda y: (y + 1) / 2)    # raw gripper in [0, 1]
    assert set(m) == set(T.METRICS)


def test_gripper_sign_agreement_as_rollout_binarizes():
    inv = lambda y: (np.asarray(y) + 1.0) / 2.0          # normalized [-1, 1] -> raw [0, 1]
    demo = np.zeros((1, 32, 7))
    demo[0, :, 6] = np.where(np.arange(32) < 16, 1.0, -1.0)
    pred = demo.copy()
    pred[0, :4, 6] = -0.2                     # wrong side for 4 of the first 10
    pred[0, 20, 6] = 0.3                      # wrong side once after step 16
    pad = np.zeros((1, 32), bool)
    pad[0, 30:] = True
    agree, n = T.gripper_agreement(pred, demo, pad, inv, 10)
    assert (agree[0], n[0]) == (6.0, 10.0)
    agree, n = T.gripper_agreement(pred, demo, pad, inv, 32)
    assert (agree[0], n[0]) == (25.0, 30.0)
    # the executed sign is rollout.to_exec's
    assert np.array_equal(T.exec_gripper_sign(pred, inv)[0], rollout.to_exec(inv(pred))[0, :, 6])


# ---------------------------------------------------------------------------
# Statistics, bootstrap, reading rule, outcome case
# ---------------------------------------------------------------------------

def _metrics_from(err):
    """err: {run: (n,)} primary errors -> the metrics dict statistics() reads (other metrics copies, gripper 1/1)."""
    out = {}
    for r in T.run_names():
        e = np.asarray(err.get(r, err.get(r.split("_")[0] + "_A")), np.float64)
        out[r] = {**{mt: e for mt in T.METRICS if mt[0] == "e"}, "g10_agree": np.ones(len(e)),
                  "g10_n": np.ones(len(e)), "g32_agree": np.ones(len(e)), "g32_n": np.ones(len(e))}
    return out


def _clips(n_tasks, per_task):
    return [{"clip": k * per_task + j, "task": k, "suite": "s", "instruction": f"t{k}", "episode_id": j,
             "length": 30, "window": j % 3, "t": 0} for k in range(n_tasks) for j in range(per_task)]


def test_Q_G_QN_and_bootstrap():
    clips = _clips(4, 3)
    n = len(clips)
    rng = np.random.default_rng(5)
    base = rng.uniform(1, 2, n)
    errs = {}
    for c, (fi, fm, fn) in {"none": (1.0, 0.9, 1.1), "dinov3": (2.0, 1.0, 2.5), "c-radiov4": (1.1, 1.0, 1.2),
                            "siglip2": (1.3, 1.2, 1.4), "dinov3+c-radiov4": (1.0, 1.0, 1.0),
                            "dinov3+siglip2": (1.0, 1.0, 1.0)}.items():
        errs[c] = {"I_A": base * fi, "I_B": base * fi * 1.02, "M_A": base * fm, "M_B": base * fm,
                   "N_A": base * fn, "N_B": base * fn, "I_R41": base * fi, "I_R42": base * fi * 1.1,
                   "I_R43": base * fi * 0.9}
    keep = np.ones(n, bool)
    keep[4] = False                           # one dropped clip, the same for every checkpoint
    metrics = {c: _metrics_from(e) for c, e in errs.items()}
    st = T.statistics(clips, metrics, {}, keep, np.zeros(n, bool))
    E = lambda c, arm, s=("A", "B"): np.mean([errs[c][f"{arm}_{x}"] for x in s], axis=0)[keep].mean()
    q = E("dinov3", "I") / E("none", "I")
    assert abs(st["single"]["dinov3"]["Q"] - q) < 1e-12
    assert abs(st["single"]["dinov3"]["Q_A"] - E("dinov3", "I", ("A",)) / E("none", "I", ("A",))) < 1e-12
    assert abs(st["single"]["dinov3"]["Q_N"] - E("dinov3", "N") / E("none", "N")) < 1e-12
    g = 1 - (E("dinov3", "M") - E("none", "M")) / (E("dinov3", "I") - E("none", "I"))
    assert abs(st["single"]["dinov3"]["G"] - g) < 1e-12
    assert st["single"]["c-radiov4"]["G"] is None             # not "clearly worse": no G
    assert st["n_dropped"] == 1 and st["dropped_clips"] == [4] and st["n_tasks_bootstrap"] == 4
    # bootstrap: default_rng(0).integers(0, K, K) per draw; a task drawn twice counts twice; one draw for num and den
    r0 = np.random.default_rng(0)
    d0 = r0.integers(0, 4, 4)
    task = np.array([c["task"] for c in clips])

    def e_draw(c, arm, draw):
        err = np.mean([errs[c][f"{arm}_{x}"] for x in ("A", "B")], axis=0)
        sel = np.concatenate([np.flatnonzero(keep & (task == t)) for t in draw])
        return err[sel].mean()

    b = T.Boot(task, keep)
    assert np.array_equal(b.counts[0], np.bincount(d0, minlength=4))
    assert abs(b.E(np.mean([errs["dinov3"]["I_A"], errs["dinov3"]["I_B"]], axis=0))[0] - e_draw("dinov3", "I", d0)) < 1e-12
    qd = np.array([e_draw("dinov3", "I", r) / e_draw("none", "I", r)
                   for r in (np.random.default_rng(0).integers(0, 4, 4) for _ in range(1))])
    draws = (b.E(np.mean([errs["dinov3"]["I_A"], errs["dinov3"]["I_B"]], axis=0))
             / b.E(np.mean([errs["none"]["I_A"], errs["none"]["I_B"]], axis=0)))
    assert abs(draws[0] - qd[0]) < 1e-12 and len(draws) == T.N_BOOT
    assert st["single"]["dinov3"]["Q_interval"] == [float(x) for x in np.percentile(draws, T.CI)]
    # reading: dinov3 Q 2.0 -> clearly worse, firm; G = 1 - 0.1/1 = 0.9 -> goes away; Q_N 2.27 -> label; case 1
    rd = st["reading"]["dinov3"]
    assert rd["zone"] == T.CLEAR and rd["firm"] and rd["step2"] == T.AWAY and T.QN_LABEL in rd["labels"]
    assert st["reading"]["c-radiov4"]["treated_as"] == T.ABOUT
    assert st["reading"]["siglip2"]["zone"] == T.UNCLEAR
    assert st["outcome"]["case"] == 1 and st["outcome"]["goes_away"] == ["dinov3"]
    # descriptive: pairs have no reading; recovery share; rollout spread; window and task tables; B over A
    assert "dinov3+c-radiov4" in st["pairs_descriptive"] and "dinov3+c-radiov4" not in st["reading"]
    rec = (E("dinov3", "N") - E("dinov3", "I")) / (E("dinov3", "N") - E("dinov3", "M"))
    assert abs(st["descriptive"]["recovery_share"]["dinov3"] - rec) < 1e-12
    rn = st["descriptive"]["rollout_noise"]["none"]
    assert abs(rn["rollout_largest_over_smallest"] - 1.1 / 0.9) < 1e-12
    assert abs(rn["AB_largest_over_smallest"] - 1.02) < 1e-12
    assert abs(st["descriptive"]["none_I_B_over_A"] - 1.02) < 1e-12
    assert len(st["descriptive"]["per_task"]) == 4 and set(st["descriptive"]["by_window"]) == {"0", "one third", "two thirds"}
    assert abs(st["descriptive"]["per_task"][0]["Q"]["dinov3"] - 2.0) < 1e-12
    json.dumps(T.clean_json(st), allow_nan=False)


def test_zones_edges_and_better_label():
    assert T.zone(1.2) == T.ABOUT and T.zone(1.2000001) == T.UNCLEAR
    assert T.zone(1.5) == T.CLEAR and T.zone(1.4999999) == T.UNCLEAR and T.zone(0.5) == T.ABOUT
    r = T.read_encoder(1 / 1.2, 0.8, 0.82, [0.7, 0.9], None, 0.9)
    assert r["zone"] == T.ABOUT and r["better_than_none"] and T.BETTER_LABEL in r["labels"] and r["firm"]
    r = T.read_encoder(0.9, 0.8, 0.95, [0.7, 1.1], None, 0.9)
    assert not r["better_than_none"] and r["treated_as"] == T.ABOUT
    assert T.g_zone(2 / 3) == T.AWAY and T.g_zone(1 / 3) == T.STAYS and T.g_zone(0.5) == T.ATTR_UNCLEAR
    assert T.g_zone(-0.4) == T.STAYS and T.g_zone(1.3) == T.AWAY


def test_firmness_rules():
    # Q_A in another zone -> not firm -> treated unclear, no step 2
    r = T.read_encoder(1.6, 1.45, 1.7, [1.2, 2.0], 0.9, 1.0)
    assert r["zone"] == T.CLEAR and not r["firm"] and r["treated_as"] == T.UNCLEAR and r["step2"] is None
    # clearly worse but the interval includes 1.0 -> not firm
    r = T.read_encoder(1.6, 1.6, 1.6, [1.0, 2.0], 0.9, 1.0)
    assert not r["firm"] and "includes 1.0" in r["not_firm_because"][0]
    r = T.read_encoder(1.6, 1.6, 1.6, [1.0001, 2.0], 0.2, 1.6)
    assert r["firm"] and r["step2"] == T.STAYS and T.QN_LABEL in r["labels"]
    # the interval rule applies only to "clearly worse"
    r = T.read_encoder(1.1, 1.1, 1.1, [0.8, 1.3], None, 1.0)
    assert r["firm"] and r["treated_as"] == T.ABOUT
    # about the same zone with Q_B unclear -> not firm
    r = T.read_encoder(1.1, 1.1, 1.3, [0.9, 1.3], None, 1.0)
    assert not r["firm"] and r["treated_as"] == T.UNCLEAR
    # Q_N label only below a firm clearly-worse reading
    r = T.read_encoder(1.0, 1.0, 1.0, [0.9, 1.1], None, 2.0)
    assert T.QN_LABEL not in r["labels"]


def _rd(zone_, step2=None, firm=True):
    return {"treated_as": zone_ if firm else T.UNCLEAR, "step2": step2}


def test_outcome_cases_in_order():
    oc = T.outcome_case
    # case 1 beats case 2: one goes away, another stays
    assert oc({"a": _rd(T.CLEAR, T.AWAY), "b": _rd(T.CLEAR, T.STAYS), "c": _rd(T.ABOUT)})["case"] == 1
    assert oc({"a": _rd(T.CLEAR, T.ATTR_UNCLEAR), "b": _rd(T.UNCLEAR), "c": _rd(T.ABOUT)})["case"] == 2
    assert oc({"a": _rd(T.CLEAR, T.STAYS), "b": _rd(T.ABOUT), "c": _rd(T.ABOUT)})["case"] == 2
    assert oc({"a": _rd(T.ABOUT), "b": _rd(T.ABOUT), "c": _rd(T.ABOUT)})["case"] == 3
    assert oc({"a": _rd(T.ABOUT), "b": _rd(T.UNCLEAR), "c": _rd(T.ABOUT)})["case"] == 4
    # a not-firm "clearly worse" counts as unclear: case 4, not 2
    assert oc({"a": _rd(T.CLEAR, None, firm=False), "b": _rd(T.ABOUT), "c": _rd(T.ABOUT)})["case"] == 4
    assert oc({"a": _rd(T.ABOUT, None, firm=False), "b": _rd(T.ABOUT), "c": _rd(T.ABOUT)})["case"] == 4
    assert all(k in T.OUTCOME_TEXT for k in (1, 2, 3, 4))


def test_gap_share_and_spread():
    assert abs(T.gap_share(1.1, 1.0, 2.0, 1.0) - 0.9) < 1e-12
    assert T.gap_share(1.0, 1.0, 1.0, 1.0) is None and T.gap_share(1.0, 1.0, 0.9, 1.0) is None
    assert T.spread([2.0, 1.0, 4.0]) == 4.0 and T.spread([1.0, None]) is None and T.spread([0.0, 1.0]) is None
    lo_hi, bad = T.interval([1.0, np.inf, 2.0, np.nan, 3.0])
    assert bad == 2 and lo_hi == [float(x) for x in np.percentile([1.0, 2.0, 3.0], T.CI)]


# ---------------------------------------------------------------------------
# The training data path, the input check and run_batch on a synthetic cache
# ---------------------------------------------------------------------------

def _write_cache(root, suites, dims, seed=0):
    """A cache in extract_fastwam.py's layout: meta/<suite>.npz, vae/<suite>/ep*.npy (n, 3, 14, 28, 48) float16,
    <source>/<suite>/ep*.npy (n, 14, 28, D) float16 + .stats.npy (count, sum, sum of squares), and T5 files."""
    import t5_cache
    rng = np.random.default_rng(seed)
    tasks = set()
    for s, eps in suites.items():
        ids, lens, task_l, act, st, epi = [], [], [], [], [], []
        for e, n, task in eps:
            ids.append(e), lens.append(n), task_l.append(task)
            tasks.add(task)
            act.append(rng.uniform(-1, 1, (n, 7)).astype(np.float32))
            act[-1][:, 6] = rng.choice([0.0, 1.0], n)
            st.append(rng.normal(size=(n, 8)).astype(np.float32))
            epi.append(np.full(n, e))
            d = Path(root) / "vae" / s
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / f"ep{e:06d}.npy", rng.normal(size=(n, 3, 14, 28, 48)).astype(np.float16))
            for src, D in dims.items():
                d = Path(root) / src / s
                d.mkdir(parents=True, exist_ok=True)
                f = (rng.normal(size=(n, 14, 28, D)) * 3 + 1).astype(np.float16)
                np.save(d / f"ep{e:06d}.npy", f)
                f64 = f.astype(np.float64).reshape(-1, D)
                np.save(d / f"ep{e:06d}.stats.npy", np.stack([np.full(D, len(f64)), f64.sum(0), (f64 ** 2).sum(0)]))
        (Path(root) / "meta").mkdir(parents=True, exist_ok=True)
        np.savez(Path(root) / "meta" / f"{s}.npz", episode_ids=np.array(ids), lengths=np.array(lens),
                 tasks=np.array(task_l), action=np.concatenate(act), state=np.concatenate(st),
                 episode_index=np.concatenate(epi))
    t5 = Path(root) / "t5"
    t5.mkdir()
    for task in tasks:
        torch.save({"context": torch.randn(128, 4096).to(torch.bfloat16), "mask": torch.ones(128, dtype=torch.bool)},
                   t5_cache.cache_path(t5, t5_cache.prompt_of(task)))
    return t5


def test_prefetched_batches_equal_serial_batches():
    """The read-ahead path gives the same host batches, in the same order, as the serial one, and reads each
    (episode, source) file the same number of times (batches that share an episode read it once)."""
    with tempfile.TemporaryDirectory() as tmp:
        dims = {"dinov3": 4, "siglip2": 3}
        suites = {"libero_goal": [(3, 20, "open the drawer"), (1, 18, "open the drawer"), (2, 25, "put the bowl"),
                                  (5, 22, "put the bowl"), (4, 19, "put the bowl")],
                  "libero_10": [(0, 30, "turn on the stove"), (7, 26, "turn on the stove")]}
        t5 = _write_cache(tmp, suites, dims)
        data = PW.Data(tmp, list(suites), ["dinov3", "siglip2"], t5)
        _, clips = T.draw_clips(data.episodes, data.tasks)
        srcs = [PW.VAE] + data.sources

        class Counting:
            def __init__(self, d):
                self.d, self.calls = d, {}

            def load_file(self, key, src):
                self.calls[key, src] = self.calls.get((key, src), 0) + 1
                return self.d.load_file(key, src)

            def assemble(self, windows, cache):
                return self.d.assemble(windows, cache)

        for bs in (1, 2, 4):                    # batch boundaries inside and between episodes
            batches = [clips[b:b + bs] for b in range(0, len(clips) - len(clips) % bs, bs)]
            cs, cp = Counting(data), Counting(data)
            ser = list(T.serial_host_batches(cs, batches, srcs))
            for threads, ahead in ((4, 1), (2, 2)):
                cp.calls = {}
                pre = list(T.prefetched_host_batches(cp, batches, srcs, threads=threads, ahead=ahead))
                assert len(pre) == len(ser) == len(batches)
                for a, b in zip(ser, pre):
                    assert sorted(a) == sorted(b)
                    for k in a:
                        assert a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k]), (bs, k)
                assert cp.calls == cs.calls, (bs, threads, ahead)
            assert all(v == 1 for v in cs.calls.values())          # clips of an episode are consecutive


def test_data_path_input_check_and_run_batch():
    with tempfile.TemporaryDirectory() as tmp:
        dims = {"dinov3": 4, "siglip2": 3}
        suites = {"libero_goal": [(3, 20, "open the drawer"), (1, 18, "open the drawer"), (2, 25, "put the bowl")],
                  "libero_10": [(0, 30, "turn on the stove")]}
        t5 = _write_cache(tmp, suites, dims)
        data = PW.Data(tmp, list(suites), ["dinov3", "siglip2"], t5)
        data.context_dev = data.context
        tasks, clips = T.draw_clips(data.episodes, data.tasks)
        assert tasks == [("libero_10", "turn on the stove"), ("libero_goal", "open the drawer"),
                         ("libero_goal", "put the bowl")]
        assert len(clips) == 3 * 4
        cb = clips[:4]
        cache = {}
        for x in cb:
            k = (x["suite"], x["episode_id"])
            cache[k] = {src: data.load_file(k, src) for src in [PW.VAE] + data.sources}
        windows = np.array([[x["ep_index"], x["t"]] for x in cb], np.int64)
        bt = PW.to_device(data.assemble(windows, cache), data, "cpu")
        assert bt["latents"].shape == (4, 48 + 4 + 3, 3, 14, 28)
        for row in range(4):
            chk = T.input_check(data, cb[row], bt, row, tmp, PW)
            assert chk["max_abs_diff"] <= T.INPUT_TOL and chk["action_is_pad_equal"]
        # a wrong row is caught
        try:
            T.input_check(data, cb[0], bt, 3, tmp, PW)
            raise AssertionError("mismatched inputs not caught")
        except T.CheckFailed:
            pass
        # stats check against a config built as pretrained_train.py writes it
        cfg = {"action_norm": data.a_norm.state(), "state_norm": data.s_norm.state(), "dims": data.dims,
               "in_dim": data.in_dim, "feature_stats": {k: [m.tolist(), s.tolist()] for k, (m, s) in data.fstats.items()}}
        assert all(T.check_data_stats(data, cfg).values())
        cfg["feature_stats"]["dinov3"][1][0] += 1e-3
        try:
            T.check_data_stats(data, cfg)
            raise AssertionError("different feature stats not caught")
        except T.CheckFailed:
            pass
        # run_batch: arm I equals infer_actions (the run's own check), every run present, metrics finite
        model = FakeModel()
        ids = [x["clip"] for x in cb]
        res, ims, chk = T.run_batch(model, PW, rollout.request_noise, bt, ids, data.sources, data.dims,
                                    data.channel_slices(), data.a_norm.inverse, "cpu", check_arm_i=True)
        assert [c["max_abs_diff"] for c in chk] == [0.0, 0.0] and all(c["equal"] for c in chk)
        assert sorted(res) == sorted(T.run_names()) and sorted(ims) == ["I_A", "I_B"]
        assert all(np.isfinite(res[r]["e10_6"]).all() for r in res)
        assert set(ims["I_A"]) == {"vae", "dinov3", "siglip2"}
        # the schedule check on the fake schedulers
        sc = T.schedule_check(model, bt["latents"], T.batch_noise(0, ids, data.sources, data.dims)[0], 10)
        assert len(sc["tv_levels"]) == 10 and not sc["has_clean_level"]
        assert sc["add_noise_at_t0_max_abs_diff_future"] == 0.0
        s0 = sc["tv_levels"][0]
        assert abs(s0["share_of_training_draws_at_or_below"] - s0["sigma"] / (5 - 4 * s0["sigma"])) < 1e-12


def _install_run_fakes():
    """The stand-ins run() needs on the Mac, installed in this process: the CUDA calls as no-ops and an L4's card name,
    FakeModel for PW.build_model, the plan's 40-task check set to the synthetic cache's 3 tasks. It is also set as
    T.CHILD_INIT, so each checkpoint's child process (a fresh interpreter that sees none of this process's changes)
    installs the same ones before its work."""
    torch.cuda.is_available = lambda: True
    torch.cuda.get_device_name = lambda i=0: "NVIDIA L4"
    torch.cuda.reset_peak_memory_stats = torch.cuda.synchronize = torch.cuda.empty_cache = lambda *a, **k: None
    torch.cuda.max_memory_allocated = lambda *a, **k: 0
    PW.build_model = lambda in_dim, device, **kw: FakeModel(seed=kw.get("seed_for_test", 0))
    T.N_TASKS = 3


def _killed_child():
    """CHILD_INIT for the test of a child killed before it sends its result (as an OOM kill does)."""
    import os
    import signal
    os.kill(os.getpid(), signal.SIGKILL)


@contextlib.contextmanager
def _run_fakes():
    saved = {k: getattr(torch.cuda, k) for k in ("is_available", "get_device_name", "reset_peak_memory_stats",
                                                 "synchronize", "max_memory_allocated", "empty_cache")}
    saved_build, saved_ntasks, saved_init = PW.build_model, T.N_TASKS, T.CHILD_INIT
    try:
        _install_run_fakes()
        T.CHILD_INIT = _install_run_fakes
        yield
    finally:
        for k, v in saved.items():
            setattr(torch.cuda, k, v)
        PW.build_model, T.N_TASKS, T.CHILD_INIT = saved_build, saved_ntasks, saved_init


def _fake_run_setup(tmp, seed=None, corrupt=()):
    """A synthetic cache and six fake checkpoints under tmp; returns (t5 dir, the --ckpt and --ckpt-sha arguments).
    seed: {config: seed recorded in its config} (default 0); corrupt: configs whose model.pt is not a checkpoint."""
    dims = {"dinov3": 4, "c-radiov4": 2, "siglip2": 3}
    suites = {"libero_goal": [(3, 20, "open the drawer"), (1, 18, "open the drawer"), (2, 25, "put the bowl")],
              "libero_10": [(0, 30, "turn on the stove")]}
    t5 = _write_cache(tmp, suites, dims)
    ck, sha = [], []
    for c in T.CONFIGS:
        srcs = PW.config_sources(c)
        data = PW.Data(tmp, list(suites), srcs, t5)
        cfg = {"config": c, "seed": (seed or {}).get(c, 0), "sources": [PW.VAE] + srcs, "suites": ",".join(suites),
               "dims": data.dims, "in_dim": data.in_dim, "model_kw": {"seed_for_test": len(srcs)},
               "git_commit": "test", "action_norm": data.a_norm.state(), "state_norm": data.s_norm.state(),
               "feature_stats": {k: [m.tolist(), s.tolist()] for k, (m, s) in data.fstats.items()}}
        p = Path(tmp) / "runs" / c.replace("+", "-") / "model.pt"
        p.parent.mkdir(parents=True)
        if c in corrupt:
            p.write_bytes(b"not a checkpoint")
        else:
            torch.save({"model": FakeModel().state_dict(), "config": cfg}, p)
        ck += ["--ckpt", f"{c}={p}"]
        sha += ["--ckpt-sha", f"{c}={T.sha256_file(p)}"]
    return t5, ck + sha


def _main(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        rc = T.main(argv)
    return rc, buf.getvalue()


def test_run_end_to_end_on_fake_checkpoints():
    """run() itself, in both modes, on a synthetic cache and six fake checkpoints (FakeModel, CPU), each checkpoint in its
    own child process (the default path). The CUDA calls are replaced by no-ops and the card name by an L4's; the plan's
    40-task check is set to this cache's 3 tasks (_install_run_fakes, in this process and in every child)."""
    with _run_fakes(), tempfile.TemporaryDirectory() as tmp:
        t5, ckargs = _fake_run_setup(tmp)
        for mode in ("dry", "full"):
            out = Path(tmp) / f"out-{mode}"
            argv = ["run", "--feats", tmp, "--t5", str(t5), *ckargs, "--out-dir", str(out), "--batch-size", "4",
                    "--device", "cpu"] + (["--dry-run"] if mode == "dry" else [])
            rc, log = _main(argv)
            assert rc == 0, log[-3000:]
            assert "=== DONE CHECKS" in log and "arm I vs proxy_wam.infer_actions, none: largest absolute " \
                                                 "difference 0" in log
            res = json.loads((out / "result.json").read_text())
            pc = res["pipeline_checks"]
            assert all(v["max_abs_diff"] == 0.0 for v in pc["arm_I_vs_infer_actions"].values())
            assert pc["clip_list_equal_across_checkpoints"] and pc["n_tasks"] == 3
            assert set(pc["inputs"]) == set(T.CONFIGS) and len(pc["schedule"]["none"]["tv_levels"]) == 10
            if mode == "dry":
                assert "statistics" not in res and "=== SUMMARY" not in log and pc["n_clips_run"] == 8
                assert len(pc["arm_I_vs_infer_actions"]["none"]["checked"]) == 2 * 2      # 2 batches x 2 seeds
            else:
                st = res["statistics"]
                assert "=== SUMMARY" in log and pc["n_clips_run"] == 12 == st["n_clips"]
                assert st["outcome"]["case"] in (1, 2, 3, 4) and set(st["reading"]) == set(T.SINGLE)
                assert set(st["pairs_descriptive"]) == set(T.PAIRS)
                assert len(st["per_clip"]["none"]["I_A"]["e10_6"]) == 12
                assert len(pc["arm_I_vs_infer_actions"]["none"]["checked"]) == 2           # first batch only
            # per-checkpoint metrics files: full run only, the same values as result.json
            saved_files = sorted(p.name for p in out.glob("metrics-*.json"))
            if mode == "dry":
                assert saved_files == []
            else:
                assert saved_files == sorted(f"metrics-{c.replace('+', '-')}.json" for c in T.CONFIGS)
                for c in T.CONFIGS:
                    mj = json.loads(T.checkpoint_metrics_path(out, c).read_text())
                    assert mj["per_clip"] == st["per_clip"][c] and mj["config"] == c
                    assert set(mj["imagination_sums"]) == {"I_A", "I_B"}
            # nothing is overwritten
            assert _main(argv)[0] == 3
        # the card check is exact: an L40S (its name contains "L4") is refused before anything is written
        torch.cuda.get_device_name = lambda i=0: "NVIDIA L40S"
        out = Path(tmp) / "out-l40s"
        argv = ["run", "--feats", tmp, "--t5", str(t5), *ckargs, "--out-dir", str(out), "--device", "cpu"]
        rc, log = _main(argv)
        assert rc == 3 and "NVIDIA L40S" in log and not out.exists()


MEM_KEYS = {"VmRSS", "VmHWM", "RssAnon", "RssFile", "cgroup_memory_current", "cgroup_memory_peak"}


def test_child_process_path_equals_in_process_path():
    """The default path (each checkpoint's whole work in its own spawned child process) and --in-process (the same
    function in this process, the path before the OOM fix) give the same result.json apart from "timing" (same content
    and key order: clip order, noise, metrics and statistics) and the same per-checkpoint metrics files, in both modes.
    timing.configs.<c> carries the host memory after the load, at the end and after the checkpoint ended. A CheckFailed
    in a child is exit 3 with its message; any other failure in a child, or a child killed before it sends its result,
    is exit 2."""
    with _run_fakes(), tempfile.TemporaryDirectory() as tmp:
        t5, ckargs = _fake_run_setup(tmp)
        for mode in ("dry", "full"):
            got = {}
            for path in ("child", "in-process"):
                out = Path(tmp) / f"out-{mode}-{path}"
                argv = ["run", "--feats", tmp, "--t5", str(t5), *ckargs, "--out-dir", str(out), "--batch-size", "4",
                        "--device", "cpu"] + (["--dry-run"] if mode == "dry" else []) + \
                       (["--in-process"] if path == "in-process" else [])
                rc, log = _main(argv)
                assert rc == 0, log[-3000:]
                got[path] = (json.loads((out / "result.json").read_text()),
                             {p.name: p.read_bytes() for p in sorted(out.glob("metrics-*.json"))})
            (res_c, files_c), (res_i, files_i) = got["child"], got["in-process"]
            t_c, t_i = res_c.pop("timing"), res_i.pop("timing")
            assert t_c["checkpoint_process"] != t_i["checkpoint_process"]
            assert json.dumps(res_c) == json.dumps(res_i), mode
            assert ("statistics" in res_c) == (mode == "full")
            assert files_c == files_i and len(files_c) == (6 if mode == "full" else 0)
            for t in (t_c, t_i):
                assert list(t["configs"]) == list(T.CONFIGS)
                for v in t["configs"].values():
                    for k in ("host_memory_after_load", "host_memory_at_end", "host_memory_after_checkpoint_parent"):
                        assert set(v[k]) == MEM_KEYS, (k, v[k])
                        assert all(x is None or x > 0 for x in v[k].values())
        # a CheckFailed in a child: exit 3 with its message, as in this process
        tmp2 = Path(tmp) / "seed1"
        tmp2.mkdir()
        t5b, ckb = _fake_run_setup(str(tmp2), seed={"dinov3": 1})
        for extra in ([], ["--in-process"]):
            argv = ["run", "--feats", str(tmp2), "--t5", str(t5b), *ckb, "--out-dir", str(tmp2 / f"out{len(extra)}"),
                    "--batch-size", "4", "--device", "cpu", "--dry-run"] + extra
            rc, log = _main(argv)
            assert rc == 3 and "CHECK FAILED: not the dinov3 seed 0 checkpoint" in log, (extra, log[-2000:])
        # any other failure in a child (a model.pt that is not a checkpoint): exit 2, with the child's traceback
        tmp3 = Path(tmp) / "corrupt"
        tmp3.mkdir()
        t5c, ckc = _fake_run_setup(str(tmp3), corrupt=("dinov3",))
        for extra in ([], ["--in-process"]):
            argv = ["run", "--feats", str(tmp3), "--t5", str(t5c), *ckc, "--out-dir", str(tmp3 / f"out{len(extra)}"),
                    "--batch-size", "4", "--device", "cpu", "--dry-run"] + extra
            rc, log = _main(argv)
            assert rc == 2, (extra, log[-2000:])
            if not extra:
                assert "dinov3: the child process failed" in log and "Traceback" in log, log[-2000:]
        # a child killed before it sends its result (as an OOM kill): exit 2, the signal named
        T.CHILD_INIT = _killed_child
        argv = ["run", "--feats", tmp, "--t5", str(t5), *ckargs, "--out-dir", str(Path(tmp) / "out-killed"),
                "--batch-size", "4", "--device", "cpu", "--dry-run"]
        rc, log = _main(argv)
        assert rc == 2 and "none: the child process ended with exit code -9" in log, log[-2000:]


# ---------------------------------------------------------------------------
# Correlate, imports, CLI
# ---------------------------------------------------------------------------

def test_correlate_on_fake_records():
    with tempfile.TemporaryDirectory() as tmp:
        rates = {"none": [1.0, 0.8, 0.6], "dinov3": [0.9, 0.4, 0.6], "c-radiov4": [0.5, 0.8, 0.0],
                 "siglip2": [0.5, 0.8, 0.6]}
        recs = {}
        for c, rr in rates.items():
            files = []
            for sh in range(4):
                p = Path(tmp) / f"{c}-{sh}.jsonl"
                lines = []
                for k, r in enumerate(rr):
                    for trial in range(sh * 5, sh * 5 + 5):
                        lines.append(json.dumps({"suite": "libero_goal", "episode_id": k * 1000 + trial, "eval_seed": 41,
                                                 "instruction": f"task {k}", "success": int(trial < r * 20)}))
                p.write_text("\n".join(lines) + "\n")
                files.append(p)
            recs[c] = files
        per_task = [{"suite": "libero_goal", "instruction": f"task {k}",
                     "Q": {"dinov3": [2.0, 3.0, 1.0][k], "c-radiov4": [1.0, 1.0, 1.0][k], "siglip2": [3.0, 2.0, 1.0][k]}}
                    for k in range(3)]
        out = T.correlate({"statistics": {"descriptive": {"per_task": per_task}}}, recs)
        assert abs(out["spearman"]["dinov3"]["spearman"] - 1.0) < 1e-12     # drops 0.1, 0.4, 0.0
        assert out["spearman"]["c-radiov4"]["spearman"] is None            # constant Q
        assert abs(out["spearman"]["siglip2"]["spearman"] - T.spearman([3, 2, 1], [0.5, 0, 0])) < 1e-12
        bad = [dict(per_task[0], instruction="other")] + per_task[1:]
        try:
            T.correlate({"statistics": {"descriptive": {"per_task": bad}}}, recs)
            raise AssertionError("unknown task not caught")
        except T.CheckFailed:
            pass


def test_import_needs_no_torch_and_help_runs():
    code = "import sys; sys.path.insert(0, %r); import imagined_future_test; print('torch' in sys.modules)" % str(HERE)
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "False", out
    h = subprocess.run([sys.executable, "-I", str(HERE / "imagined_future_test.py"), "--help"], capture_output=True,
                       text=True)
    assert h.returncode == 0 and "correlate" in h.stdout


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok {name}")
    print(f"{len(tests)} tests passed")
