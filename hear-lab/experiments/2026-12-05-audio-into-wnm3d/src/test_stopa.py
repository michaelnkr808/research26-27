"""Stop A unit tests on the Mac (no WNM-3D, no peft, no GPU): a tiny made-up model with the release's block structure
(CausalWanAttentionBlock's forward as released, self- and cross-attention with q, k, v, o, k_img, v_img, ffn.0 and
ffn.2) and a small stand-in for peft's LoRA injection. The real model, peft and the GPU are exercised on the machine by
stopa_measure.py zeroinit (RUN-stopa.md). Run: /opt/homebrew/bin/python3.11 -m unittest -v test_stopa
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stopa_common as C  # noqa: E402
import stopa_patch as P  # noqa: E402
import stopa_audio as A  # noqa: E402
import stopa_measure as M  # noqa: E402
import stopa_runtime as R  # noqa: E402

DIM, HEADS, LAYERS, FFN = 16, 4, 3, 32


# ============================================================================================ made-up model
class Attn(nn.Module):
    def __init__(self, img=False):
        super().__init__()
        for n in ("q", "k", "v", "o") + (("k_img", "v_img") if img else ()):
            setattr(self, n, nn.Linear(DIM, DIM))

    def forward(self, x, context=None, **kw):
        c = x if context is None else context
        q, k, v = self.q(x), self.k(c), self.v(c)
        y = self.o(F.scaled_dot_product_attention(q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1)).squeeze(1))
        return y if context is not None else (y, None)


class SelfAttn(Attn):
    def forward(self, x, freqs=None, freqs_action=None, freqs_state=None, action_register_length=None,
                kv_cache=None, is_tf=True, current_start_frame=0, past_obs_seq_len=None):
        return Attn.forward(self, x)


class CrossAttn(Attn):
    def __init__(self):
        super().__init__(img=True)

    def forward(self, x, context, crossattn_cache=None):
        return Attn.forward(self, x, context) + 0.1 * self.k_img(x)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.eps = 1e-6
        self.modulation = nn.Parameter(torch.randn(1, 6, DIM) / DIM ** 0.5)
        self.self_attn = SelfAttn()
        self.cross_attn = CrossAttn()
        self.norm1 = nn.LayerNorm(DIM, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(DIM, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(DIM)
        self.ffn = nn.Sequential(nn.Linear(DIM, FFN), nn.GELU(approximate="tanh"), nn.Linear(FFN, DIM))

    def forward(self, x, e, freqs, freqs_action, freqs_state, action_register_length, context, kv_cache=None,
                crossattn_cache=None, current_start_frame=0, is_tf=True, past_obs_seq_len=None):
        # the release's CausalWanAttentionBlock.forward (7fe2d5f, lines 1589 to 1627), structure kept
        e = (self.modulation.unsqueeze(1) + e).chunk(6, dim=2)
        L = x.shape[1]
        aligned = []
        for part in e:
            L_e = part.shape[1]
            if L_e == L:
                aligned.append(part)
            elif L_e >= L:
                aligned.append(part[:, :L])
            else:
                repeat = (L + L_e - 1) // L_e
                aligned.append(part.repeat_interleave(repeat, dim=1)[:, :L])
        e = tuple(aligned)
        y, updated_kv_cache = self.self_attn(x=(self.norm1(x) * (1 + e[1].squeeze(2)) + e[0].squeeze(2)), freqs=freqs,
                                             freqs_action=freqs_action, freqs_state=freqs_state,
                                             action_register_length=action_register_length, kv_cache=kv_cache,
                                             is_tf=is_tf, current_start_frame=current_start_frame,
                                             past_obs_seq_len=past_obs_seq_len)
        x = x + (y * e[2].squeeze(2))

        def cross_attn_ffn(x, context, e):
            x = x + self.cross_attn(self.norm3(x), context)
            y = self.ffn((self.norm2(x) * (1 + e[4].squeeze(2)) + e[3].squeeze(2)))
            x = x + (y * e[5].squeeze(2))
            return x
        x = cross_attn_ffn(x, context, e)
        return x, updated_kv_cache


class Core(nn.Module):
    def __init__(self, checkpoint=False):
        super().__init__()
        self.dim, self.num_heads, self.num_layers = DIM, HEADS, LAYERS
        self.blocks = nn.ModuleList([Block() for _ in range(LAYERS)])
        self.state_encoder = nn.Linear(4, DIM)
        self.action_encoder = nn.Linear(4, DIM)
        self.action_decoder = nn.Linear(DIM, 4)
        self.checkpoint = checkpoint

    def forward(self, x, e, context):
        for b in self.blocks:
            kw = dict(freqs=None, freqs_action=None, freqs_state=None, action_register_length=0, context=context)
            if self.checkpoint and torch.is_grad_enabled():
                x, _ = torch.utils.checkpoint.checkpoint(b, x, e, use_reentrant=False, **kw)
            else:
                x, _ = b(x, e, **kw)
        return self.action_decoder(x)


class FakeLoraLinear(nn.Module):
    """Stand-in for peft's LoRA Linear (peft is not on the Mac): base layer, lora_A / lora_B ModuleDicts keyed
    'default', B zero, scaling alpha / r."""

    def __init__(self, base, r, alpha):
        super().__init__()
        self.base_layer = base
        self.lora_A = nn.ModuleDict({"default": nn.Linear(base.in_features, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, base.out_features, bias=False)})
        nn.init.kaiming_uniform_(self.lora_A["default"].weight, a=5 ** 0.5)
        nn.init.zeros_(self.lora_B["default"].weight)
        self.scaling = alpha / r

    def forward(self, x):
        return self.base_layer(x) + self.lora_B["default"](self.lora_A["default"](x)) * self.scaling


class FakePeftModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.base_model = nn.Module()
        self.base_model.model = model

    def get_base_model(self):
        return self.base_model.model

    def forward(self, *a, **k):
        return self.base_model.model(*a, **k)


def fake_get_peft_model(model, targets, r, alpha):
    """peft's matching rule for a list: a module name equal to a target or ending in '.' + target."""
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear)
             and any(n == t or n.endswith("." + t) for t in targets)]
    for n in names:
        parent, leaf = model.get_submodule(n.rsplit(".", 1)[0]), n.rsplit(".", 1)[1]
        setattr(parent, leaf, FakeLoraLinear(getattr(parent, leaf), r, alpha))
    return FakePeftModel(model)


class Head(nn.Module):
    def __init__(self, checkpoint=False):
        super().__init__()
        self.model = Core(checkpoint)
        self.vggt_geometry_adapter = nn.Linear(DIM, DIM)
        self.config = types.SimpleNamespace(defer_lora_injection=False)

    def add_lora_to_model(self, model, lora_rank=4, lora_alpha=4, lora_target_modules="q,k,v,o,ffn.0,ffn.2",
                          init_lora_weights="kaiming"):
        # the release's add_lora_to_model with peft replaced by the stand-in above
        model = fake_get_peft_model(model, lora_target_modules.split(","), lora_rank, lora_alpha)
        for p in model.parameters():
            p.data = p.to(torch.float32)
        return model

    def forward(self, backbone_output, action_input):
        x = action_input["x"]
        e = action_input["e"]
        noise = torch.randn_like(x)                       # the release draws noise from the global generator
        pred = self.model(x + 0.1 * noise, e, action_input["context"])
        loss = F.mse_loss(pred, action_input["target"])
        return {"loss": loss, "action_loss": loss * 0.5, "dynamics_loss": loss * 0.5, "timing_total_forward_metric": 1.0}

    def lazy_joint_video_action(self, backbone_output, action_input):
        return {"action": self.model(action_input["x"], action_input["e"], action_input["context"])}


class Model(nn.Module):
    def __init__(self, checkpoint=False):
        super().__init__()
        self.action_head = Head(checkpoint)
        self.backbone = nn.Linear(2, 2)

    def forward(self, inputs):
        return self.action_head(None, dict(inputs))


def cfg_small(extras=False):
    return {"model": {"dim": DIM, "num_heads": HEADS, "num_layers": LAYERS},
            "lora": {"rank": 4, "alpha": 4, "init": "kaiming", "expected_n_modules": 8 * LAYERS,
                     "targets": ["self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
                                 "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o"]},
            "train_released_lora_extras": extras,
            "audio": {"feature_dim": 12, "n_tokens": 10, "projector": {"hidden": None},
                      "cross_attn": {"qk_norm": True, "zero_init_output": True}}}


def batch(B=2, L=7, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(B, L, DIM, generator=g), "e": torch.randn(B, L, 6, DIM, generator=g) * 0.1,
            "context": torch.randn(B, 5, DIM, generator=g), "target": torch.randn(B, L, 4, generator=g)}


def with_audio(b, present=None, seed=1):
    g = torch.Generator().manual_seed(seed)
    out = dict(b)
    B = b["x"].shape[0]
    out[C.KEY_TOKENS] = torch.randn(B, 10, 12, generator=g)
    out[C.KEY_PRESENT] = torch.ones(B) if present is None else torch.as_tensor(present, dtype=torch.float32)
    return out


def run(model, inputs, seed=7):
    torch.manual_seed(seed)
    return model(inputs)


# ============================================================================================ tests
class ZeroInit(unittest.TestCase):
    def test_zero_init_returns_base_output_exactly(self):
        torch.manual_seed(0)
        m = Model()
        b = batch()
        base = run(m, b)
        base_act = m.action_head.lazy_joint_video_action(None, b)["action"]
        P.install(m, cfg_small())
        new = run(m, with_audio(b))
        self.assertTrue(M.compare_outputs(base, new)["all_equal"])
        for k in ("loss", "action_loss", "dynamics_loss"):
            self.assertTrue(torch.equal(base[k], new[k]), k)
        act = m.action_head.lazy_joint_video_action(None, with_audio(b))["action"]
        self.assertTrue(torch.equal(base_act, act))
        # without audio keys the patched model is the released computation too
        self.assertTrue(torch.equal(base["loss"], run(m, b)["loss"]))

    def test_paths_are_live(self):
        torch.manual_seed(0)
        m = Model()
        b = with_audio(batch())
        P.install(m, cfg_small())
        base = run(m, b)["loss"]
        att = P.core_model(m.action_head).blocks[1].stopa_audio_attn
        with torch.no_grad():
            att.to_out.weight.normal_(0, 0.1)
        self.assertFalse(torch.equal(base, run(m, b)["loss"]))
        # audio off (present 0) is the base output again
        self.assertTrue(torch.equal(base, run(m, with_audio(batch(), present=[0.0, 0.0]))["loss"]))
        with torch.no_grad():
            att.to_out.weight.zero_()
        lora = [mod for n, mod in m.action_head.model.named_modules() if isinstance(mod, FakeLoraLinear)][0]
        with torch.no_grad():
            lora.lora_B["default"].weight.normal_(0, 0.1)
        self.assertFalse(torch.equal(base, run(m, b)["loss"]))

    def test_audio_in_listed_blocks_only(self):
        torch.manual_seed(0)
        cfg = cfg_small()
        cfg["audio"]["cross_attn"]["blocks"] = [0, 2]
        m = Model()
        b = with_audio(batch())
        base = run(m, b)["loss"]
        rep = P.install(m, cfg)
        core = P.core_model(m.action_head)
        self.assertEqual(rep["audio_blocks"], [0, 2])
        self.assertFalse(hasattr(core.blocks[1], "stopa_audio_attn"))
        self.assertNotIn("forward", vars(core.blocks[1]))          # the released (class) forward
        self.assertIn("forward", vars(core.blocks[2]))
        self.assertEqual(rep["trainable_total"], P.expected_trainable(cfg)["total"])
        full = cfg_small()
        self.assertEqual(P.expected_trainable(full)["audio_cross_attention"],
                         3 * P.expected_trainable(cfg)["audio_cross_attention"] // 2)
        self.assertTrue(torch.equal(base, run(m, b)["loss"]))        # zero-init still exact
        with torch.no_grad():
            core.blocks[2].stopa_audio_attn.to_out.weight.normal_(0, 0.1)
        self.assertFalse(torch.equal(base, run(m, b)["loss"]))
        for bad in ([2, 0], [0, 0], [3], []):
            c = cfg_small()
            c["audio"]["cross_attn"]["blocks"] = bad
            with self.assertRaises(ValueError):
                P.audio_blocks(c)

    def test_per_sample_present(self):
        torch.manual_seed(0)
        m = Model()
        P.install(m, cfg_small())
        with torch.no_grad():
            for blk in P.core_model(m.action_head).blocks:
                blk.stopa_audio_attn.to_out.weight.normal_(0, 0.1)
        b = batch()
        act_off = m.action_head.lazy_joint_video_action(None, with_audio(b, present=[0.0, 0.0]))["action"]
        act_mix = m.action_head.lazy_joint_video_action(None, with_audio(b, present=[1.0, 0.0]))["action"]
        self.assertTrue(torch.equal(act_off[1], act_mix[1]))
        self.assertFalse(torch.equal(act_off[0], act_mix[0]))

    def test_batch_multiple(self):
        att = P.AudioCrossAttention(DIM, HEADS, zero_init=False)
        ctx = P.AudioContext()
        att._ctx = ctx
        tok = torch.randn(2, 10, DIM)
        ctx.set(tok, torch.tensor([1.0, 0.0]))
        x = torch.randn(4, 3, DIM)
        y = att.add_to(x)
        self.assertTrue(torch.equal(y[1], x[1]) and torch.equal(y[3], x[3]))
        ctx.set(tok, None)
        with self.assertRaises(ValueError):
            att.add_to(torch.randn(3, 3, DIM))

    def test_require_audio(self):
        m = Model()
        P.install(m, cfg_small())
        P.require_audio(m.action_head, True)
        with self.assertRaises(RuntimeError):
            run(m, batch())
        run(m, with_audio(batch(), present=[1.0, 0.0]))
        self.assertEqual(m.action_head.stopa_audio.counts["samples_dropped"], 1)


class Trainable(unittest.TestCase):
    def test_only_lora_and_audio_train(self):
        m = Model()
        cfg = cfg_small()
        rep = P.install(m, cfg)
        names = [n for n, p in m.named_parameters() if p.requires_grad]
        self.assertTrue(names)
        for n in names:
            self.assertTrue(P.LORA_PARAM.search(n) or ".stopa_audio_attn." in n or n.startswith("action_head.stopa_audio."),
                            n)
        self.assertEqual(set(rep["trainable_by_group"]), {"lora", "audio_cross_attention", "audio_projector"})
        exp = P.expected_trainable(cfg)
        for g in ("lora", "audio_projector", "audio_cross_attention"):
            self.assertEqual(rep["trainable_by_group"][g], exp[g], g)
        self.assertEqual(rep["trainable_total"], exp["total"])
        # LoRA on q, k, v, o of both attentions in every block; never on k_img, v_img or the feed-forward
        wrapped = {P.strip_peft(n) for n, mod in m.action_head.model.named_modules() if isinstance(mod, FakeLoraLinear)}
        self.assertEqual(len(wrapped), 8 * LAYERS)
        self.assertFalse([w for w in wrapped if "img" in w or "ffn" in w])
        for n, p in m.named_parameters():
            if any(s in n for s in ("state_encoder", "action_encoder", "action_decoder", "vggt", "backbone",
                                    "modulation", "base_layer", "ffn", "k_img")):
                self.assertFalse(p.requires_grad, n)

    def test_released_extras_switch(self):
        m = Model()
        rep = P.install(m, cfg_small(extras=True))
        g = set(rep["trainable_by_group"])
        self.assertEqual(g, {"lora", "audio_cross_attention", "audio_projector", "state_encoder", "action_encoder",
                             "action_decoder", "vggt_geometry_adapter"})
        for n, p in m.named_parameters():
            if "base_layer" in n or "ffn" in n or "backbone" in n:
                self.assertFalse(p.requires_grad, n)
        with self.assertRaises(SystemExit):
            P.install(Model(), cfg_small(extras="pending"))

    def test_target_count_checked(self):
        cfg = cfg_small()
        cfg["lora"]["expected_n_modules"] = 7
        with self.assertRaises(RuntimeError):
            P.install(Model(), cfg)

    def test_gradients_through_checkpoint(self):
        torch.manual_seed(0)
        m = Model(checkpoint=True)
        P.install(m, cfg_small())
        out = run(m, with_audio(batch(), present=[1.0, 0.0]))
        out["loss"].backward()
        core = P.core_model(m.action_head)
        self.assertGreater(float(core.blocks[0].stopa_audio_attn.to_out.weight.grad.abs().sum()), 0.0)
        lb = [mod for mod in m.action_head.model.modules() if isinstance(mod, FakeLoraLinear)][0]
        self.assertGreater(float(lb.lora_B["default"].weight.grad.abs().sum()), 0.0)
        for n, p in m.named_parameters():
            if not p.requires_grad:
                self.assertIsNone(p.grad, n)

    def test_real_config_arithmetic(self):
        cfg = C.load_config(allow_pending=True)
        exp = P.expected_trainable(cfg)
        self.assertEqual(exp["lora"], 240 * 128 * (3072 + 3072))
        self.assertEqual(P.audio_blocks(cfg), [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 29])   # the owner's 2026-12-05 decision
        self.assertEqual(exp["audio_cross_attention"], 11 * 37_773_312)
        self.assertEqual(exp["total"], 616_083_456)
        self.assertIs(cfg["train_released_lora_extras"], False)
        self.assertEqual(cfg["lora"]["expected_n_modules"], 8 * cfg["model"]["num_layers"])
        self.assertEqual(cfg["audio"]["n_tokens"] * cfg["audio"]["frames_per_token"] + 2, cfg["audio"]["t1_frames"])


class Drop(unittest.TestCase):
    def test_rate_and_determinism(self):
        n = 20000
        d = [P.drop_audio(0, i, 20261205, 0.10) for i in range(n)]
        share = sum(d) / n
        self.assertLess(abs(share - 0.10), 4 * (0.1 * 0.9 / n) ** 0.5)
        self.assertEqual(d[:200], [P.drop_audio(0, i, 20261205, 0.10) for i in range(200)])
        self.assertNotEqual(d[:200], [P.drop_audio(1, i, 20261205, 0.10) for i in range(200)])
        self.assertFalse(any(P.drop_audio(0, i, 1, 0.0) for i in range(500)))


class DataHook(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "ds" / "meta").mkdir(parents=True)
        rows = [{"episode_index": 0, "scene": "0001_1", "trajectory": "5", "length": 4},
                {"episode_index": 1, "scene": "0001_1", "trajectory": "9", "length": 3}]
        (root / "ds" / "meta" / "episodes.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        (root / "audio").mkdir()
        for r in rows:
            n = r["length"]
            tok = np.stack([np.full((10, 768), 100 * r["episode_index"] + s, np.float32) for s in range(n)])
            np.savez(root / "audio" / f"{r['scene']}_{r['trajectory']}.npz", tokens=tok, tokens_swapped=-tok)
        self.root = root

        class DS:
            dataset_path = root / "ds"
            trajectory_ids = np.array([0, 1])

        class Mix:
            def __init__(self, training=True):
                self.training, self.epoch, self.datasets = training, 0, [DS()]
                self._trajectory_sampling_weights = [np.array([0.5, 0.5])]

            def sample_step(self, index):
                return DS(), index % 2, index % 3

            def __getitem__(self, index):
                return {"state": np.zeros(2, np.float32)}

        self.Mix = Mix

    def tearDown(self):
        self.tmp.cleanup()

    def test_keys_and_drop(self):
        P.install_data_hook(self.Mix, P.AudioStore(self.root / "audio"), 0.5, 3, with_swapped=True)
        mix = self.Mix()
        drops = 0
        for i in range(60):
            it = mix[i]
            traj, step = i % 2, i % 3
            self.assertEqual(float(it[C.KEY_TOKENS][0, 0]), 100 * traj + step)
            self.assertEqual(float(it[C.KEY_SWAPPED][0, 0]), -(100 * traj + step))
            self.assertEqual(it[C.KEY_PRESENT].shape, ())
            self.assertEqual(float(it[C.KEY_PRESENT]) == 0.0, P.drop_audio(0, i, 3, 0.5))
            drops += float(it[C.KEY_PRESENT]) == 0.0
        self.assertTrue(0 < drops < 60)
        mix.training = False
        self.assertTrue(all(float(mix[i][C.KEY_PRESENT]) == 1.0 for i in range(30)))
        with self.assertRaises(RuntimeError):
            P.install_data_hook(self.Mix, P.AudioStore(self.root / "audio"), 0.1, 0)

    def test_length_mismatch_refused(self):
        np.savez(self.root / "audio" / "0001_1_9.npz", tokens=np.zeros((5, 10, 768), np.float32),
                 tokens_swapped=np.zeros((5, 10, 768), np.float32))

        class Mix2(self.Mix):
            pass
        P.install_data_hook(Mix2, P.AudioStore(self.root / "audio"), 0.0, 0)
        with self.assertRaises(RuntimeError):
            Mix2()[1]

    def test_reweight(self):
        keys = ["a", "b", "c", "d"]
        w = np.array([1.0, 1.0, 1.0, 1.0])
        np.testing.assert_allclose(R.reweight(w, keys, "as_they_come"), w / 4)
        vis = {"a": True, "b": True, "c": True, "d": False}
        out = R.reweight(w, keys, "rebalance_visibility", vis)
        self.assertAlmostEqual(out[3], 0.5)
        self.assertAlmostEqual(out[:3].sum(), 0.5)
        only = R.reweight(w, keys, "as_they_come", None, {"b", "d"})
        np.testing.assert_allclose(only, [0, 0.5, 0, 0.5])
        with self.assertRaises(ValueError):
            R.reweight(w, keys, "rebalance_visibility", {"a": True})
        with self.assertRaises(ValueError):
            R.reweight(w, keys, "as_they_come", None, {"z"})


class Ears(unittest.TestCase):
    def test_swap_before_encoder(self):
        x = np.stack([np.arange(5.0), -np.arange(5.0)]).astype(np.float32)
        y = A.swap_ears(x)
        np.testing.assert_array_equal(y[0], x[1])
        np.testing.assert_array_equal(y[1], x[0])
        np.testing.assert_array_equal(A.swap_ears(y), x)
        with self.assertRaises(ValueError):
            A.swap_ears(x[:1])

    def test_matches_encoder_check_make_input(self):
        C.add_path(C.ENCODER_CHECK_SRC)
        try:
            import features as ECF
        except Exception as exc:  # noqa: BLE001
            self.fail(f"encoder check features.py not importable: {exc!r}")
        x = np.random.default_rng(0).standard_normal((2, 100)).astype(np.float32)
        np.testing.assert_array_equal(A.swap_ears(x), ECF.make_input(x, "swapped"))

    def test_conditions(self):
        item = {C.KEY_TOKENS: np.ones((10, 4)), C.KEY_SWAPPED: -np.ones((10, 4)), C.KEY_PRESENT: np.float32(0.0),
                "x": 1}
        s = M.condition_item(item, "swapped")
        self.assertEqual(float(s[C.KEY_TOKENS][0, 0]), -1.0)
        self.assertEqual(float(s[C.KEY_PRESENT]), 1.0)
        self.assertNotIn(C.KEY_SWAPPED, s)
        self.assertEqual(float(M.condition_item(item, "intact")[C.KEY_TOKENS][0, 0]), 1.0)
        self.assertEqual(float(M.condition_item(item, "off")[C.KEY_PRESENT]), 0.0)
        rel = M.condition_item(item, "released")
        self.assertEqual(set(rel), {"x"})


class Windows(unittest.TestCase):
    def test_window_math(self):
        self.assertEqual(A.preroll_steps(10.08, 10.0), 101)
        self.assertEqual(A.window_samples(10.08, 44100), 444528)
        self.assertEqual(A.kept_frames(10, 3), [0, 3, 6, 9])
        N, P_ = 4410, 101
        end0 = A.window_end_sample(0, P_, N, "frame_step_end")
        self.assertEqual(end0, 102 * N)
        self.assertGreaterEqual(end0 - 444528, 0)
        self.assertGreaterEqual(A.window_end_sample(0, P_, N, "frame_start") - 444528, 0)
        self.assertEqual(A.window_end_sample(3, P_, N, "frame_step_end") - A.window_end_sample(3, P_, N, "frame_start"), N)
        with self.assertRaises(ValueError):
            A.window_end_sample(0, P_, N, "other")

    def test_bins_newest_last(self):
        t1 = np.arange(252, dtype=np.float64)[:, None] * np.ones((1, 3))
        b = A.bin_frames(t1, 10, 25)
        self.assertEqual(b.shape, (10, 3))
        self.assertAlmostEqual(b[0, 0], np.mean(np.arange(2, 27)))
        self.assertAlmostEqual(b[-1, 0], np.mean(np.arange(227, 252)))
        with self.assertRaises(ValueError):
            A.bin_frames(t1[:200], 10, 25)

    def test_preroll_clip_matches_step2(self):
        C.add_path(C.STEP2_SRC)
        import step2lib as s2
        rng = np.random.default_rng(0)
        src = rng.standard_normal(1000)
        irs = [rng.standard_normal((2, 30)) * 0.1 for _ in range(6)]
        N, off, cf, Pn = 50, 17, 10, 4
        ref = s2.synthesize(src, irs, N, off, cf)
        ours = A.preroll_clip(src, irs, N, off, cf, Pn)
        self.assertEqual(ours.shape[1], (Pn + len(irs)) * N)
        np.testing.assert_allclose(ours[:, Pn * N:], ref, rtol=0, atol=1e-12)
        # the pre-roll is the start pose's response to the sound before step 0
        np.testing.assert_allclose(ours[:, :N], s2.step_block(src, irs[0], off - Pn * N, N), atol=1e-12)

    def test_fixed_gain(self):
        lv = list(np.linspace(-40, -20, 101)) + [float("-inf")]
        g = A.fixed_gain_db(lv, -20.0, 99.0)
        self.assertAlmostEqual(g["level_at_percentile_dbfs"], -20.2, places=6)
        self.assertAlmostEqual(g["gain_db"], 0.2, places=6)
        self.assertEqual(g["n_silent"], 1)
        x = np.ones((2, 10)) * 0.1
        self.assertAlmostEqual(A.rms_both_dbfs(x), -20.0, places=9)

    def test_order_file_matches_config(self):
        import hashlib
        cfg = C.load_config(allow_pending=True)
        txt = (C.EXP / cfg["audio"]["order_file"]).read_text(encoding="utf-8")
        self.assertEqual(hashlib.sha256(txt.encode()).hexdigest(), cfg["audio"]["order_sha256"])
        ids = txt.split()
        self.assertEqual(len(ids), 46)
        over = (C.EXP / cfg["overfit"]["episodes_file"]).read_text(encoding="utf-8").split()
        self.assertEqual(len(over), 8)
        self.assertTrue(set(over) <= set(ids))
        # as many scenes as the 46 allow: they all come from one scene, so the 8 do too
        scenes = {i.rsplit("_", 1)[0] for i in ids}
        self.assertEqual(len({i.rsplit("_", 1)[0] for i in over}), min(8, len(scenes)))


class Timing(unittest.TestCase):
    def _write_run(self, d: Path, name, times, warm):
        run = d / name
        run.mkdir()
        recs = [{"event": "train_begin", "global_step": 0, "time": 100.0, "memory_allocated": 1,
                 "max_memory_allocated": 5, "memory_reserved": 2, "max_memory_reserved": 6}]
        t = 100.0
        for k, dt in enumerate(times, 1):
            t += dt
            recs.append({"event": "step_end", "global_step": k, "time": t, "memory_allocated": 1,
                         "max_memory_allocated": 10 + k, "memory_reserved": 2, "max_memory_reserved": 20 + k})
        recs.append(dict(recs[-1], event="train_end"))
        (run / "check2_steps.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
        (d / f"{name}.log").write_text("training\n")
        import datetime
        lines = ["timestamp, utilization.gpu [%], memory.used [MiB]"]
        for s in range(0, int(t - 100) + 5):
            ts = datetime.datetime.fromtimestamp(100 + s, datetime.timezone.utc).strftime("%Y/%m/%d %H:%M:%S.000")
            lines.append(f"{ts}, {90 if s % 2 else 10} %, 1000 MiB")
        (d / f"{name}.nvidia-smi.csv").write_text("\n".join(lines) + "\n")
        return run

    def test_fit_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            run = self._write_run(d, "t1", [50.0] + [2.0] * 3 + [3.0, 3.0, 4.0], warm=4)
            (run / "stopa_trainable.json").write_text(json.dumps({"trainable_total": 7}))
            row = M.fit_row(d / "t1", 2, 4, expected_total=7)
            self.assertEqual(row["result"], "FITS")
            self.assertEqual(row["timed_steps"], 3)
            self.assertAlmostEqual(row["timed_median_s"], 3.0)
            self.assertAlmostEqual(row["samples_per_s_at_median"], 2 / 3.0)
            self.assertEqual(row["final_peak"]["max_memory_allocated"], 17)
            self.assertEqual(row["final_peak"]["max_memory_reserved"], 27)
            self.assertGreater(row["gpu_util_timed"]["n"], 5)
            self.assertAlmostEqual(row["gpu_util_timed"]["share_below_50"], 0.5, delta=0.2)
            (d / "oom").mkdir()
            (d / "oom.log").write_text("torch.OutOfMemoryError: CUDA out of memory\n")
            self.assertEqual(M.fit_row(d / "oom", 12, 0)["result"], "NOT_OURS")      # no stopa_trainable.json
            (d / "oom" / "stopa_trainable.json").write_text(json.dumps({"trainable_total": 7}))
            self.assertEqual(M.fit_row(d / "oom", 12, 0, expected_total=7)["result"], "OOM")
            self.assertEqual(M.fit_row(d / "oom", 12, 0, expected_total=8)["result"], "NOT_OURS")
            (d / "bad").mkdir()
            (d / "bad.log").write_text("Traceback\n")
            self.assertEqual(M.fit_row(d / "bad", 12, 0)["result"], "FAILED")

    def test_fit_row_not_ours_when_trained_without_hook(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self._write_run(d, "t2", [5.0, 2.0, 2.0], warm=1)
            row = M.fit_row(d / "t2", 1, 1, expected_total=7)
            self.assertEqual(row["result"], "NOT_OURS")
            self.assertIn("did not install", row["why"])

    def test_budget_guard(self):
        self.assertEqual(M.enough_time(0, 60 * 60, 20, 30), (True, 60.0))
        ok, left = M.enough_time(0, 49 * 60, 20, 30)
        self.assertFalse(ok)
        self.assertAlmostEqual(left, 49.0)
        cfg = C.load_config()
        for k in ("released_losses", "timed1", "extra_fit"):
            self.assertIn(k, cfg["schedule"]["budgets_min"])
        import time as _t
        self.assertEqual(M.main(["budget", "--step", "timed1", "--stop-at", str(_t.time() + 3 * 3600)]), 0)
        self.assertEqual(M.main(["budget", "--step", "timed1", "--stop-at", str(_t.time() + 10 * 60)]), 1)
        with self.assertRaises(SystemExit):
            M.main(["budget", "--step", "nonsense", "--stop-at", "0"])

    def test_zeroinit_noise_rule(self):
        a = {"loss": np.array(1.0), "action": np.array([1.0, 2.0])}
        same = {"loss": np.array(1.0), "action": np.array([1.0, 2.0])}
        noisy = {"loss": np.array(1.0 + 1e-3), "action": np.array([1.0, 2.0])}
        exact_noise = M.compare_outputs(a, same)
        self.assertTrue(M.within_noise(a, same, exact_noise, 2.0)["pass"])
        self.assertEqual(M.within_noise(a, same, exact_noise, 2.0)["mode"], "exact")
        self.assertFalse(M.within_noise(a, noisy, exact_noise, 2.0)["pass"])     # exact mode: any difference fails
        self.assertTrue(M.exceeds_noise(a, noisy, exact_noise, 2.0))
        rel_noise = M.compare_outputs(a, noisy)                                   # the release itself moved by 1e-3
        self.assertTrue(M.within_noise(a, {"loss": np.array(1.0 + 1.5e-3), "action": a["action"]}, rel_noise, 2.0)["pass"])
        self.assertFalse(M.within_noise(a, {"loss": np.array(1.0 + 3e-3), "action": a["action"]}, rel_noise, 2.0)["pass"])
        self.assertFalse(M.within_noise(a, {"loss": a["loss"], "action": np.array([1.0, 2.0 + 1e-9])}, rel_noise, 2.0)["pass"])
        self.assertFalse(M.within_noise(a, {"loss": a["loss"]}, rel_noise, 2.0)["pass"])   # a key missing
        self.assertFalse(M.exceeds_noise(a, {"loss": np.array(1.0 + 1.5e-3), "action": a["action"]}, rel_noise, 2.0))
        self.assertTrue(M.exceeds_noise(a, {"loss": np.array(1.0 + 3e-3), "action": a["action"]}, rel_noise, 2.0))

    def test_smi_time_and_window(self):
        t = M.parse_smi_time("2026/12/05 10:00:01.500")
        self.assertAlmostEqual(t - M.parse_smi_time("2026/12/05 10:00:00.500"), 1.0)
        rows = [(float(i), float(u)) for i, u in enumerate([0, 100, 100, 0, 100])]
        w = M.gpu_util_window(rows, 1, 3)
        self.assertEqual(w["n"], 3)
        self.assertAlmostEqual(w["mean"], 200 / 3)
        self.assertEqual(M.gpu_util_window(rows, 10, 11), {"n": 0})

    def test_time_cap_callback(self):
        clock = [0.0]
        cb = R.make_time_cap_callback(60.0, clock=lambda: clock[0])
        with tempfile.TemporaryDirectory() as tmp:
            args = types.SimpleNamespace(output_dir=tmp)
            ctl = types.SimpleNamespace(should_training_stop=False)
            for step, t in enumerate([100.0, 130.0, 159.0], 1):
                clock[0] = t
                cb.on_step_end(args, types.SimpleNamespace(global_step=step), ctl)
            self.assertFalse(ctl.should_training_stop)
            clock[0] = 160.0
            cb.on_step_end(args, types.SimpleNamespace(global_step=4), ctl)
            self.assertTrue(ctl.should_training_stop)
            self.assertEqual(json.loads((Path(tmp) / "stopa_time_cap.json").read_text())["stopped_at_step"], 4)


class Helpers(unittest.TestCase):
    def test_compare_outputs(self):
        a = {"loss": torch.tensor(1.0), "timing_x": 1.0}
        self.assertTrue(M.compare_outputs(a, {"loss": torch.tensor(1.0), "timing_x": 2.0})["all_equal"])
        self.assertFalse(M.compare_outputs(a, {"loss": torch.tensor(1.0 + 1e-7)})["all_equal"])
        self.assertFalse(M.compare_outputs(a, {})["all_equal"])

    def test_pick_indices(self):
        got = M.pick_indices(lambda i: ("ab"[i % 2], 0), {"a", "b"}, 3, 100)
        self.assertEqual(got, {"a": [0, 2, 4], "b": [1, 3, 5]})
        with self.assertRaises(RuntimeError):
            M.pick_indices(lambda i: ("a", 0), {"a", "b"}, 1, 50)

    def test_summarize_losses(self):
        rows = [{"episode": "e1", "condition": "intact", "action_loss": 1.0},
                {"episode": "e1", "condition": "swapped", "action_loss": 2.0},
                {"episode": "e2", "condition": "intact", "action_loss": 3.0},
                {"episode": "e2", "condition": "swapped", "action_loss": 2.0}]
        s = M.summarize_losses(rows)
        self.assertEqual(s["contrast"]["n_a_lower"], 1)
        self.assertAlmostEqual(s["contrast"]["mean_diff"], 0.0)
        o = M.overfit_outcome(s)
        self.assertFalse(o["intact_below_exchanged"])          # zero contrast is not "below"
        self.assertIn("not asked for", o["outcome"])
        rows[2]["action_loss"] = 1.0
        o = M.overfit_outcome(M.summarize_losses(rows))
        self.assertTrue(o["intact_below_exchanged"])
        self.assertEqual(o["sign"], "negative")
        self.assertEqual(o["episodes_intact_lower"], 2)
        with self.assertRaises(ValueError):
            M.overfit_outcome({"key": "loss", "contrast": {"a": "intact", "b": "swapped", "mean_diff": -1.0}})

    def test_replace_overrides(self):
        o = ["a=1", "save_lora_only=false", "+training_args.x=2"]
        self.assertEqual(M.replace_overrides(o, ["save_lora_only=true", "training_args.x=3"]),
                         ["a=1", "save_lora_only=true", "training_args.x=3"])

    def test_config_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "c.yaml"
            p.write_text("plan_confirmed: 2026-12-05\nx: pending\n")
            with self.assertRaises(SystemExit):
                C.load_config(p)
            self.assertEqual(C.load_config(p, allow_pending=True)["x"], "pending")
            p.write_text("plan_confirmed: soon\n")
            with self.assertRaises(SystemExit):
                C.load_config(p, allow_pending=True)
        C.load_config()          # the committed config has nothing pending

    def test_hook_inert_without_local_rank(self):
        env = {k: v for k, v in os.environ.items() if k not in ("LOCAL_RANK", "STOPA_CONFIG")}
        env["PYTHONPATH"] = str(HERE / "stopa_hook")
        out = subprocess.run([sys.executable, "-c", "import sitecustomize, sys; print(sitecustomize._STOPA_FINDER, "
                              "any(type(f).__name__ == '_Finder' for f in sys.meta_path))"],
                             env=env, capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.split(), ["None", "False"])
        env.update(LOCAL_RANK="0", STOPA_CONFIG=str(C.DEFAULT_CONFIG))
        out = subprocess.run([sys.executable, "-c", "import sitecustomize; print(sitecustomize._STOPA_FINDER is not None)"],
                             env=env, capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.strip(), "True")
        self.assertIn("[stopa] hook armed", out.stderr)

    def test_hook_fatal_without_config_in_training_process(self):
        env = {k: v for k, v in os.environ.items() if k not in ("LOCAL_RANK", "STOPA_CONFIG")}
        env.update(PYTHONPATH=str(HERE / "stopa_hook"), LOCAL_RANK="0", STOPA_CONFIG="")
        out = subprocess.run([sys.executable, "-c", "print('should not run')"], env=env, capture_output=True, text=True)
        self.assertEqual(out.returncode, 3)
        self.assertNotIn("should not run", out.stdout)
        self.assertIn("[stopa] FATAL", out.stderr)

    def test_hook_calls_runtime_on_import(self):
        """A made-up 'gammanav.vln.experiment.base' module imported under the armed hook reaches on_base."""
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "gammanav" / "vln" / "experiment"
            pkg.mkdir(parents=True)
            for d in (Path(tmp) / "gammanav", Path(tmp) / "gammanav" / "vln", pkg):
                (d / "__init__.py").write_text("")
            (pkg / "base.py").write_text("class BaseExperiment:\n    def create_model(self, c, t):\n        return 1\n"
                                         "    def create_trainer(self, *a, **k):\n        return 2\n")
            env = dict(os.environ, LOCAL_RANK="0", STOPA_CONFIG=str(C.DEFAULT_CONFIG),
                       PYTHONPATH=os.pathsep.join([str(HERE / "stopa_hook"), tmp]))
            code = ("import gammanav.vln.experiment.base as b; "
                    "print(b.BaseExperiment.create_model.__qualname__)")
            out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("on_base.<locals>.create_model", out.stdout)
            self.assertIn("[stopa] BaseExperiment wrapped", out.stderr)


if __name__ == "__main__":
    unittest.main()
