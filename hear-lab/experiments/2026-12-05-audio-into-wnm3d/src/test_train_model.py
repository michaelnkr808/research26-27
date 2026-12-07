"""Tests of the training build's second audio stream (PLAN amendment 2026-12-07, Part A: F2 with S2) on the Mac's
made-up model (test_stopa.py's Model, no WNM-3D, no peft, no GPU): zero-initialisation with the 20 tokens, the live
feature path, S2's arithmetic and guard, A5's two report-only conditions, the counts, store format 2 and the preflight,
the strict save -> load round trip, the episode restriction, config-train.yaml, and that a config without
audio.features is stop A's. Run from src/: /opt/homebrew/bin/python3.11 -m unittest -v test_train_model
"""
from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import stopa_common as C
import stopa_measure as M
import stopa_patch as P
import stopa_runtime as R
import test_stopa as T

FD, NT = 192, 10
TRAIN_CONFIG = C.EXP / "config-train.yaml"


def write_stats(d: Path, mean=None, std=None, name="stats.json") -> tuple:
    rng = np.random.default_rng(3)
    mean = rng.normal(0, 3, FD) if mean is None else np.asarray(mean, dtype=np.float64)
    std = rng.uniform(0.5, 8.0, FD) if std is None else np.asarray(std, dtype=np.float64)
    p = d / name
    p.write_text(json.dumps({"mean": mean.tolist(), "std": std.tolist()}), encoding="utf-8")
    return p, hashlib.sha256(p.read_bytes()).hexdigest(), mean, std


def cfg_feat(stats_path: Path, sha: str, extras=False) -> dict:
    cfg = T.cfg_small(extras)
    cfg["audio"]["features"] = {"dim": FD, "n_tokens": NT, "projector": {"hidden": None},
                                "standardize": {"stats_file": str(stats_path), "stats_sha256": sha, "min_std": 1.0e-8}}
    cfg["audio"]["store"] = {"dir": None, "format": 2}
    return cfg


def feats(B=2, seed=11, value=None):
    if value is not None:
        return torch.full((B, NT, FD), float(value))
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, NT, FD, generator=g) * 20.0


def with_feats(b, f, present=None, seed=1):
    out = T.with_audio(b, present, seed)
    out[C.KEY_FEATS] = f
    return out


def nonzero_out(m):
    with torch.no_grad():
        for blk in P.core_model(m.action_head).blocks:
            blk.stopa_audio_attn.to_out.weight.normal_(0, 0.1)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.stats, self.sha, self.mean, self.std = write_stats(self.d)
        self.cfg = cfg_feat(self.stats, self.sha)

    def tearDown(self):
        self.tmp.cleanup()

    def model(self, cfg=None, seed=0, checkpoint=False):
        torch.manual_seed(seed)
        m = T.Model(checkpoint)
        return m


class ZeroInitTwenty(Base):
    def test_step0_bit_identical_for_any_finite_feats(self):
        m = self.model()
        b = T.batch()
        base = T.run(m, b)
        base_act = m.action_head.lazy_joint_video_action(None, b)["action"]
        P.install(m, self.cfg)
        for f in (feats(), feats(value=60.0), feats(value=-60.0), feats(value=0.0), feats(seed=5) * 1e3):
            new = T.run(m, with_feats(b, f))
            self.assertTrue(M.compare_outputs(base, new)["all_equal"])
            self.assertEqual(tuple(m.action_head.stopa_audio.ctx.tokens.shape), (2, 2 * NT, T.DIM))   # 20 tokens
            act = m.action_head.lazy_joint_video_action(None, with_feats(b, f))["action"]
            self.assertTrue(torch.equal(base_act, act))
        sw = M.condition_item({C.KEY_TOKENS: torch.zeros(NT, 12), C.KEY_SWAPPED: torch.ones(NT, 12),
                               C.KEY_FEATS: torch.zeros(NT, FD), C.KEY_FEATS_SWAPPED: torch.ones(NT, FD)}, "swapped")
        self.assertTrue(torch.equal(sw[C.KEY_FEATS], torch.ones(NT, FD)))

    def test_paths_live_after_nonzero_output(self):
        m = self.model()
        b = T.batch()
        base = T.run(m, b)["loss"]
        P.install(m, self.cfg)
        nonzero_out(m)
        f = feats()
        ref = T.run(m, with_feats(b, f))["loss"]
        self.assertFalse(torch.equal(base, ref))
        self.assertFalse(torch.equal(ref, T.run(m, with_feats(b, f + 1.0))["loss"]))          # feats change
        self.assertFalse(torch.equal(ref, T.run(m, with_feats(b, f.flip(1)))["loss"]))        # feats order
        # ears exchanged on the features alone (ILD and sin negated, cos kept), T1 as is
        sw = f.clone()
        sw[..., :64] *= -1
        sw[..., 128:] *= -1
        self.assertFalse(torch.equal(ref, T.run(m, with_feats(b, sw))["loss"]))
        # present 0 still removes the whole branch, both streams
        self.assertTrue(torch.equal(base, T.run(m, with_feats(b, f, present=[0.0, 0.0]))["loss"]))

    def test_feats_required_when_configured(self):
        m = self.model()
        P.install(m, self.cfg)
        with self.assertRaises(RuntimeError):
            T.run(m, T.with_audio(T.batch()))                 # tokens without feats, require off
        b = T.batch()
        b[C.KEY_FEATS] = feats()
        with self.assertRaises(RuntimeError):
            T.run(m, b)                                       # feats without tokens
        with self.assertRaises(ValueError):
            T.run(m, with_feats(T.batch(), feats()[:, :, :100]))   # wrong feature width
        T.run(m, T.batch())                                   # neither, require off: the released computation

    def test_gradients_reach_feature_projector(self):
        m = self.model(checkpoint=True)
        P.install(m, self.cfg)
        nonzero_out(m)
        T.run(m, with_feats(T.batch(), feats()))["loss"].backward()
        fp = m.action_head.stopa_audio.feat_projector
        self.assertGreater(float(fp.mlp[0].weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(fp.pos.grad.abs().sum()), 0.0)
        self.assertFalse(fp.mean.requires_grad or fp.std.requires_grad)


class Standardisation(Base):
    def test_arithmetic(self):
        m = self.model()
        P.install(m, self.cfg)
        fp = m.action_head.stopa_audio.feat_projector
        x = feats()
        want = ((x.double() - torch.as_tensor(self.mean)) / torch.as_tensor(self.std)).float()
        torch.testing.assert_close(fp.standardize(x), want, rtol=1e-5, atol=1e-5)
        # the buffers are float32 copies of the file's values, not saved, and survive a cast to bfloat16 unchanged
        self.assertTrue(torch.equal(fp.mean, torch.as_tensor(self.mean, dtype=torch.float32)))
        m.to(dtype=torch.bfloat16)
        self.assertEqual(fp.mean.dtype, torch.float32)
        self.assertEqual(fp.mlp[0].weight.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(fp.std, torch.as_tensor(self.std, dtype=torch.float32)))
        self.assertFalse([k for k in m.state_dict() if k.endswith("feat_projector.mean") or k.endswith("feat_projector.std")])
        self.assertEqual(fp(x).dtype, torch.bfloat16)

    def test_min_std_guard_and_refusals(self):
        std = np.full(FD, 2.0)
        std[[0, 5]] = [0.0, 1e-9]
        std[7] = 1e-8                    # not below the guard: kept
        p, sha, mean, _ = write_stats(self.d, std=std, name="g.json")
        st = P.feature_stats(cfg_feat(p, sha))
        self.assertEqual(st["n_guarded"], 2)
        self.assertEqual(float(st["std"][0]), 1.0)
        self.assertEqual(float(st["std"][5]), 1.0)
        self.assertEqual(float(st["std"][7]), 1e-8)
        self.assertEqual(float(st["std"][1]), 2.0)
        m = self.model()
        P.install(m, cfg_feat(p, sha))
        fp = m.action_head.stopa_audio.feat_projector
        x = torch.full((1, NT, FD), 3.0)
        y = fp.standardize(x)
        self.assertTrue(torch.isfinite(y).all())
        self.assertAlmostEqual(float(y[0, 0, 0]), 3.0 - float(np.float32(mean[0])), places=5)
        # a wrong hash, a pending hash, the wrong length: refused
        with self.assertRaises(RuntimeError):
            P.feature_stats(cfg_feat(p, "0" * 64))
        with self.assertRaises(RuntimeError):
            P.feature_stats(cfg_feat(p, "pending"))
        p2, sha2, _, _ = write_stats(self.d, mean=np.zeros(FD - 1), std=np.ones(FD - 1), name="short.json")
        with self.assertRaises(RuntimeError):
            P.feature_stats(cfg_feat(p2, sha2))


class A5Conditions(Base):
    def test_feats_zeroed_and_t1_zeroed(self):
        m = self.model()
        P.install(m, self.cfg)
        nonzero_out(m)
        b, f = T.batch(), feats()
        intact = T.run(m, with_feats(b, f))["loss"]
        branch = m.action_head.stopa_audio
        # (i) features zeroed AFTER the standardisation = raw features at the training mean; T1 intact
        branch.zero_feats = True
        try:
            fz = T.run(m, with_feats(b, f))["loss"]
        finally:
            branch.zero_feats = False
        at_mean = torch.as_tensor(self.mean, dtype=torch.float32).expand(2, NT, FD).clone()
        self.assertTrue(torch.equal(fz, T.run(m, with_feats(b, at_mean))["loss"]))
        self.assertFalse(torch.equal(fz, intact))
        self.assertFalse(torch.equal(fz, T.run(m, with_feats(b, torch.zeros_like(f)))["loss"]))   # not raw zeros
        # (ii) T1 zeroed: the T1 tokens zero, the features intact
        item = {C.KEY_TOKENS: np.ones((NT, 12), np.float32), C.KEY_SWAPPED: -np.ones((NT, 12), np.float32),
                C.KEY_FEATS: np.full((NT, FD), 2.0, np.float32), C.KEY_FEATS_SWAPPED: np.zeros((NT, FD), np.float32),
                C.KEY_PRESENT: np.float32(1.0)}
        t0 = M.condition_item(item, "t1_zeroed")
        self.assertEqual(float(np.abs(t0[C.KEY_TOKENS]).sum()), 0.0)
        self.assertTrue(np.array_equal(t0[C.KEY_FEATS], item[C.KEY_FEATS]))
        self.assertNotIn(C.KEY_FEATS_SWAPPED, t0)
        fzi = M.condition_item(item, "feats_zeroed")
        self.assertTrue(np.array_equal(fzi[C.KEY_FEATS], item[C.KEY_FEATS]) and M.zero_feats_for("feats_zeroed"))
        self.assertFalse(M.zero_feats_for("intact") or M.zero_feats_for("t1_zeroed"))
        bt = with_feats(b, f)
        bt[C.KEY_TOKENS] = torch.zeros_like(bt[C.KEY_TOKENS])
        self.assertFalse(torch.equal(T.run(m, bt)["loss"], intact))
        # swapped exchanges both streams; released drops every audio key; A5 needs the features
        sw = M.condition_item(item, "swapped")
        self.assertEqual(float(sw[C.KEY_TOKENS][0, 0]), -1.0)
        self.assertEqual(float(np.abs(sw[C.KEY_FEATS]).sum()), 0.0)
        self.assertEqual(set(M.condition_item(item, "released")), set())
        bare = {C.KEY_TOKENS: item[C.KEY_TOKENS], C.KEY_SWAPPED: item[C.KEY_SWAPPED]}
        for c in M.REPORT_ONLY_CONDITIONS:
            with self.assertRaises(ValueError):
                M.condition_item(bare, c)
        self.assertEqual(M.default_conditions(self.cfg), ["intact", "swapped", "off", "feats_zeroed", "t1_zeroed"])
        self.assertEqual(M.default_conditions(T.cfg_small()), ["intact", "swapped", "off"])


class Counts(Base):
    def test_small_model_counts_and_group(self):
        m = self.model()
        rep = P.install(m, self.cfg)
        exp = P.expected_trainable(self.cfg)
        self.assertEqual(set(rep["trainable_by_group"]),
                         {"lora", "audio_cross_attention", "audio_projector", "audio_feature_projector"})
        for g, v in rep["trainable_by_group"].items():
            self.assertEqual(v, exp[g], g)
        self.assertEqual(rep["trainable_total"], exp["total"])
        self.assertEqual(exp["audio_feature_projector"], (FD * T.DIM + T.DIM) + (T.DIM * T.DIM + T.DIM) + NT * T.DIM)
        self.assertEqual(P.group_of("action_head.stopa_audio.feat_projector.mlp.0.weight"), "audio_feature_projector")
        self.assertEqual(P.group_of("action_head.stopa_audio.projector.mlp.0.weight"), "audio_projector")
        self.assertEqual(rep["feature_stats"]["sha256"], self.sha)

    def test_amendment_arithmetic_on_config_train(self):
        cfg = C.load_config(TRAIN_CONFIG, allow_pending=True)
        exp = P.expected_trainable(cfg)
        self.assertEqual(exp["audio_feature_projector"], 10_063_872)        # A2, F2
        self.assertEqual(exp["total"], 626_147_328)
        self.assertEqual(exp["total"] - exp["audio_feature_projector"], 616_083_456)   # stop A's count
        self.assertEqual(P.expected_trainable(C.load_config(allow_pending=True))["total"], 616_083_456)


class StoreFormat2(Base):
    def setUp(self):
        super().setUp()
        root = self.d
        (root / "ds" / "meta").mkdir(parents=True)
        self.rows = [{"episode_index": 0, "scene": "0001_1", "trajectory": "5", "length": 4},
                     {"episode_index": 1, "scene": "0001_1", "trajectory": "9", "length": 3}]
        (root / "ds" / "meta" / "episodes.jsonl").write_text("\n".join(json.dumps(r) for r in self.rows) + "\n")
        self.audio = root / "audio"
        self.audio.mkdir()
        for r in self.rows:
            self.write_ep(r)

        class DS:
            dataset_path = root / "ds"
            trajectory_ids = np.array([0, 1])

        class Mix:
            def __init__(self, training=False):
                self.training, self.epoch = training, 0

            def sample_step(self, index):
                return DS(), index % 2, index % 3

            def __getitem__(self, index):
                return {"state": np.zeros(2, np.float32)}

        self.Mix = Mix

    def write_ep(self, r, n=None, **over):
        n = r["length"] if n is None else n
        e = 100 * r["episode_index"]
        tok = np.stack([np.full((NT, 768), e + s, np.float32) for s in range(n)])
        ft = np.stack([np.full((NT, FD), -(e + s), np.float32) for s in range(n)])
        arrs = {"tokens": tok, "tokens_swapped": -tok, "feats": ft, "feats_swapped": ft + 0.5}
        arrs.update(over)
        arrs = {k: v for k, v in arrs.items() if v is not None}
        np.savez(self.audio / f"{r['scene']}_{r['trajectory']}.npz", **arrs)

    def lengths(self):
        return {f"{r['scene']}_{r['trajectory']}": r["length"] for r in self.rows}

    def test_hook_adds_feats(self):
        P.install_data_hook(self.Mix, P.AudioStore(self.audio, 2), 0.0, 0, with_swapped=True)
        mix = self.Mix()
        for i in range(12):
            it = mix[i]
            traj, step = i % 2, i % 3
            self.assertEqual(it[C.KEY_FEATS].shape, (NT, FD))
            self.assertEqual(float(it[C.KEY_FEATS][0, 0]), -(100 * traj + step))
            self.assertEqual(float(it[C.KEY_FEATS_SWAPPED][0, 0]), -(100 * traj + step) + 0.5)
            self.assertEqual(float(it[C.KEY_TOKENS][0, 0]), 100 * traj + step)

        Mix1 = type("Mix1", (), {k: v for k, v in vars(self.Mix).items()
                                 if k not in ("__getitem__", "_stopa_hooked", "_stopa_orig_getitem", "__dict__",
                                              "__weakref__")})
        Mix1.__getitem__ = self.Mix._stopa_orig_getitem
        P.install_data_hook(Mix1, P.AudioStore(self.audio, 1), 0.0, 0, with_swapped=True)
        self.assertNotIn(C.KEY_FEATS, Mix1()[0])                       # format 1: stop A's keys only

    def test_preflight_good_and_bad_joins(self):
        store = P.AudioStore(self.audio, 2)
        shapes = P.store_shapes(self.cfg)
        self.assertEqual(shapes, {"token_shape": (NT, 12), "feat_shape": (NT, FD)})
        good = P.preflight_store(store, self.lengths(), token_shape=(NT, 768), feat_shape=(NT, FD))
        self.assertTrue(good["ok"], good)
        self.assertEqual(good["n_rows"], 7)
        r0, r1 = self.rows
        cases = [
            (lambda: self.write_ep(r1, n=4), "rows"),                                          # one row too many
            (lambda: self.write_ep(r1, feats=np.full((3, NT, FD), np.nan, np.float32)), "non-finite"),
            (lambda: self.write_ep(r1, feats_swapped=None), "missing"),
            (lambda: self.write_ep(r1, feats=np.zeros((3, NT, 64), np.float32)), "shape"),
            (lambda: self.write_ep(r1, tokens=np.zeros((3, NT, 768), np.float64)), "dtype"),
            (lambda: (self.audio / "0001_1_9.npz").unlink(), "no file"),
        ]
        for make_bad, why in cases:
            self.write_ep(r1)
            make_bad()
            rep = P.preflight_store(P.AudioStore(self.audio, 2), self.lengths(), (NT, 768), (NT, FD))
            self.assertFalse(rep["ok"], why)
            self.assertEqual([f["episode"] for f in rep["failures"]], ["0001_1_9"], why)
            self.assertIn(why, rep["failures"][0]["why"], why)
        self.write_ep(r1)
        self.assertFalse(P.preflight_store(store, {}, (NT, 768), (NT, FD))["ok"])            # nothing to check
        # format 1 does not ask for the features
        self.write_ep(r1, feats=None, feats_swapped=None)
        self.assertTrue(P.preflight_store(P.AudioStore(self.audio, 1), self.lengths(), (NT, 768))["ok"])
        # the store refuses mismatched row counts at read time too
        self.write_ep(r1, feats=np.zeros((2, NT, FD), np.float32))
        with self.assertRaises(RuntimeError):
            P.AudioStore(self.audio, 2).episode("0001_1_9")

    def test_store_format_consistency(self):
        self.assertEqual(P.store_format(self.cfg), 2)
        self.assertEqual(P.store_format(T.cfg_small()), 1)
        c = copy.deepcopy(self.cfg)
        c["audio"]["store"]["format"] = 1
        with self.assertRaises(ValueError):
            P.store_format(c)
        c = T.cfg_small()
        c["audio"]["store"] = {"format": 2}
        with self.assertRaises(ValueError):
            P.store_format(c)

    def test_preflight_command(self):
        """stopa_measure.py preflight on a config with every value set: the train ids restrict what is checked."""
        cfg = C.load_config(TRAIN_CONFIG, allow_pending=True)
        cfg.pop("_path")
        tr, ho = self.d / "train.txt", self.d / "held.txt"
        tr.write_text("0001_1_5\n0001_1_9\n")
        ho.write_text("0002_1_1\n")
        cfg["train"].update(train_ids_file=str(tr), train_ids_sha256=C.sha256_file(tr), heldout_ids_file=str(ho),
                            heldout_ids_sha256=C.sha256_file(ho), max_steps=10, heldout_share=0.10)
        cfg["sampling"]["mode"] = "as_they_come"
        cfg["overfit"]["episodes_file"] = str(tr)
        cfg["audio"]["features"]["standardize"].update(stats_file=str(self.stats), stats_sha256=self.sha)
        import yaml
        cp = self.d / "c.yaml"
        cp.write_text(yaml.safe_dump(cfg))
        args = ["preflight", "--config", str(cp), "--audio-dir", str(self.audio), "--data-root", str(self.d / "ds")]
        self.assertEqual(M.main(args + ["--out", str(self.d / "pf.json")]), 0)
        self.assertEqual(json.loads((self.d / "pf.json").read_text())["n_episodes"], 2)
        self.write_ep(self.rows[1], n=2)
        self.assertEqual(M.main(args), 2)
        # an episode outside the train ids is not checked (not sampled)
        tr.write_text("0001_1_5\n")
        cfg["train"]["train_ids_sha256"] = C.sha256_file(tr)
        cp.write_text(yaml.safe_dump(cfg))
        self.assertEqual(M.main(args), 0)
        # a held-out id in the train file is refused
        ho.write_text("0001_1_5\n")
        cfg["train"]["heldout_ids_sha256"] = C.sha256_file(ho)
        cp.write_text(yaml.safe_dump(cfg))
        with self.assertRaises(SystemExit):
            M.main(args)


class RoundTrip(Base):
    def test_save_then_strict_load(self):
        m = self.model(seed=0)
        P.install(m, self.cfg)
        with torch.no_grad():
            for n, p in m.named_parameters():
                if p.requires_grad:
                    p.add_(torch.randn_like(p) * 0.05)
        f = self.d / "trainable.safetensors"
        saved = P.save_trainable(m, f)
        b = with_feats(T.batch(), feats())
        out_a = T.run(m, b)["loss"]
        m2 = self.model(seed=0)
        P.install(m2, self.cfg)
        self.assertFalse(torch.equal(out_a, T.run(m2, b)["loss"]))
        rep = P.load_trainable_strict(m2, f)
        self.assertEqual(rep["sha256"], C.sha256_file(f))
        self.assertEqual(rep["n_tensors"], saved["n_tensors"])
        self.assertEqual(rep["n_parameters"], P.expected_trainable(self.cfg)["total"])
        self.assertIn("audio_feature_projector", rep["by_group"])
        self.assertTrue(torch.equal(out_a, T.run(m2, b)["loss"]))
        # strictness: a missing key and an unexpected key are each refused
        from safetensors.torch import load_file, save_file
        sd = load_file(str(f))
        k0 = next(k for k in sd if "feat_projector" in k)
        less = {k: v for k, v in sd.items() if k != k0}
        save_file(less, str(self.d / "less.safetensors"))
        with self.assertRaises(RuntimeError):
            P.load_trainable_strict(m2, self.d / "less.safetensors")
        more = dict(sd)
        more["action_head.stopa_audio.feat_projector.mean"] = torch.zeros(FD)
        save_file(more, str(self.d / "more.safetensors"))
        with self.assertRaises(RuntimeError):
            P.load_trainable_strict(m2, self.d / "more.safetensors")
        # a stop A model (no features) does not take a training-build file
        m3 = self.model(seed=0)
        P.install(m3, T.cfg_small())
        with self.assertRaises(RuntimeError):
            P.load_trainable_strict(m3, f)


class WithoutFeatures(Base):
    def test_config_without_features_is_stop_a(self):
        ma, mb = self.model(seed=4), self.model(seed=4)
        torch.manual_seed(9)
        rep_a = P.install(ma, T.cfg_small())
        torch.manual_seed(9)
        P.install(mb, self.cfg)
        self.assertIsNone(getattr(ma.action_head.stopa_audio, "feat_projector", None))
        self.assertEqual(set(rep_a["trainable_by_group"]), {"lora", "audio_cross_attention", "audio_projector"})
        self.assertNotIn("audio_feature_projector", P.expected_trainable(T.cfg_small()))
        self.assertNotIn("feature_stats", rep_a)
        # every module stop A has draws the same initial values with the feature projector added (it is made last)
        pb = dict(mb.named_parameters())
        for n, p in ma.named_parameters():
            self.assertTrue(torch.equal(p, pb[n]), n)
        # a batch carrying features into a model without the projector is refused, not ignored
        with self.assertRaises(RuntimeError):
            T.run(ma, with_feats(T.batch(), feats()))
        # stop A's batch keys alone give stop A's computation, with T1's 10 tokens
        b = T.with_audio(T.batch())
        T.run(ma, b)
        self.assertEqual(ma.action_head.stopa_audio.ctx.tokens.shape[1], NT)
        self.assertEqual(R.restriction(T.cfg_small(), None), (None, None))
        self.assertEqual(R.restriction(T.cfg_small(), {"a"}), ({"a"}, None))


class Restriction(Base):
    def files(self, train, held):
        tr, ho = self.d / "tr.txt", self.d / "ho.txt"
        tr.write_text("\n".join(train) + "\n")
        ho.write_text("\n".join(held) + "\n")
        cfg = copy.deepcopy(self.cfg)
        cfg["train"] = {"train_ids_file": str(tr), "train_ids_sha256": C.sha256_file(tr),
                        "heldout_ids_file": str(ho), "heldout_ids_sha256": C.sha256_file(ho)}
        return cfg

    def test_train_ids_only_never_heldout(self):
        cfg = self.files(["a", "b", "c"], ["h1", "h2"])
        only, held = R.restriction(cfg, None)
        self.assertEqual((only, held), ({"a", "b", "c"}, {"h1", "h2"}))
        keys = ["a", "h1", "b", "z", "c", "h2"]
        w = R.reweight(np.ones(6), keys, "as_they_come", None, only)
        self.assertEqual(R.sampled_keys(keys, w), ["a", "b", "c"])
        self.assertEqual(R.restriction(cfg, {"a", "b"}), ({"a", "b"}, {"h1", "h2"}))   # overfit list inside
        with self.assertRaises(ValueError):
            R.restriction(cfg, {"a", "h1"})                                             # outside the train ids
        with self.assertRaises(SystemExit):
            R.restriction(self.files(["a", "h1"], ["h1"]), None)                       # an id in both
        bad = copy.deepcopy(cfg)
        bad["train"]["train_ids_sha256"] = "0" * 64
        with self.assertRaises(SystemExit):
            R.restriction(bad, None)
        bad["train"]["train_ids_sha256"] = "pending"
        with self.assertRaises(SystemExit):
            R.restriction(bad, None)


class ConfigTrain(unittest.TestCase):
    def test_pending_values_and_schema(self):
        cfg = C.load_config(TRAIN_CONFIG, allow_pending=True)
        self.assertEqual(sorted(C.pending_values(cfg)),
                         sorted(["sampling.mode", "train.max_steps", "train.heldout_share", "overfit.episodes_file"]))
        # the committed S2 numbers are the file the config's hash names (the 10 % split's)
        st = cfg["audio"]["features"]["standardize"]
        self.assertEqual(C.sha256_file(C.EXP / st["stats_file"]), st["stats_sha256"])
        with self.assertRaises(SystemExit):
            C.load_config(TRAIN_CONFIG)                     # refused on the machine until the lead fills them
        a = cfg["audio"]
        self.assertEqual(a["features"]["dim"], 192)
        self.assertEqual(a["features"]["n_tokens"], 10)
        self.assertIsNone(a["features"]["projector"]["hidden"])
        self.assertEqual(a["features"]["standardize"]["stats_file"], "src/train_feature_stats.json")
        self.assertEqual(a["features"]["standardize"]["min_std"], 1.0e-8)
        self.assertEqual(a["store"], {"dir": None, "format": 2})
        self.assertEqual(cfg["train"]["batch"], 12)
        self.assertEqual(P.store_format(cfg), 2)
        # stop D's frozen gain, the same value and file hash as config-stope.yaml records
        import yaml
        e = yaml.safe_load((C.EXP / "config-stope.yaml").read_text(encoding="utf-8"))["audio"]
        self.assertEqual(a["gain"]["gain_db"], e["gain_db"])
        self.assertEqual(a["gain"]["gain_file_sha256"], e["gain_file_sha256"])
        # config-stopa.yaml's schema: every key path of it is in config-train.yaml (the provisional gain replaced)
        stopa = C.load_config(allow_pending=True)

        def paths(d, pre=""):
            out = set()
            for k, v in d.items():
                if isinstance(v, dict):
                    out |= paths(v, f"{pre}{k}.")
                else:
                    out.add(pre + k)
            return out
        missing = paths(stopa) - paths(cfg) - {"_path", "audio.gain.target_dbfs", "audio.gain.percentile"}
        self.assertEqual(missing, set())
        # stop E still pins config-stopa.yaml, unchanged
        self.assertEqual(C.sha256_file(C.DEFAULT_CONFIG),
                         yaml.safe_load((C.EXP / "config-stope.yaml").read_text())["server"]["stopa_config_sha256"])


if __name__ == "__main__":
    unittest.main()
