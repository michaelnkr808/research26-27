"""Mac tests for the training build's closed loop with the second audio stream (config-eval.yaml; CODE.md "Training
build: closed loop with the second stream"; PLAN amendment 2026-12-07, A1, A3 and A4). Run from src/:
    /opt/homebrew/bin/python3.11 -m unittest test_train_closedloop
Made-up inputs only (a made-up clip, test_stopa.py's made-up model, test_stope.py's test doubles FakeRunner, FakeBackend
and FakeService); the real functions everywhere else: stop D's ref_episode route, the encoder check's make_input,
ref_resample_16k and ref_frames, stop A's branch. The check on REAL kept data is not a unit test:
stope_audio_service.py check-feats.
"""
from __future__ import annotations

import copy
import re
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

import test_stope as TS          # its path set-up (Step 2's and the encoder check's src) and its test doubles
import stope_analyze as AN
import stope_audio_service as AS
import stope_client as SCL
import stope_lib as L
import stope_server as SV
import stopa_audio as A
import stopa_common as C
import stopa_patch as P
import stopd_audio as SD
import test_stopa as T
import test_train_model as TM

EXP = TS.EXP
EVAL_PATH = EXP / "config-eval.yaml"
EVAL = yaml.safe_load(EVAL_PATH.read_text(encoding="utf-8"))
DCFG = yaml.safe_load((EXP / "config-stopd.yaml").read_text(encoding="utf-8"))
TRAIN = yaml.safe_load((EXP / "config-train.yaml").read_text(encoding="utf-8"))
XCFG = yaml.safe_load((TS.EXPERIMENTS / "2026-12-03-encoder-check" / "config.yaml").read_text(encoding="utf-8"))
FS = AS.feature_settings(EVAL, XCFG)
GAIN = float(EVAL["audio"]["gain_db"])
ACFG = {"n_tokens": 10, "frames_per_token": 25, "t1_frames": 252}
SR, N, NWIN = TS.SR, TS.N, TS.NWIN
SWAP_TOL = 1e-5      # ours: |ILD(swapped) + ILD|, |cos(swapped) - cos|, |sin(swapped) + sin| (float rounding; dB for ILD)


def made_up_clip(n_windows=3, seed=2):
    """A made-up two-ear clip with a level and a time difference between the ears (so ILD and IPD are not zero), long
    enough for n_windows windows 0.3 s apart, and stop D's windows.jsonl rows for it."""
    g = np.random.default_rng(seed)
    n = NWIN + (n_windows - 1) * 3 * N + 1000
    s = g.standard_normal(n + 20) * 0.05
    clip = np.stack([s[20:], 0.5 * s[13:-7]])
    rows = [{"episode_id": "0000_000000_0", "window_end_sample": NWIN + 500 + k * 3 * N} for k in range(n_windows)]
    return clip, rows


def feat_cfg(tmp: Path) -> dict:
    """test_train_model's made-up config with features (its stats file), T1 at 768 as the FakeRunner gives."""
    stats, sha, _, _ = TM.write_stats(tmp)
    cfg = TM.cfg_feat(stats, sha)
    cfg["audio"]["feature_dim"] = 768
    return cfg


def request(tok_seed=0, feat_seed=1, feats=True, scale=1.0):
    g = np.random.default_rng(tok_seed)
    tok = g.standard_normal((10, 768)).astype(np.float32)
    f = (np.random.default_rng(feat_seed).standard_normal((10, 192)) * scale).astype(np.float32) if feats else None
    return {"endpoint": "infer", "session_id": "0098_839977_50", **L.wire_payload(tok, 1.0, 0, 0, feats=f)}


# ============================================================================================ the encoder service
class FeaturesAsStopD(unittest.TestCase):
    def test_service_equals_stop_d_route_bit_for_bit(self):
        """EncoderService's features of a window = stop D's ref_episode (the function stop D ran) on the same window, for
        each input, bit for bit (same process, same functions)."""
        tmp = Path(tempfile.mkdtemp())
        clip, rows = made_up_clip()
        np.save(tmp / "clip.npy", clip)
        inputs = list(DCFG["features"]["inputs"])
        job = {"episode_id": rows[0]["episode_id"], "clip": str(tmp / "clip.npy"), "rows": rows, "audio": DCFG["audio"],
               "sr": SR, "gain_db": GAIN, "ref": XCFG["encoders"]["ref"], "inputs": inputs,
               "ref_rate_hz": float(DCFG["features"]["ref_rate_hz"]), "out": str(tmp / "ref.npz")}
        SD.ref_episode(job)
        kept = np.load(tmp / "ref.npz")
        wins = SD.episode_windows(np.load(tmp / "clip.npy"), rows, DCFG["audio"], SR)
        svc = AS.EncoderService(TS.FakeRunner(), GAIN, ACFG, SR, feats=FS)
        cond = {"two_ear": "intact", "swapped": "swapped", "one_channel": "one_channel"}
        for inp in inputs:
            for i, w in enumerate(wins):
                r = svc.tokens(w, cond[inp])
                self.assertEqual((r["feats"].dtype, r["feats"].shape), (np.float32, (10, 192)))
                np.testing.assert_array_equal(r["feats"], kept[f"ild_ipd__{inp}"][i])
                np.testing.assert_array_equal(svc.feats_only(w, cond[inp])["feats"], r["feats"])
                self.assertEqual(r["feats_sha256"], L.array_sha256(r["feats"]))
                self.assertIn("t_ref_s", r)
                self.assertIn("t_encode_s", r)
        self.assertGreater(float(np.abs(kept["ild_ipd__two_ear"][:, :, :64]).max()), 1.0)   # the clip has an ILD

    def test_ears_exchanged_swaps_both_streams(self):
        clip, rows = made_up_clip(n_windows=1)
        w = SD.episode_windows(clip, rows, DCFG["audio"], SR)[0]
        svc = AS.EncoderService(TS.FakeRunner(), GAIN, ACFG, SR, feats=FS)
        a, b = svc.tokens(w, "intact"), svc.tokens(w, "swapped")
        fa, fb = a["feats"].astype(np.float64), b["feats"].astype(np.float64)
        self.assertLessEqual(float(np.abs(fb[:, :64] + fa[:, :64]).max()), SWAP_TOL)        # ILD negated
        self.assertLessEqual(float(np.abs(fb[:, 64:128] - fa[:, 64:128]).max()), SWAP_TOL)  # cos kept
        self.assertLessEqual(float(np.abs(fb[:, 128:] + fa[:, 128:]).max()), SWAP_TOL)      # sin negated
        self.assertGreater(float(np.abs(fa[:, 128:]).max()), 0.01)                          # not trivially zero
        # T1 of the same exchanged input (the same x feeds both streams, A3)
        import features as F
        g = 10.0 ** (GAIN / 20.0)
        t1 = TS.FakeRunner().run([F.make_input(np.asarray(w, np.float32) * g, "swapped")], SR)[0]["t1"]
        np.testing.assert_array_equal(b["tokens"], A.bin_frames(t1, 10, 25).astype(np.float32))
        self.assertFalse(np.array_equal(a["tokens"], b["tokens"]))
        # one_channel: ILD 0, cos 1, sin 0 (the two ears equal)
        oc = svc.tokens(w, "one_channel")["feats"].astype(np.float64)
        self.assertLessEqual(float(np.abs(oc[:, :64]).max()), SWAP_TOL)
        self.assertLessEqual(float(np.abs(oc[:, 64:128] - 1.0).max()), SWAP_TOL)
        self.assertLessEqual(float(np.abs(oc[:, 128:]).max()), SWAP_TOL)
        # off: both streams sent, present 0
        off = svc.tokens(w, "off")
        self.assertEqual(off["present"], 0.0)
        np.testing.assert_array_equal(off["feats"], a["feats"])

    def test_settings_and_refusals(self):
        ref = XCFG["encoders"]["ref"]
        self.assertEqual(FS["ref"], {k: int(ref[k]) for k in ("sample_rate_hz", "n_fft", "hop", "n_mels")})
        self.assertEqual((FS["ref_rate_hz"], FS["n_bins"], FS["dim"]), (100.0, 10, 192))
        self.assertEqual(FS["ref_rate_hz"], float(DCFG["features"]["ref_rate_hz"]))
        self.assertEqual(FS["bin_s"], float(DCFG["audio"]["bin_s"]))
        self.assertEqual(FS["n_bins"], int(DCFG["audio"]["n_bins"]))
        self.assertIsNotNone(AS.feature_settings(EVAL, XCFG, TRAIN["audio"]))
        self.assertIsNone(AS.feature_settings(TS.CFG, XCFG, yaml.safe_load((EXP / "config-stopa.yaml").read_text())["audio"]))
        bad = copy.deepcopy(EVAL)
        bad["features"]["ref_rate_hz"] = 50.0
        with self.assertRaises(SystemExit):
            AS.feature_settings(bad, XCFG)
        bad = copy.deepcopy(EVAL)
        bad["features"]["dim"] = 128
        with self.assertRaises(SystemExit):
            AS.feature_settings(bad, XCFG)
        with self.assertRaises(SystemExit):                              # features here, none in the stop A config
            AS.feature_settings(EVAL, XCFG, {"n_tokens": 10})
        with self.assertRaises(SystemExit):                              # none here, features in the stop A config
            AS.feature_settings(TS.CFG, XCFG, TRAIN["audio"])
        noisy = copy.deepcopy(EVAL)
        noisy["audio"]["ear_noise_dbfs"] = -44.0
        with self.assertRaises(SystemExit):                              # a hiss here, none in the training
            AS.feature_settings(noisy, XCFG, TRAIN["audio"])
        self.assertIsNotNone(AS.feature_settings(noisy, XCFG, {**TRAIN["audio"], "ear_noise_dbfs": -44.0}))
        a2 = copy.deepcopy(TRAIN["audio"])
        a2["features"]["n_tokens"] = 5
        with self.assertRaises(SystemExit):
            AS.feature_settings(EVAL, XCFG, a2)
        with self.assertRaises(RuntimeError):
            AS.EncoderService(None, GAIN, ACFG, SR).feats_only(np.zeros((2, NWIN), np.float32), "intact")


# ============================================================================================ the wire
class WireFeats(unittest.TestCase):
    def test_roundtrip_and_hashes(self):
        payload = request()
        obs = TS.roundtrip(payload)
        item = L.pop_wire(obs)
        np.testing.assert_array_equal(item["feats"], payload[L.WIRE_FEATS])
        self.assertEqual(item["feats_sha_sent"], item["feats_sha_received"])
        self.assertEqual(item["feats_sha_sent"], L.array_sha256(payload[L.WIRE_FEATS]))
        self.assertEqual(item["sha_sent"], item["sha_received"])
        self.assertEqual(sorted(obs), ["endpoint", "session_id"])

    def test_corrupted_feats_refused(self):
        payload = request()
        payload[L.WIRE_FEATS] = payload[L.WIRE_FEATS] + np.float32(1e-3)     # changed after hashing
        item = L.pop_wire(TS.roundtrip(dict(payload)))
        self.assertNotEqual(item["feats_sha_sent"], item["feats_sha_received"])
        rt = SV.Runtime(feat_cfg(Path(tempfile.mkdtemp())), "Z0", tempfile.mkdtemp())
        with self.assertRaises(RuntimeError):
            rt.on_request(TS.roundtrip(dict(payload)))
        rt.close()
        c = [{"episode_id": "a", "query_index": 0, "frame_index": 0, "tokens_sha256": item["sha_sent"],
              "feats_sha256": item["feats_sha_sent"], "frame_is_step": True, "frames_match": True}]
        s = [{"session_id": "a", "query_index": 0, "frame_index": 0, "sha_sent": item["sha_sent"],
              "sha_received": item["sha_received"], "feats_sha_sent": item["feats_sha_sent"],
              "feats_sha_received": item["feats_sha_received"], "consumed": True}]
        j = L.join_queries(c, s, features=True)
        self.assertFalse(j["pass"])
        self.assertEqual([p["why"] for p in j["problems"]], ["features changed on the wire"])

    def test_partial_keys(self):
        w = request()
        w.pop(L.WIRE_FEATS_SHA)
        with self.assertRaises(ValueError):
            L.pop_wire(w)
        with self.assertRaises(ValueError):
            L.pop_wire({L.WIRE_FEATS: np.zeros((10, 192), np.float32), L.WIRE_FEATS_SHA: "x"})
        with self.assertRaises(ValueError):
            L.wire_payload(np.zeros((10, 4), np.float32), 1.0, 0, 0, feats=np.zeros(192, np.float32))
        # without features the payload is stop E's, key for key
        self.assertEqual(set(L.wire_payload(np.zeros((10, 4), np.float32), 1.0, 0, 0)), set(L.WIRE_KEYS))
        self.assertNotIn("feats", L.pop_wire(TS.roundtrip(request(feats=False))))

    def test_join_with_features(self):
        def rows():
            c = [{"episode_id": "a", "query_index": i, "frame_index": 8 * i, "tokens_sha256": f"h{i}",
                  "feats_sha256": f"f{i}", "frame_is_step": True, "frames_match": True} for i in range(3)]
            s = [{"session_id": "a", "query_index": i, "frame_index": 8 * i, "sha_sent": f"h{i}", "sha_received": f"h{i}",
                  "feats_sha_sent": f"f{i}", "feats_sha_received": f"f{i}", "consumed": True} for i in range(3)]
            return c, s
        c, s = rows()
        self.assertTrue(L.join_queries(c, s, features=True)["pass"])
        self.assertFalse(L.join_queries(c, s)["pass"])                  # features nobody configured
        c, s = rows()
        s[1]["feats_sha_sent"] = s[1]["feats_sha_received"] = "zz"
        self.assertEqual(L.join_queries(c, s, features=True)["n_problems"], 1)
        c, s = rows()
        del c[2]["feats_sha256"]
        self.assertFalse(L.join_queries(c, s, features=True)["pass"])
        c, s = rows()
        for x in s:
            del x["feats_sha_sent"], x["feats_sha_received"]
        self.assertFalse(L.join_queries(c, s, features=True)["pass"])


# ============================================================================================ the server
class ServerFeats(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.cfg = feat_cfg(self.tmp)

    def test_inject_shapes_and_refusals(self):
        item = L.pop_wire(TS.roundtrip(request()))
        ai = {}
        SV.inject(ai, item, features=True)
        self.assertEqual(tuple(ai[C.KEY_TOKENS].shape), (1, 10, 768))
        self.assertEqual(tuple(ai[C.KEY_PRESENT].shape), (1,))
        self.assertEqual(tuple(ai[C.KEY_FEATS].shape), (1, 10, 192))
        self.assertEqual(ai[C.KEY_FEATS].dtype, torch.float32)
        torch.testing.assert_close(ai[C.KEY_FEATS][0], torch.as_tensor(item["feats"]), rtol=0, atol=0)
        with self.assertRaises(RuntimeError):
            SV.inject(ai, item, features=True)                          # keys already there
        with self.assertRaises(RuntimeError):
            SV.inject({}, L.pop_wire(TS.roundtrip(request(feats=False))), features=True)
        with self.assertRaises(RuntimeError):
            SV.inject({}, item, features=False)
        ai = {}
        SV.inject(ai, L.pop_wire(TS.roundtrip(request(feats=False))))  # stop E: no features key
        self.assertNotIn(C.KEY_FEATS, ai)

    def server(self, variant="Z0", weights=None, seed=0):
        torch.manual_seed(seed)
        model = T.Model()
        rt = SV.Runtime(self.cfg, variant, self.tmp / f"server-{variant}-{seed}", weights=weights)
        rt.report["install"] = SV.install_variant(model, self.cfg, variant, weights=weights)
        rt.report["after"] = SV.after_post_initialize(model)
        head = model.action_head
        return model, rt, head, head.lazy_joint_video_action

    def test_forward_without_feats_refused(self):
        model, rt, head, inner = self.server()
        x = T.batch(B=1)
        with self.assertRaises(RuntimeError):
            rt.on_request(TS.roundtrip(request(feats=False)))             # the request without features
        rt.box.put(L.pop_wire(TS.roundtrip(request(feats=False))), "s")    # and a forward without them
        with self.assertRaises(RuntimeError):
            rt.forward(head, inner, None, dict(x))
        b = dict(x)                                                          # stop A's branch itself refuses too
        b[C.KEY_TOKENS] = torch.zeros(1, 10, 768)
        with self.assertRaises(RuntimeError):
            inner(None, b)
        # a server without features refuses a request with them
        rt0 = SV.Runtime(T.cfg_small(), "Z0", self.tmp / "nofeat")
        with self.assertRaises(RuntimeError):
            rt0.on_request(TS.roundtrip(request()))
        rt.close()
        rt0.close()

    def test_z0_with_feats_equals_no_audio(self):
        torch.manual_seed(0)
        ref_model = T.Model()
        x = T.batch(B=1)
        torch.manual_seed(5)
        released = ref_model.action_head.lazy_joint_video_action(None, dict(x))["action"]
        model, rt, head, inner = self.server("Z0", seed=0)
        self.assertTrue(hasattr(head.stopa_audio, "feat_projector"))
        for k, scale in enumerate((1.0, 60.0, 0.0, 1e3)):
            rt.on_request(TS.roundtrip(request(tok_seed=k, feat_seed=10 + k, scale=scale)))
            torch.manual_seed(5)
            out = rt.forward(head, inner, None, dict(x))["action"]
            self.assertTrue(torch.equal(out, released))
        self.assertEqual(tuple(head.stopa_audio.ctx.tokens.shape)[1], 20)    # T1's 10 tokens, then the features' 10
        rt.close()
        rows = AN.read_jsonl(rt.out / "stope_server_queries.jsonl")
        self.assertTrue(all(r["consumed"] and r["feats_sha_sent"] == r["feats_sha_received"] for r in rows))

    def test_trained_weights_round_trip_and_refusals(self):
        torch.manual_seed(0)
        m1 = T.Model()
        P.install(m1, self.cfg)
        with torch.no_grad():
            for n, p in m1.named_parameters():
                if p.requires_grad:
                    p.add_(torch.randn_like(p) * 0.05)
            for blk in P.core_model(m1.action_head).blocks:
                if hasattr(blk, "stopa_audio_attn"):
                    blk.stopa_audio_attn.to_out.weight.normal_(0, 0.1)
        f = self.tmp / "trained.safetensors"
        import stopa_runtime as R
        R.save_trainable(m1, f)                     # the training run's periodic saver (writes the S2 stats sha256)
        sha = C.sha256_file(f)
        item = L.pop_wire(TS.roundtrip(request(scale=20.0)))
        x = T.batch(B=1)

        def act(head, fwd):
            b = dict(x)
            SV.inject(b, item, features=True)
            torch.manual_seed(5)
            return fwd(None, b)["action"]

        want = act(m1.action_head, m1.action_head.lazy_joint_video_action)
        model, rt, head, inner = self.server("T", weights={"file": str(f), "sha256": sha}, seed=0)
        self.assertEqual(rt.report["install"]["trained_weights"]["sha256"], sha)
        self.assertEqual(rt.report["install"]["trained_weights"]["metadata_check"], "stats sha256 equal")
        self.assertTrue(torch.equal(act(head, inner), want))
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        # the released computation differs once trained (so the equality above is not trivial)
        torch.manual_seed(0)
        m0 = T.Model()
        torch.manual_seed(5)
        self.assertFalse(torch.equal(m0.action_head.lazy_joint_video_action(None, dict(x))["action"], want))
        rt.close()
        for weights in ({"file": str(f), "sha256": "0" * 64}, {"file": "pending", "sha256": "pending"}, None):
            torch.manual_seed(0)
            with self.assertRaises(RuntimeError):
                SV.install_variant(T.Model(), self.cfg, "T", weights=weights)
        with self.assertRaises(ValueError):
            SV.install_variant(T.Model(), self.cfg, "Z0", weights={"file": str(f), "sha256": sha})

    def test_eval_weights(self):
        cfg = copy.deepcopy(EVAL)
        self.assertIsNone(SV.eval_weights(cfg, {"audio": {"features": {"dim": 192}}}, "Z0", EXP))
        with self.assertRaises(RuntimeError):                                # pending file
            SV.eval_weights(cfg, {"audio": {"features": {"dim": 192}}}, "T", EXP)
        cfg["server"]["trained_weights"] = {"file": "runs/x.safetensors", "sha256": "a" * 64}
        self.assertEqual(SV.eval_weights(cfg, {"audio": {"features": {"dim": 192}}}, "T", EXP),
                         {"file": str(EXP / "runs/x.safetensors"), "sha256": "a" * 64})
        with self.assertRaises(RuntimeError):                                # features here, none in the stop A config
            SV.eval_weights(cfg, {"audio": {}}, "Z0", EXP)
        with self.assertRaises(RuntimeError):                                # none here, features there
            SV.eval_weights(TS.CFG, {"audio": {"features": {"dim": 192}}}, "Z0", EXP)
        self.assertIsNone(SV.eval_weights(TS.CFG, {"audio": {}}, "Z", EXP))


# ============================================================================================ client to server
class ClientServerFeats(unittest.TestCase):
    def test_end_to_end_with_features(self):
        tmp = Path(tempfile.mkdtemp())
        ep_audio = AS.EpisodeAudio(TS.FakeBackend(), TS.S2CFG, EVAL, TS.test_source(), log=None)
        enc = AS.EncoderService(TS.FakeRunner(), GAIN, ACFG, SR, feats=FS)

        def render_h(op, a):
            return {"start": ep_audio.start, "frame": ep_audio.add_frame, "window": ep_audio.window, "end": ep_audio.end}[op](**a)

        windows = []

        def enc_h(op, a):
            windows.append(np.asarray(a["window"]).copy())
            return enc.tokens(**a)

        sess = SCL.Session(TS.FakeService(render_h), TS.FakeService(enc_h), ["0098_839977_50"], "intact",
                           tmp / "client", 1e-3, features=True)
        sess.on_env_reset(types.SimpleNamespace(current_episode=types.SimpleNamespace(
            ref_json="/d/0098_839977/50.json", label_info={"ins_id": 7})))
        agent = types.SimpleNamespace(episode_id="0098_839977_50", step_idx=0, frames_since_query=[])
        cfg = feat_cfg(tmp)
        torch.manual_seed(0)
        model = T.Model()
        x = T.batch(B=1)
        torch.manual_seed(5)
        released = model.action_head.lazy_joint_video_action(None, dict(x))["action"]
        rt = SV.Runtime(cfg, "Z0", tmp / "server")
        rt.report["install"] = SV.install_variant(model, cfg, "Z0")
        SV.after_post_initialize(model)
        head, inner, outs = model.action_head, model.action_head.lazy_joint_video_action, []
        sess.record_call([0.0, 0.0, 1.3], [1.0, 0.0, 1.3])
        calls = list(sess.calls)
        sess.start_episode(agent)
        sess.calls = calls
        for step in range(17):
            agent.step_idx = step
            sess.add_frame(agent, None)
            agent.frames_since_query.append(step)
            if step % 8 == 0:
                wire, row = sess.audio_for_query()
                rt.on_request(TS.roundtrip({"endpoint": "infer", "session_id": agent.episode_id, **wire}))
                torch.manual_seed(5)
                outs.append(rt.forward(head, inner, None, dict(x))["action"])
                sess.after_reply(row, 0.0)
                agent.frames_since_query = []
            sess.record_call([0.1 * (step + 1), 0.0, 1.3], [0.1 * (step + 1) + 1.0, 0.0, 1.3])
        sess.end_episode("test")
        sess.close()
        rt.close()
        cq = AN.read_jsonl(tmp / "client" / "stope_client_queries.jsonl")
        sq = AN.read_jsonl(tmp / "server" / "stope_server_queries.jsonl")
        j = L.join_queries(cq, sq, features=True)
        self.assertTrue(j["pass"], j)
        self.assertFalse(L.join_queries(cq, sq)["pass"])
        self.assertTrue(all("t_ref_s" in r and r["feats_sha256"] for r in cq))
        # A4: the client's per-query features equal ref_frames (stop D's route) on the same window
        for r, w in zip(cq, windows):
            import features as F
            x16 = F.make_input(w.astype(np.float32) * 10.0 ** (GAIN / 20.0), "two_ear")
            want = AS.ref_feats(x16, SR, FS)
            self.assertEqual(r["feats_sha256"], L.array_sha256(want))
        for o in outs:
            self.assertTrue(torch.equal(o, released))

    def test_session_refuses_a_stream_mismatch(self):
        tmp = Path(tempfile.mkdtemp())
        w = np.zeros((2, NWIN), np.float32)
        render = TS.FakeService(lambda op, a: {"window": w, "sha256": L.array_sha256(w), "substep": 0})
        for features, fs in ((True, None), (False, FS)):
            enc = AS.EncoderService(TS.FakeRunner(), GAIN, ACFG, SR, feats=fs)
            sess = SCL.Session(render, TS.FakeService(lambda op, a: enc.tokens(**a)), ["x_1"], "intact", tmp / str(features),
                               1e-3, features=features)
            sess.agent = types.SimpleNamespace(step_idx=0, frames_since_query=[])
            sess.eid, sess.frame, sess.since, sess.query = "x_1", 0, 1, 0
            with self.assertRaises(RuntimeError):
                sess.audio_for_query()
            sess.close()


# ============================================================================================ config and stop E's path
class ConfigEval(unittest.TestCase):
    def test_schema_and_values(self):
        cfg_e = TS.CFG
        self.assertEqual(set(EVAL) - set(cfg_e), {"features"})
        self.assertEqual(set(cfg_e) - set(EVAL), set())
        self.assertEqual(EVAL["server"]["stopa_config"], "config-train.yaml")
        self.assertEqual(EVAL["server"]["trained_weights"], {"file": "pending", "sha256": "pending"})
        self.assertEqual(EVAL["audio"], cfg_e["audio"])                        # stop D's gain as config-stope.yaml has it
        self.assertEqual(EVAL["clock"], cfg_e["clock"])
        self.assertEqual(EVAL["host_check"], cfg_e["host_check"])
        self.assertEqual(EVAL["variants"]["order"], ["R", "Z0", "T"])
        L.condition_input(EVAL["variants"]["condition"])
        self.assertTrue(TRAIN["audio"]["features"])
        self.assertEqual((EVAL["features"]["dim"], EVAL["features"]["n_bins"]),
                         (TRAIN["audio"]["features"]["dim"], TRAIN["audio"]["features"]["n_tokens"]))
        for rel, want in [(EVAL["step1"]["config"], EVAL["step1"]["config_sha256"]),
                          (EVAL["audio"]["step2_config"], EVAL["audio"]["step2_config_sha256"]),
                          (EVAL["audio"]["encoder_check_config"], EVAL["audio"]["encoder_check_config_sha256"])]:
            self.assertEqual(AN.sha256_file((EXP / rel).resolve()), want, rel)
        with self.assertRaises(SystemExit):                                     # pending: machine commands refuse
            AN.load_config(EVAL_PATH)
        with self.assertRaises(SystemExit):
            AS.load_config(EVAL_PATH)
        self.assertIn("features", AN.load_config(EVAL_PATH, allow_pending=True))

    def test_report_with_eval_config(self):
        run = Path(tempfile.mkdtemp())
        (run / "ids.txt").write_text("id0\nid1\n", encoding="utf-8")
        (run / "runs" / "T").mkdir(parents=True)
        out = run / "s.json"
        self.assertEqual(AN.main(["--config", str(EVAL_PATH), "report", "--run", str(run), "--summary-out", str(out)]), 0)
        import json
        s = json.loads(out.read_text())
        self.assertIn("audio", s["variants"]["T"])
        self.assertFalse(s["plumbing_pass"])

    def test_run_sh(self):
        src = (TS.HERE / "stope_run.sh").read_text(encoding="utf-8")
        self.assertIn('case "$VARIANT" in R|R2) AUDIO=0 ;; Z0|Z|T) AUDIO=1 ;;', src)
        self.assertIn("--config) CONFIG=", src)
        self.assertEqual(len(re.findall(r'stope_audio_service\.py --config "\$CONFIG" serve', src)), 2)
        import subprocess
        self.assertEqual(subprocess.run(["bash", "-n", str(TS.HERE / "stope_run.sh")]).returncode, 0)


class StopEPathUnchanged(unittest.TestCase):
    def test_encoder_without_features_is_stop_e(self):
        svc = AS.EncoderService(TS.FakeRunner(), -13.0, ACFG, SR)
        r = svc.tokens(np.zeros((2, NWIN), np.float32), "intact")
        self.assertEqual(set(r), {"tokens", "present", "sha256", "input", "window_sha256", "t_encode_s"})

    def test_server_without_features_is_stop_e(self):
        rt = SV.Runtime(T.cfg_small(), "Z", tempfile.mkdtemp())
        self.assertFalse(rt.features)
        self.assertIsNone(rt.weights)
        rt.on_request(TS.roundtrip(request(feats=False)))
        self.assertNotIn("feats", rt.box.item)
        rt.close()


if __name__ == "__main__":
    unittest.main()
