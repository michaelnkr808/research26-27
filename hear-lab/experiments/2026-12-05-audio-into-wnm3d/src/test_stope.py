"""Mac tests for stop E (config-stope.yaml, src/stope_*.py). Run from this folder:
    /opt/homebrew/bin/python3.11 -m unittest test_stope
Everything that decides a number or a hash is checked here with the real code it depends on (Step 2's step2lib,
stop A's stopa_audio and stopa_patch, the encoder check's make_input); what needs RLR, E1, GN0 or WNM-3D is replaced by
small test doubles that are named as such (FakeBackend, FakeRunner, the made-up model of test_stopa.py).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
EXPERIMENTS = EXP.parent
S2_SRC = EXPERIMENTS / "2026-11-26-step2-audio-check" / "src"
X_SRC = EXPERIMENTS / "2026-12-03-encoder-check" / "src"
for p in (str(HERE), str(S2_SRC), str(X_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

import yaml  # noqa: E402

import step2lib as s2  # noqa: E402
import stopa_audio as A  # noqa: E402
import stope_lib as L  # noqa: E402
import stope_audio_service as AS  # noqa: E402
import stope_client as SCL  # noqa: E402
import stope_analyze as AN  # noqa: E402

CFG = yaml.safe_load((EXP / "config-stope.yaml").read_text(encoding="utf-8"))
S2CFG = yaml.safe_load((EXPERIMENTS / "2026-11-26-step2-audio-check" / "config.yaml").read_text(encoding="utf-8"))
SR, N, P = 44100, 4410, 101
NWIN = A.window_samples(10.08, SR)


def test_source(n=SR, seed=0):
    """A stand-in source for the unit tests only (the run uses Step 2's telephone)."""
    return np.random.default_rng(seed).standard_normal(n) * 0.1


def pending_config() -> Path:
    """A temporary copy of config-stope.yaml with plan_confirmed: pending (the refusal tests; the committed one is confirmed)."""
    import re
    text = (EXP / "config-stope.yaml").read_text(encoding="utf-8")
    new, n = re.subn(r"^plan_confirmed:.*$", "plan_confirmed: pending", text, count=1, flags=re.M)
    assert n == 1
    p = Path(tempfile.mkdtemp()) / "config-stope-pending.yaml"
    p.write_text(new, encoding="utf-8")
    return p


def fake_ir(key, length=300):
    """A deterministic two-channel response per pose (test double for RLR's get_ir)."""
    seed = int(hashlib.sha256(np.asarray(key, dtype=np.float64).tobytes()).hexdigest()[:8], 16)
    g = np.random.default_rng(seed)
    return g.standard_normal((2, length)) * np.exp(-np.arange(length) / 60.0)


class FakeBackend:
    """Test double for RLRBackend: same methods, a made-up response per pose, the source at a fixed point."""

    def __init__(self):
        self.src = np.array([2.0, 1.0, 1.3])
        self.irs = []
        self.closed = 0

    def open(self, scene, target_ins_id, eye, forward):
        return {"source_gs": self.src.tolist()}

    def ir(self, eye, forward):
        ir = fake_ir(np.concatenate([eye, forward]))
        self.irs.append(ir)
        return ir, 0.001

    def los(self, eye):
        return True

    def close(self):
        self.closed += 1


# ============================================================================================ the clock and the clip
class Clock(unittest.TestCase):
    def test_substeps(self):
        self.assertEqual([L.substeps_of_frame(j, 3) for j in range(4)], [1, 3, 3, 3])
        self.assertEqual([L.last_substep_of_frame(j, 3) for j in range(4)], [0, 3, 6, 9])
        with self.assertRaises(ValueError):
            L.substeps_of_frame(-1, 3)

    def test_window_end_is_stop_a_training_end(self):
        # after frame j the clip holds P + 1 + 3j blocks: the end of stop A's window of source frame 3j
        for j in range(6):
            blocks = P + sum(L.substeps_of_frame(k, 3) for k in range(j + 1))
            self.assertEqual(blocks * N, A.window_end_sample(L.last_substep_of_frame(j, 3), P, N, "frame_step_end"))

    def test_config_clock(self):
        self.assertEqual(CFG["clock"]["preroll_steps"], A.preroll_steps(CFG["clock"]["window_s"], CFG["clock"]["video_fps"]))
        self.assertEqual(CFG["clock"]["substeps_per_frame"], 3)


class Clip(unittest.TestCase):
    def test_incremental_equals_stop_a_preroll_clip(self):
        src = test_source()
        frames = [fake_ir([k, 0.0]) for k in range(5)]           # one response per closed-loop frame
        irs = [frames[0]] + [frames[j] for j in range(1, 5) for _ in range(3)]   # per 0.1 s sub-step
        offset, C = 1234, int(round(0.05 * SR))
        batch = A.preroll_clip(src, irs, N, offset, C, P)
        clip = L.ClosedLoopClip(src, s2.step_block, N, offset, C, P, NWIN)
        clip.start(frames[0])
        for j in range(5):
            if j:
                for _ in range(3):
                    clip.add(frames[j])
            end = A.window_end_sample(L.last_substep_of_frame(j, 3), P, N, "frame_step_end")
            want = A.cut_window(batch, end, NWIN).astype(np.float32)
            np.testing.assert_array_equal(clip.window(NWIN), want)
            self.assertEqual(clip.substeps, L.last_substep_of_frame(j, 3) + 1)

    def test_guards(self):
        clip = L.ClosedLoopClip(test_source(), s2.step_block, N, 0, 10, P, NWIN)
        with self.assertRaises(RuntimeError):
            clip.add(fake_ir([0]))
        clip.start(fake_ir([0]))
        with self.assertRaises(RuntimeError):
            clip.start(fake_ir([0]))
        with self.assertRaises(ValueError):
            clip.window(NWIN + 10 * N)


class EpisodeAudioTest(unittest.TestCase):
    def make(self):
        b = FakeBackend()
        return AS.EpisodeAudio(b, S2CFG, CFG, test_source(), log=None), b

    def test_the_first_frame_line_names_the_mesh(self):
        class Named(FakeBackend):
            def open(self, *a):
                return {**super().open(*a), "mesh_rule": "repair", "boxes_left_out": 3}
        for backend, want in ((Named(), ("repair", 3)), (FakeBackend(), (None, None))):
            log = io.StringIO()
            ep = AS.EpisodeAudio(backend, S2CFG, CFG, test_source(), log=log)
            ep.start("e", "s", "7", 0, [0.0, 0.0, 1.3], [1.0, 0.0, 0.0])
            ep.add_frame(1, [0.1, 0.0, 1.3], [1.0, 0.0, 0.0])
            first, second = map(json.loads, log.getvalue().splitlines())
            self.assertEqual((first.get("mesh_rule"), first.get("boxes_left_out")), want)
            self.assertNotIn("mesh_rule", second)

    def test_frames_and_windows(self):
        ep, b = self.make()
        eye = lambda k: [0.1 * k, 0.0, 1.3]   # noqa: E731
        info = ep.start("0098_839977_50", "0098_839977", "7", 3, eye(0), [1.0, 0.0, 0.0])
        offset = int(np.random.default_rng(int(S2CFG["seed"]) + 3).integers(N))
        self.assertEqual(info["start_offset_samples"], offset)
        wins = [ep.window(0)]
        for j in range(1, 4):
            ep.add_frame(j, eye(j), [1.0, 0.0, 0.0])
            wins.append(ep.window(j))
        self.assertEqual(len(b.irs), 1 + 3 * 3)
        batch = A.preroll_clip(ep.source, b.irs, N, offset, int(round(0.05 * SR)), P)
        for j, w in enumerate(wins):
            end = A.window_end_sample(3 * j, P, N, "frame_step_end")
            np.testing.assert_array_equal(w["window"], A.cut_window(batch, end, NWIN).astype(np.float32))
            self.assertEqual(w["sha256"], L.array_sha256(w["window"]))
            self.assertEqual(w["substep"], 3 * j)
        ep.end()
        self.assertEqual(b.closed, 1)

    def test_refusals(self):
        ep, _ = self.make()
        with self.assertRaises(ValueError):            # ear height
            ep.start("e", "s", "7", 0, [0, 0, 1.0], [1, 0, 0])
        ep.eid = None
        ep.start("e", "s", "7", 0, [0, 0, 1.3], [1, 0, 0])
        with self.assertRaises(ValueError):            # frames in order
            ep.add_frame(2, [0, 0, 1.3], [1, 0, 0])
        with self.assertRaises(ValueError):            # window at the last rendered frame only
            ep.window(1)
        with self.assertRaises(RuntimeError):          # one episode at a time
            ep.start("f", "s", "7", 0, [0, 0, 1.3], [1, 0, 0])


class FakeRunner:
    """Test double for the encoder check's E1Runner: T1 of the right shape, made from the input's samples."""

    def run(self, xs, sr):
        out = []
        for x in xs:
            v = np.asarray(x, dtype=np.float64)
            t = np.arange(252)[:, None] * 1e-3 + v[0, :768][None, :]      # left channel only, so ear order shows
            out.append({"t1": t.astype(np.float32)})
        return out


class Encoder(unittest.TestCase):
    def test_tokens_gain_input_and_bins(self):
        acfg = {"n_tokens": 10, "frames_per_token": 25, "t1_frames": 252}
        svc = AS.EncoderService(FakeRunner(), -13.0, acfg, SR)
        w = (np.random.default_rng(1).standard_normal((2, NWIN)) * 0.01).astype(np.float32)
        r = svc.tokens(w, "intact")
        self.assertEqual(r["tokens"].shape, (10, 768))
        self.assertEqual(r["present"], 1.0)
        self.assertEqual(r["sha256"], L.array_sha256(r["tokens"]))
        self.assertEqual(r["window_sha256"], L.array_sha256(w))
        import features as F
        t1 = FakeRunner().run([F.make_input(w * 10.0 ** (-13.0 / 20.0), "two_ear")], SR)[0]["t1"]
        np.testing.assert_array_equal(r["tokens"], A.bin_frames(t1, 10, 25).astype(np.float32))
        self.assertEqual(svc.tokens(w, "off")["present"], 0.0)
        sw = svc.tokens(w, "swapped")
        self.assertFalse(np.array_equal(sw["tokens"], r["tokens"]))
        with self.assertRaises(ValueError):
            svc.tokens(w, "loud")


# ============================================================================================ wire and checks
GN0_PACK = """the GN0 client's msgpack-numpy format (gn0/remote/client.py lines 31 to 68 at c927781), restated for the test"""


def gn0_pack(obj):
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def unpack_array(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


def roundtrip(payload):
    import msgpack
    return msgpack.unpackb(msgpack.Packer(default=gn0_pack).pack(payload), object_hook=unpack_array)


class Wire(unittest.TestCase):
    def test_hash(self):
        t = np.arange(20, dtype=np.float32).reshape(2, 10)
        self.assertEqual(L.array_sha256(t), L.array_sha256(t.astype(np.float64)))
        self.assertNotEqual(L.array_sha256(t), L.array_sha256(t.reshape(10, 2)))
        self.assertNotEqual(L.array_sha256(t), L.array_sha256(t + np.float32(1e-6)))

    def test_roundtrip_through_msgpack(self):
        tok = np.random.default_rng(0).standard_normal((10, 768)).astype(np.float32)
        payload = {"endpoint": "infer", "session_id": "0098_839977_50", **L.wire_payload(tok, 1.0, 4, 32)}
        obs = roundtrip(payload)
        item = L.pop_wire(obs)
        self.assertEqual(item["sha_sent"], item["sha_received"])
        np.testing.assert_array_equal(item["tokens"], tok)
        self.assertEqual((item["query_index"], item["frame_index"], item["present"]), (4, 32, 1.0))
        self.assertEqual(sorted(obs), ["endpoint", "session_id"])        # the release sees no stope key

    def test_partial_and_absent(self):
        self.assertIsNone(L.pop_wire({"endpoint": "infer"}))
        w = L.wire_payload(np.zeros((10, 4), np.float32), 1.0, 0, 0)
        w.pop(L.WIRE_SHA)
        with self.assertRaises(ValueError):
            L.pop_wire(w)


class Checks(unittest.TestCase):
    def rows(self):
        c = [{"episode_id": "a", "query_index": i, "frame_index": 8 * i, "tokens_sha256": f"h{i}", "frame_is_step": True,
              "frames_match": True} for i in range(3)]
        s = [{"session_id": "a", "query_index": i, "frame_index": 8 * i, "sha_sent": f"h{i}", "sha_received": f"h{i}",
              "consumed": True} for i in range(3)]
        return c, s

    def test_join_pass_and_failures(self):
        c, s = self.rows()
        self.assertTrue(L.join_queries(c, s)["pass"])
        s[1]["sha_received"] = "x"
        self.assertFalse(L.join_queries(c, s)["pass"])
        c, s = self.rows()
        s[2]["consumed"] = False
        self.assertEqual(L.join_queries(c, s)["n_problems"], 1)
        c, s = self.rows()
        c[0]["frames_match"] = False
        self.assertFalse(L.join_queries(c, s)["pass"])
        c, s = self.rows()
        self.assertFalse(L.join_queries(c, s[:2])["pass"])
        self.assertFalse(L.join_queries([], [])["pass"])

    def test_outcomes_and_rule(self):
        ids = ["a", "b"]
        r = [{"id": "a", "success": 1.0, "spl": 0.5, "oracle_success": 1.0, "distance_to_goal": 1.0, "path_length": 3.0,
              "stop": "x"}, {"id": "b", "success": 0.0, "spl": 0.0, "oracle_success": 0.0, "distance_to_goal": float("nan"),
                             "path_length": 2.0, "stop": "y"}]
        same = L.compare_outcomes(r, [dict(x) for x in r], ids)
        self.assertEqual((same["n_any_differs"], same["n_compared"]), (0, 2))     # NaN equals NaN
        z = [dict(x) for x in r]
        z[0]["path_length"] = 3.0000001
        d = L.compare_outcomes(r, z, ids)
        self.assertEqual((d["n_any_differs"], d["n_success_differs"]), (1, 0))
        self.assertEqual(d["episodes"][0]["fields_differ"], ["path_length"])
        self.assertEqual(d["episodes"][0]["values"], {"path_length": {"a": 3.0, "b": 3.0000001}})
        self.assertEqual(d["n_per_field"]["path_length"], 1)
        self.assertEqual(sum(d["n_per_field"].values()), 1)
        dl = L.compare_outcomes(r, z, ids, labels=("R", "Z"))
        lines = L.episode_lines("Z_vs_R", dl)
        self.assertEqual(len(lines), 2)
        self.assertIn("a: differs in path_length (path_length R=3.0 Z=3.0000001)", lines[0])
        self.assertIn("b: same in all 6 fields", lines[1])
        self.assertIn("Z against R", L.comparison_header("Z_vs_R", dl))
        miss = L.compare_outcomes(r, z[:1], ids, labels=("R", "Z"))
        self.assertIn("missing in Z", L.episode_lines("x", miss)[1])
        self.assertIn("missing episodes 1", L.comparison_header("x", miss))
        self.assertEqual(L.compare_outcomes(z[:1], r, ids, labels=("R", "Z"))["episodes"][1]["missing_in"], "R")

        self.assertEqual(L.proposed_rule(same, None)["outcome"], "pass")
        self.assertEqual(L.proposed_rule(d, None)["outcome"], "R2 needed")
        self.assertEqual(L.proposed_rule(d, same)["outcome"], "fail")
        self.assertEqual(L.proposed_rule(d, d)["outcome"], "void")
        self.assertEqual(L.proposed_rule(L.compare_outcomes(r, z[:1], ids), None)["outcome"], "incomplete")

    def test_outcomes_string_multi_nan_none(self):
        ids = ["a"]
        base = {"id": "a", "success": 1.0, "spl": 0.5, "oracle_success": 1.0, "distance_to_goal": 1.0,
                "path_length": 3.0, "stop": "chunk_low_translation"}
        # a stop-reason string differs
        z = dict(base, stop="action_near_zero")
        d = L.compare_outcomes([base], [z], ids, labels=("R", "Z"))
        self.assertEqual((d["n_any_differs"], d["episodes"][0]["fields_differ"]), (1, ["stop"]))
        self.assertIn("stop R='chunk_low_translation' Z='action_near_zero'", L.episode_lines("Z_vs_R", d)[0])
        # several fields differ
        z = dict(base, success=0.0, spl=0.0, distance_to_goal=2.5)
        d = L.compare_outcomes([base], [z], ids, labels=("R", "Z"))
        self.assertEqual(d["episodes"][0]["fields_differ"], ["success", "spl", "distance_to_goal"])
        self.assertEqual((d["n_success_differs"], d["n_any_differs"]), (1, 1))
        self.assertEqual([d["n_per_field"][f] for f in L.OUTCOME_FIELDS], [1, 1, 0, 1, 0, 0])
        self.assertIn("differs in success, spl, distance_to_goal (success R=1.0 Z=0.0; spl R=0.5 Z=0.0; "
                      "distance_to_goal R=1.0 Z=2.5)", L.episode_lines("Z_vs_R", d)[0])
        # NaN: equal when NaN in both, differs when NaN in one
        n = dict(base, spl=float("nan"))
        self.assertEqual(L.compare_outcomes([n], [dict(n)], ids)["n_any_differs"], 0)
        d = L.compare_outcomes([base], [n], ids, labels=("R", "Z"))
        self.assertEqual(d["episodes"][0]["fields_differ"], ["spl"])
        # None or absent in both: missing_field, not "same", and not a difference (the rule is unchanged)
        a1 = dict(base, stop=None)
        b1 = {k: v for k, v in base.items() if k != "stop"}
        d = L.compare_outcomes([a1], [b1], ids, labels=("R", "Z"))
        self.assertEqual(d["episodes"][0]["fields_missing"], ["stop"])
        self.assertEqual((d["n_missing_field"], d["n_any_differs"]), (1, 0))
        line = L.episode_lines("Z_vs_R", d)[0]
        self.assertIn("missing_field stop (absent in both R and Z)", line)
        self.assertNotIn("same in all", line)
        self.assertIn("field absent in both 1", L.comparison_header("Z_vs_R", d))
        # None in one run only differs
        d = L.compare_outcomes([a1], [base], ids)
        self.assertEqual((d["episodes"][0]["fields_differ"], d["n_missing_field"]), (["stop"], 0))

    def test_pick(self):
        rows = [{"episode_id": "a", "ok": True}, {"episode_id": "b", "ok": False, "error": "RuntimeError('ear clipping failed')"},
                {"episode_id": "c", "ok": True}, {"episode_id": "d", "ok": True}]
        r = L.pick_episodes(rows, 2, "ear clipping failed")
        self.assertEqual((r["ids"], r["pass"], len(r["skipped"])), (["a", "c"], True, 1))
        rows[1]["error"] = "KeyError('structure')"
        self.assertFalse(L.pick_episodes(rows, 2, "ear clipping failed")["pass"])
        self.assertFalse(L.pick_episodes(rows[:1], 2, "ear clipping failed")["pass"])

    def test_finished_and_times(self):
        ev = [{"id": "a", "wall_s": 10.0, "first_in_launch": True}, {"id": "b", "wall_s": 4.0, "first_in_launch": False}]
        self.assertTrue(L.episodes_finished(ev, ["a", "b"])["pass"])
        self.assertFalse(L.episodes_finished(ev, ["a", "b", "c"])["pass"])
        self.assertFalse(L.episodes_finished(ev + [ev[0]], ["a", "b"])["pass"])
        t = L.episode_times(ev, ["a", "b"])
        self.assertEqual((t["sum_s"], t["mean_s_without_first"]), (14.0, 4.0))


# ============================================================================================ client and server
class FakeService:
    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def call(self, op, **args):
        self.calls.append(op)
        return self.handler(op, args)


class ClientServer(unittest.TestCase):
    """The client's bookkeeping (stope_client.Session) against the real EpisodeAudio with FakeBackend and the real
    EncoderService with FakeRunner; the requests through the GN0 wire format into the server's Runtime and stop A's
    real audio branch on test_stopa.py's made-up model; then the per-query join."""

    def test_end_to_end(self):
        import torch
        import test_stopa as T
        import stope_server as SV
        tmp = Path(tempfile.mkdtemp())
        ep_audio = AS.EpisodeAudio(FakeBackend(), S2CFG, CFG, test_source(), log=None)
        enc = AS.EncoderService(FakeRunner(), -13.0, {"n_tokens": 10, "frames_per_token": 25, "t1_frames": 252}, SR)

        def render_h(op, a):
            return {"start": ep_audio.start, "frame": ep_audio.add_frame, "window": ep_audio.window, "end": ep_audio.end}[op](**a)

        sess = SCL.Session(FakeService(render_h), FakeService(lambda op, a: enc.tokens(**a)), ["0098_839977_50"],
                           "intact", tmp / "client", 1e-3)
        env = types.SimpleNamespace(current_episode=types.SimpleNamespace(
            ref_json="/d/0098_839977/50.json", label_info={"ins_id": 7}))
        agent = types.SimpleNamespace(episode_id="0098_839977_50", step_idx=0, frames_since_query=[])
        # the server: stop A's change (feature_dim 768 here) on the made-up model, as the hook installs it
        torch.manual_seed(0)
        model = T.Model()
        scfg = T.cfg_small()
        scfg["audio"]["feature_dim"] = 768
        x = T.batch(B=1)
        torch.manual_seed(5)
        released = model.action_head.lazy_joint_video_action(None, dict(x))["action"]
        rt = SV.Runtime(scfg, "Z", tmp / "server")
        rt.report["install"] = SV.install_variant(model, scfg, "Z")
        rt.report["after"] = SV.after_post_initialize(model)
        head = model.action_head
        inner = head.lazy_joint_video_action
        outs = []

        def server_request(payload):
            obs = rt.on_request(roundtrip(payload))
            torch.manual_seed(5)
            outs.append(rt.forward(head, inner, None, dict(x)))
            return {"actions": []}

        # Env.reset renders frame 0; the agent's reset; then the loop: act -> (query) -> env.step renders
        sess.on_env_reset(env)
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
                server_request({"endpoint": "infer", "session_id": agent.episode_id, **wire})
                sess.after_reply(row, 0.0)
                agent.frames_since_query = []
            sess.record_call([0.1 * (step + 1), 0.0, 1.3], [0.1 * (step + 1) + 1.0, 0.0, 1.3])
        sess.end_episode("test")
        sess.close()
        rt.close()
        cq = AN.read_jsonl(tmp / "client" / "stope_client_queries.jsonl")
        sq = AN.read_jsonl(tmp / "server" / "stope_server_queries.jsonl")
        j = L.join_queries(cq, sq)
        self.assertTrue(j["pass"], j)
        self.assertEqual([r["frame_index"] for r in cq], [0, 8, 16])
        self.assertTrue(all(r["frame_is_step"] and r["frames_match"] for r in cq))
        self.assertEqual([r["audio_frames_since_query"] for r in cq], [1, 8, 8])
        # zero-init: stop A's whole change (LoRA B = 0, zero-init audio output) leaves the made-up model's action unchanged
        for o in outs:
            torch.testing.assert_close(o["action"], released, rtol=0, atol=0)
        self.assertEqual(head.stopa_audio.counts["forwards_with_audio"], 3)
        # refusals: a forward without the request's audio; an inference request without audio
        with self.assertRaises(RuntimeError):
            rt.forward(head, inner, None, dict(x))
        with self.assertRaises(RuntimeError):
            rt.on_request({"endpoint": "infer", "session_id": "s"})
        self.assertIsNotNone(rt.on_request({"endpoint": "reset"}))

    def test_variant_audio_only(self):
        import torch
        import test_stopa as T
        import stope_server as SV
        import stopa_patch as Pt
        model = T.Model()
        scfg = T.cfg_small()
        rep = SV.install_variant(model, scfg, "Z0")
        self.assertEqual(rep["lora_modules"], 0)
        self.assertFalse(any("lora_" in n for n, _ in model.named_parameters()))
        self.assertTrue(model.action_head.stopa_audio.require)
        with self.assertRaises(ValueError):
            SV.install_variant(T.Model(), scfg, "R")
        del Pt, torch

    def test_renderer_pose(self):
        e, f, n = SCL.renderer_pose([([0, 0, 1.3], [1, 0, 1.3]), ([0, 0, 1.3], [1, 0, 1.3])])
        self.assertEqual((e.tolist(), f.tolist(), n), ([0, 0, 1.3], [1, 0, 0], 2))
        with self.assertRaises(RuntimeError):
            SCL.renderer_pose([])
        with self.assertRaises(RuntimeError):
            SCL.renderer_pose([([0, 0, 1.3], [1, 0, 1.3]), ([0, 0, 1.3], [0, 1, 1.3])])
        # the agent-state rule of Step 2's export_poses: identity rotation -> forward +x
        e2, f2 = SCL.pose_from_state([0, 0, 1.3], [0, 0, 0, 1], lambda p: np.asarray(p, dtype=np.float64))
        np.testing.assert_allclose(f2, [1, 0, 0], atol=1e-6)

    def test_episode_must_be_listed(self):
        tmp = Path(tempfile.mkdtemp())
        sess = SCL.Session(FakeService(lambda o, a: {}), FakeService(lambda o, a: {}), ["x_1"], "intact", tmp, 1e-3)
        sess.on_env_reset(types.SimpleNamespace(current_episode=types.SimpleNamespace(ref_json="/d/y/2.json", label_info={"ins_id": 1})))
        with self.assertRaises(RuntimeError):
            sess.start_episode(types.SimpleNamespace(episode_id="y_2"))
        sess.close()


# ============================================================================================ hooks
class Hooks(unittest.TestCase):
    def run_py(self, hook, env, code="print('ran')"):
        e = {k: v for k, v in os.environ.items() if not k.startswith(("STOPE_", "RUNG1_", "LOCAL_RANK", "WORLD_SIZE"))}
        e.update(env)
        e["PYTHONPATH"] = str(HERE / hook)
        return subprocess.run([sys.executable, "-c", code], env=e, capture_output=True, text=True)

    def test_client_hook_fatal_without_config(self):
        r = self.run_py("stope_client_hook", {})
        self.assertEqual(r.returncode, 97, r.stderr)

    def test_server_hook(self):
        pend = pending_config()
        self.assertEqual(self.run_py("stope_server_hook", {}).returncode, 0)                  # torchrun parent: inert
        self.assertEqual(self.run_py("stope_server_hook", {"LOCAL_RANK": "0"}).returncode, 3)
        r = self.run_py("stope_server_hook", {"LOCAL_RANK": "0", "STOPE_CONFIG": str(EXP / "config-stope.yaml"),
                                              "WORLD_SIZE": "2"})
        self.assertEqual(r.returncode, 3)
        r = self.run_py("stope_server_hook", {"LOCAL_RANK": "0", "STOPE_CONFIG": str(pend),
                                              "STOPE_VARIANT": "Z0", "STOPE_RUN_DIR": tempfile.mkdtemp()})
        self.assertEqual(r.returncode, 3)                    # a config whose plan_confirmed is pending: refused
        self.assertIn("not confirmed", r.stderr)

    def test_run_sh_cleanup_tree(self):
        # stope-v1 departure 6: stope_run.sh's cleanup signals each started process's whole tree, so a server whose
        # workers sit in their own process group (torchrun) does not outlive the pass
        src = (HERE / "stope_run.sh").read_text(encoding="utf-8")
        fn = src[src.index("descendants() {"): src.index("\ncleanup() {")]
        self.assertIn('tree="$tree $(descendants "$p")"', src)
        self.assertIn("kill -TERM $tree", src)
        script = fn + """
bash -c 'sleep 30 & (set -m; sleep 30 & wait) & wait' &
P=$!
sleep 1
T="$(descendants $P)"
echo "$T"
kill -TERM $T 2>/dev/null
sleep 1
for p in $T; do kill -0 $p 2>/dev/null && echo "ALIVE $p" >&2; done
"""
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60)
        pids = r.stdout.split()
        self.assertGreaterEqual(len(pids), 4, r.stdout + r.stderr)  # the bash, its sleep, the subshell, its sleep
        self.assertNotIn("ALIVE", r.stderr)

    def test_import_hook(self):
        import stope_importhook as ih
        d = Path(tempfile.mkdtemp())
        (d / "stope_fake_target.py").write_text("X = 1\n", encoding="utf-8")
        sys.path.insert(0, str(d))
        seen = []
        f = ih.arm({"stope_fake_target": lambda m: seen.append(m.X)}, "test")
        try:
            import stope_fake_target  # noqa: F401
        finally:
            sys.meta_path.remove(f)
        self.assertEqual(seen, [1])
        with self.assertRaises(RuntimeError):
            ih.arm({"stope_fake_target": lambda m: None}, "test")


# ============================================================================================ config and estimate
class Config(unittest.TestCase):
    def test_hashes_match_the_repo(self):
        pairs = [(CFG["step1"]["config"], CFG["step1"]["config_sha256"]),
                 (CFG["server"]["stopa_config"], CFG["server"]["stopa_config_sha256"]),
                 (CFG["audio"]["step2_config"], CFG["audio"]["step2_config_sha256"]),
                 (CFG["audio"]["encoder_check_config"], CFG["audio"]["encoder_check_config_sha256"])]
        for rel, want in pairs:
            self.assertEqual(AN.sha256_file((EXP / rel).resolve()), want, rel)

    def test_host_check_as_stop_d(self):
        sd = yaml.safe_load((EXP / "config-stopd.yaml").read_text(encoding="utf-8"))
        self.assertEqual(CFG["host_check"], sd["host_check"])

    def test_pending_refused(self):
        pend = pending_config()                    # a temporary copy with plan_confirmed: pending (stope-v1 departure 1:
        with self.assertRaises(SystemExit):        # the committed config is confirmed, so the test must not use it)
            AN.load_config(pend)
        self.assertIn("gain_db", AN.load_config(pend, allow_pending=True)["audio"])
        self.assertIn("gain_db", AN.load_config()["audio"])        # the committed, confirmed config is accepted

    def test_report_summary_out(self):
        # stope-v1: the Mac reading again writes beside the run folder, never over the machine's summary.json
        run = Path(tempfile.mkdtemp())
        (run / "ids.txt").write_text("\n".join(f"id{i}" for i in range(3)) + "\n", encoding="utf-8")
        (run / "runs" / "R").mkdir(parents=True)
        out = Path(tempfile.mkdtemp()) / "summary-with-step1.json"
        self.assertEqual(AN.main(["report", "--run", str(run), "--summary-out", str(out)]), 0)
        self.assertTrue(out.exists())
        self.assertFalse((run / "summary.json").exists())
        self.assertEqual(AN.main(["report", "--run", str(run)]), 0)
        self.assertTrue((run / "summary.json").exists())

    def test_run_sh_check_config_argv(self):
        # stope-v1 departure 5: stope_run.sh's check-config call must parse (--config belongs before the subcommand)
        import re
        import shlex
        line = next(x for x in (HERE / "stope_run.sh").read_text(encoding="utf-8").splitlines()
                    if "stope_analyze.py" in x and "check-config" in x)
        ids = Path(tempfile.mkdtemp()) / "ids.txt"
        ids.write_text("\n".join(f"id{i}" for i in range(int(CFG["episodes"]["n"]))) + "\n", encoding="utf-8")
        argv = shlex.split(re.split(r"\s\|\|\s", line)[0])
        argv = [{"$SRC_DIR/stope_analyze.py": "x", "$CONFIG": str(EXP / "config-stope.yaml"), "$IDS": str(ids)}.get(t, t)
                for t in argv]
        self.assertEqual(argv[:2], ["$PY", "x"])
        self.assertEqual(AN.main(argv[2:]), 0)

    def test_variants(self):
        self.assertEqual(CFG["variants"]["order"], ["R", "Z0", "Z"])
        self.assertEqual(CFG["variants"]["condition"], "intact")
        L.condition_input(CFG["variants"]["condition"])

    def test_estimate(self):
        m = dict(CFG["timing"], clock=CFG["clock"])
        lo, hi = L.estimate(m, True), L.estimate(m, False)
        self.assertLess(lo["total_h"], hi["total_h"])
        self.assertIn("R2", hi["passes_s"])
        self.assertNotIn("R2", lo["passes_s"])
        # audio adds the render (sub-steps x (simulate + synthesis)), the pre-roll, the scene set-up and E1 per query
        s1 = m["step1"]
        client = s1["dev10_wall_s"] - s1["dev10_queries"] * s1["forward_s"]
        add = lo["passes_s"]["Z"] - lo["passes_s"]["R"]
        sub = (s1["dev10_frames"] - 10) * 3 + 10
        want = (sub * (m["stopd"]["simulate_s_per_step"] + m["stopd"]["synth_s_per_step"])
                + 10 * (101 * m["stopd"]["synth_s_per_step"] + m["stopd"]["scene_setup_s_mean"]) + 106 * 0.058)
        self.assertAlmostEqual(add, want, places=6)
        self.assertGreater(client, 0)


if __name__ == "__main__":
    unittest.main()
