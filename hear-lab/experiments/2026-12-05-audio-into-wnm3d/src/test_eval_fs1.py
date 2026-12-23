from __future__ import annotations

import copy
import json
import re
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

import test_stope as TS
import test_train_closedloop as TCL
import stope_analyze as AN
import stope_importhook as IH
import stope_instruction as SI
import stope_lib as L
import stope_probe as SP
import stope_server as SV
import test_stopa as T

FI = SI.FI
HERE = TS.HERE
EXP = TS.EXP
FS1_PATH = EXP / "config-eval-fs1.yaml"
FS1 = yaml.safe_load(FS1_PATH.read_text(encoding="utf-8"))
BASE = yaml.safe_load((EXP / "config-eval.yaml").read_text(encoding="utf-8"))
TRAIN_FS1 = yaml.safe_load((EXP / "config-train-fs1.yaml").read_text(encoding="utf-8"))
SENT = "Go to the sound."
WEIGHTS_SHA = "61378d677b2721abe67b9141a31cad33e9f43169f8776882cf2006d7405119da"
DEV279_SHA = "96d18eec956a514db4337590a9145433a59df5f968c10062d0945f8ba2cdc3c1"
MAIN_EXP = Path("/Users/michaelr808/Desktop/research/research26-27/hear-lab/experiments/2026-12-05-audio-into-wnm3d")
NAMED = "Go to the red armchair in the bedroom."
EXPECTED_CHANGED = ["episodes.candidates_file", "episodes.candidates_first_n", "episodes.candidates_sha256", "episodes.n",
                    "episodes.recheck_n",
                    "instruction.always_use_default_instruction", "instruction.default_instruction",
                    "instruction.probe_instruction", "instruction.variants", "rental.run_name",
                    "server.stopa_config_sha256", "server.trained_weights.accepted_paths", "server.trained_weights.conf.file",
                    "server.trained_weights.conf.sha256", "server.trained_weights.file",
                    "server.trained_weights.metadata.file", "server.trained_weights.metadata.sha256",
                    "server.trained_weights.model_config.file", "server.trained_weights.model_config.sha256",
                    "server.trained_weights.sha256", "upstream.files_sha256.WNM-3D/scripts/inference/wnm_3d_common.py"]


RUN_COMMIT_FIELDS = ["plan_confirmed", "rental.disk_gb", "rental.machine", "rental.quote_usd", "rental.stop_after_create_h"]


def pending_copy() -> Path:
    c = copy.deepcopy(FS1)
    c["plan_confirmed"] = "pending"
    c["rental"].update({"machine": "pending", "disk_gb": "pending", "quote_usd": "pending", "stop_after_create_h": "pending"})
    p = Path(tempfile.mkdtemp()) / "config-eval-fs1.yaml"
    p.write_text(yaml.safe_dump(c, sort_keys=False), encoding="utf-8")
    return p


def confirmed_copy(cfg: dict = None) -> Path:
    c = copy.deepcopy(cfg or FS1)
    c["plan_confirmed"] = "2026-12-14"
    c["rental"].update({"machine": "test", "disk_gb": 200, "quote_usd": 1.0, "stop_after_create_h": 1.0})
    p = Path(tempfile.mkdtemp()) / "config-eval-fs1.yaml"
    p.write_text(yaml.safe_dump(c, sort_keys=False), encoding="utf-8")
    return p


class StubModality(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    apply_to: list = Field(default_factory=list)
    training: bool = True

    def train(self):
        self.training = True

    def eval(self):
        self.training = False


class StubComposed(StubModality):
    transforms: list

    def eval(self):
        for t in self.transforms:
            t.eval()
        self.training = False


class StubVideo(StubModality):
    state_horizon: int = 4


def transform_class(frozen: bool = False):
    class WNM3DTransform(StubModality):
        model_config = ConfigDict(arbitrary_types_allowed=True, frozen=frozen)
        language_dropout_prob: float = 0.0
        always_use_default_instruction: bool = False
        default_instruction: str
        _language_key: Optional[str] = PrivateAttr(default=None)

        def check_keys_and_batch_size(self, data):
            keys = [k for k in data if "annotation" in k]
            self._language_key = keys[0] if keys else None
            return False, 1

        def _prepare_language(self, data):
            if self._language_key is None:
                raw = self.default_instruction
            else:
                raw = data[self._language_key]
                if isinstance(raw, np.ndarray):
                    raw = raw.item() if raw.size == 1 else raw[0]
                if isinstance(raw, list):
                    raw = raw[0]
            if self.always_use_default_instruction:
                raw = self.default_instruction
            return str(raw)

    return WNM3DTransform


def stub_modules(n_transforms: int = 1):
    cls = transform_class()

    class WNM3DInferencePolicy:
        def __init__(self):
            ts = [StubVideo()] + [cls(default_instruction="Perform the default behavior.") for _ in range(n_transforms)]
            self.eval_transform = StubComposed(transforms=ts)
            self.eval_transform.eval()

    pm = types.ModuleType(SI.POLICY_MODULE)
    pm.WNM3DInferencePolicy = WNM3DInferencePolicy
    tm = types.ModuleType(SI.TRANSFORM_MODULE)
    tm.WNM3DTransform = cls
    return pm, tm


def settings_t() -> dict:
    return SI.settings(FS1, "T", SV.VARIANTS)


class ConfigEvalFs1(unittest.TestCase):
    def test_differs_from_config_eval_only_where_named(self):
        rep = SI.config_diff(FS1, BASE)
        self.assertTrue(rep["passed"], rep)
        self.assertEqual([k for k in rep["changed"] if k not in RUN_COMMIT_FIELDS], EXPECTED_CHANGED)
        self.assertEqual(AN.main(["--config", str(FS1_PATH), "init-run", str(Path(tempfile.mkdtemp()) / "r")]), 0)

    def test_other_changes_refused(self):
        for path, value in ((("audio", "gain_db"), -13.0), (("features", "dim"), 128), (("variants", "condition"), "off"),
                            (("server", "stopa_config"), "config-train-fs1.yaml"), (("timing", "setup_h"), [1, 2]),
                            (("episodes", "allowed_failure_text"), "anything")):
            c = copy.deepcopy(FS1)
            c[path[0]][path[1]] = value
            rep = SI.config_diff(c, BASE)
            self.assertFalse(rep["passed"], path)
            self.assertIn(".".join(path), rep["not_allowed"])
        c = copy.deepcopy(FS1)
        c["plan_confirmed"] = "2026-12-14"
        c["rental"].update({"machine": 1, "disk_gb": 200, "quote_usd": 3.0, "stop_after_create_h": 9})
        self.assertTrue(SI.config_diff(c, BASE)["passed"])

    def test_sentence_is_the_trainings(self):
        self.assertEqual(FI.expected_instruction(FS1), SENT)
        for k in (FI.SWITCH, FI.SENTENCE):
            self.assertEqual(FS1["instruction"][k], TRAIN_FS1["instruction"][k])
        self.assertEqual(SI.main(["training-instruction", "--config", str(FS1_PATH), "--train-config",
                                  str(EXP / "config-train-fs1.yaml")]), 0)
        self.assertEqual(settings_t(), {"sentence": SENT, "probe_instruction": FS1["instruction"]["probe_instruction"],
                                        "variant": "T"})
        self.assertIsNone(SI.settings(FS1, "Z0", SV.VARIANTS))
        self.assertIsNone(SI.settings(FS1, "Z", SV.VARIANTS))
        self.assertIsNone(SI.settings(BASE, "T", SV.VARIANTS))
        self.assertNotEqual(FS1["instruction"]["probe_instruction"], SENT)

    def test_model_values(self):
        self.assertEqual(FS1["server"]["stopa_config"], BASE["server"]["stopa_config"])
        self.assertEqual(FS1["server"]["stopa_config_sha256"], AN.sha256_file(EXP / FS1["server"]["stopa_config"]))
        self.assertEqual(FS1["server"]["trained_weights"]["sha256"], WEIGHTS_SHA)
        self.assertTrue(WEIGHTS_SHA.startswith("61378d67") and WEIGHTS_SHA.endswith("19da"))
        w = SV.eval_weights(FS1, {"audio": {"features": {"dim": 192}}}, "T", EXP)
        self.assertEqual(w, {"file": str(EXP / "results/train-fs1/runs/train/model.safetensors"), "sha256": WEIGHTS_SHA})
        self.assertEqual(FS1["rental"]["run_name"], "eval-fs1")
        self.assertEqual((FS1["episodes"]["n"], FS1["episodes"]["recheck_n"], FS1["episodes"]["candidates_first_n"]),
                         (279, 10, 279))
        self.assertEqual(FS1["episodes"]["candidates_file"], "results/eval-fs1-devset/dev_set_279.txt")
        self.assertEqual(FS1["episodes"]["candidates_sha256"], DEV279_SHA)
        counts = json.loads((EXP / "results/eval-fs1-devset/counts.json").read_text(encoding="utf-8"))
        self.assertEqual(counts["dev_set_279_sha256"], DEV279_SHA)
        self.assertEqual(counts["candidates_300_sha256"], BASE["episodes"]["candidates_sha256"])
        self.assertEqual((counts["ids"]["kept"], counts["ids"]["left_out"], counts["scenes"]["left_out"]), (279, 21, 17))

    @unittest.skipUnless((MAIN_EXP / "results/eval-fs1-devset/dev_set_279.txt").exists(), "main checkout only")
    def test_dev_set_279_on_the_mac(self):
        f279 = MAIN_EXP / "results/eval-fs1-devset/dev_set_279.txt"
        self.assertEqual(AN.sha256_file(f279), DEV279_SHA)
        kept = f279.read_text(encoding="utf-8").split()
        whole = (MAIN_EXP / "results/stopb-v1/dev_set_ids.txt").read_text(encoding="utf-8").split()
        left = json.loads((MAIN_EXP / "results/eval-fs1-devset/left_out.json").read_text(encoding="utf-8"))
        self.assertEqual(kept, [i for i in whole if i not in {r["episode_id"] for r in left}])
        self.assertEqual((len(kept), len(left), len({r["scene"] for r in left})), (279, 21, 17))

    @unittest.skipUnless((MAIN_EXP / "results/train-fs1/runs/train/model.safetensors").exists(), "main checkout only")
    def test_weights_on_the_mac(self):
        self.assertEqual(AN.sha256_file(MAIN_EXP / "results/train-fs1/runs/train/model.safetensors"), WEIGHTS_SHA)

    def test_pending_refuses(self):
        pend = pending_copy()
        with self.assertRaises(SystemExit):
            AN.load_config(pend)
        self.assertIn("instruction", AN.load_config(pend, allow_pending=True))
        self.assertIn("instruction", AN.load_config(confirmed_copy()))

    def test_settings_refusals(self):
        bad = []
        for change in ({FI.SWITCH: False}, {FI.SENTENCE: ""}, {FI.SENTENCE: "Go $HOME."}, {"variants": []},
                       {"variants": ["R"]}, {"variants": ["T", "T"]}, {"variants": "T"}, {"probe_instruction": SENT},
                       {"probe_instruction": ""}, {"probe_instruction": " Go to the sofa."}, {"extra": 1}):
            c = copy.deepcopy(FS1)
            c["instruction"].update(change)
            bad.append(c)
        c = copy.deepcopy(FS1)
        del c["instruction"]["probe_instruction"]
        bad.append(c)
        for c in bad:
            with self.assertRaises(RuntimeError, msg=str(c["instruction"])):
                SI.settings(c, "T", SV.VARIANTS)

    def runtime_for(self, variant):
        import os
        c = copy.deepcopy(FS1)
        c["server"]["stopa_config"] = str(EXP / FS1["server"]["stopa_config"])
        env = {"STOPE_CONFIG": str(confirmed_copy(c)), "STOPE_VARIANT": variant, "STOPE_RUN_DIR": tempfile.mkdtemp()}
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            return SV.runtime_from_env()
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_server_runtime_from_env(self):
        rt = self.runtime_for("Z0")
        self.assertIsNone(rt.instruction)
        self.assertIsNone(rt.watch)
        self.assertTrue(rt.features)
        rt.close()
        rt = self.runtime_for("T")
        self.assertEqual(rt.instruction, settings_t())
        self.assertIsNotNone(rt.watch)
        self.assertEqual(rt.weights["sha256"], WEIGHTS_SHA)
        self.assertTrue(rt.weights["file"].endswith("results/train-fs1/runs/train/model.safetensors"))
        rt.close()


class StubHook(unittest.TestCase):
    def runtime(self, s=None, scfg=None):
        self.tmp = Path(tempfile.mkdtemp())
        return SV.Runtime(scfg or T.cfg_small(), "T", self.tmp, instruction=s if s is not None else settings_t())

    def test_policy_init_sets_the_fields_from_the_config(self):
        rt = self.runtime()
        pm, tm = stub_modules()
        said = []
        SI.wrap_transform(tm, rt.watch)
        SI.wrap_policy(pm, rt.watch, said.append)
        policy = pm.WNM3DInferencePolicy()
        t = SI.wnm3d_transforms(policy.eval_transform)[0]
        self.assertIs(t.always_use_default_instruction, True)
        self.assertEqual(t.default_instruction, SENT)
        self.assertFalse(t.training)
        rep = json.loads((self.tmp / SI.REPORT_NAME).read_text())
        self.assertEqual(rep["before"], {FI.SWITCH: False, FI.SENTENCE: "Perform the default behavior."})
        self.assertEqual(rep["after"], {FI.SWITCH: True, FI.SENTENCE: SENT})
        self.assertIn("instruction set", said[0])
        rt.box.put({"query_index": 0}, "0098_839977_50")
        self.assertEqual(FI.language_seen(t, NAMED, "eval"), SENT)
        self.assertEqual(FI.language_seen(t, NAMED, "train"), SENT)
        rows = SI.read_rows(self.tmp / SI.LOG_NAME)
        self.assertEqual([(r["session_id"], r["incoming"], r["passed_on"]) for r in rows],
                         [("0098_839977_50", NAMED, SENT)] * 2)
        rt.close()

    def test_values_come_from_the_config(self):
        s = dict(settings_t(), sentence="Find the source of the sound.")
        rt = self.runtime(s)
        pm, tm = stub_modules()
        SI.wrap_transform(tm, rt.watch)
        SI.wrap_policy(pm, rt.watch, lambda m: None)
        t = SI.wnm3d_transforms(pm.WNM3DInferencePolicy().eval_transform)[0]
        self.assertEqual(FI.language_seen(t, NAMED, "eval"), "Find the source of the sound.")
        rt.close()

    def test_other_text_refused(self):
        rt = self.runtime()
        pm, tm = stub_modules()
        SI.wrap_transform(tm, rt.watch)
        SI.wrap_policy(pm, rt.watch, lambda m: None)
        t = SI.wnm3d_transforms(pm.WNM3DInferencePolicy().eval_transform)[0]
        t.always_use_default_instruction = False
        with self.assertRaises(RuntimeError):
            FI.language_seen(t, NAMED, "eval")
        rows = SI.read_rows(self.tmp / SI.LOG_NAME)
        self.assertEqual([r["passed_on_is_sentence"] for r in rows], [False])
        rt.close()

    def test_refusals_at_policy_init(self):
        for n in (0, 2):
            rt = self.runtime()
            pm, tm = stub_modules(n)
            SI.wrap_transform(tm, rt.watch)
            SI.wrap_policy(pm, rt.watch, lambda m: None)
            with self.assertRaises(RuntimeError):
                pm.WNM3DInferencePolicy()
            rt.close()
        rt = self.runtime()
        pm, tm = stub_modules()
        SI.wrap_policy(pm, rt.watch, lambda m: None)
        with self.assertRaises(RuntimeError):
            pm.WNM3DInferencePolicy()
        rt.close()
        t = transform_class(frozen=True)(default_instruction="Perform the default behavior.")
        with self.assertRaises(Exception):
            SI.set_on_policy(types.SimpleNamespace(eval_transform=StubComposed(transforms=[t])), settings_t())
        self.assertFalse(t.always_use_default_instruction)

    def test_text_of(self):
        self.assertEqual(SI.text_of(np.array([NAMED])), NAMED)
        self.assertEqual(SI.text_of(np.array([[NAMED, "x"]])), NAMED)
        self.assertEqual(SI.text_of([NAMED.encode()]), NAMED)
        self.assertEqual(SI.text_of(np.array([], dtype=str)), "")
        self.assertIsNone(SI.text_of(None))

    def test_through_the_import_hook(self):
        d = Path(tempfile.mkdtemp())
        pkg = d / "gammanav" / "vln" / "model" / "wnm_3d"
        (pkg / "transform").mkdir(parents=True)
        for p in (d / "gammanav", d / "gammanav/vln", d / "gammanav/vln/model", pkg, pkg / "transform"):
            (p / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "transform" / "wnm_3d_cotrain.py").write_text(
            "import test_eval_fs1 as E\nWNM3DTransform = E.transform_class()\n", encoding="utf-8")
        (pkg / "inference_policy.py").write_text(
            "import test_eval_fs1 as E\n"
            "from gammanav.vln.model.wnm_3d.transform.wnm_3d_cotrain import WNM3DTransform\n"
            "class WNM3DInferencePolicy:\n"
            "    def __init__(self):\n"
            "        self.eval_transform = E.StubComposed(transforms=[E.StubVideo(), WNM3DTransform(default_instruction='Perform the default behavior.')])\n"
            "        self.eval_transform.eval()\n", encoding="utf-8")
        already = [m for m in (SI.POLICY_MODULE, SI.TRANSFORM_MODULE, "gammanav.vln.model.wnm_3d.model",
                               "openpi_client.msgpack_numpy") if m in sys.modules]
        self.assertEqual(already, [])
        rt = self.runtime()
        sys.path.insert(0, str(d))
        finder = SV.install(rt)
        try:
            import importlib
            pm = importlib.import_module(SI.POLICY_MODULE)
            policy = pm.WNM3DInferencePolicy()
            t = SI.wnm3d_transforms(policy.eval_transform)[0]
            rt.box.put({"query_index": 0}, "ep")
            self.assertEqual(FI.language_seen(t, NAMED, "eval"), SENT)
        finally:
            sys.meta_path.remove(finder)
            sys.path.remove(str(d))
            for m in [m for m in sys.modules if m == "gammanav" or m.startswith("gammanav.")]:
                del sys.modules[m]
        self.assertEqual(set(finder.done), {SI.POLICY_MODULE, SI.TRANSFORM_MODULE})
        self.assertTrue((self.tmp / SI.REPORT_NAME).exists())
        rt.close()

    def test_variant_without_instruction_arms_nothing_new(self):
        rt = SV.Runtime(T.cfg_small(), "Z0", tempfile.mkdtemp(), instruction=SI.settings(FS1, "Z0", SV.VARIANTS))
        self.assertIsNone(rt.watch)
        f = SV.install(rt)
        sys.meta_path.remove(f)
        self.assertEqual(set(f.targets), {"gammanav.vln.model.wnm_3d.model", "openpi_client.msgpack_numpy"})
        rt.close()


class FakeServer:
    def __init__(self, test, s, set_fields=True, resolution=(64, 48)):
        test.tmp = Path(tempfile.mkdtemp())
        self.cfg = TCL.feat_cfg(test.tmp)
        torch.manual_seed(0)
        self.model = T.Model()
        self.rt = SV.Runtime(self.cfg, "Z0", test.tmp / "server", instruction=s)
        SV.install_variant(self.model, self.cfg, "Z0")
        SV.after_post_initialize(self.model)
        self.head = self.model.action_head
        self.inner = self.head.lazy_joint_video_action
        pm, tm = stub_modules()
        SI.wrap_transform(tm, self.rt.watch)
        if set_fields:
            SI.wrap_policy(pm, self.rt.watch, lambda m: None)
        self.policy = pm.WNM3DInferencePolicy()
        self.metadata = {"input_format": {"raw_resolution": list(resolution)}}
        self.resolution = resolution
        self.closed = 0
        self.seen = []

    def __call__(self):
        return self

    def request(self, payload):
        obs = TS.roundtrip(payload)
        try:
            self.rt.on_request(obs)
            frames = np.asarray(obs["images"])
            if frames.shape != (1, self.resolution[1], self.resolution[0], 3) or frames.dtype != np.uint8:
                raise ValueError(f"frames {frames.shape} {frames.dtype}")
            t = SI.wnm3d_transforms(self.policy.eval_transform)[0]
            self.seen.append(FI.language_seen(t, obs["instruction"], "eval"))
            torch.manual_seed(5)
            self.rt.forward(self.head, self.inner, None, dict(T.batch(B=1)))
            return {"action_type": "nav_delta", "actions": np.zeros((8, 3), np.float32)}
        except Exception as exc:
            self.rt.box.take()
            self.seen.append(repr(exc))
            return {"error": "Internal server error"}

    def close(self):
        self.closed += 1


class Probe(unittest.TestCase):
    def test_check_v_passes_before_the_first_episode(self):
        srv = FakeServer(self, settings_t())
        v = SP.run(FS1, srv.cfg, "T", self.tmp / "server", srv)
        self.assertTrue(v["passed"], v)
        self.assertTrue(v["sent"] and v["replied_with_actions"])
        self.assertEqual(srv.seen, [SENT])
        self.assertEqual(v["probe_rows"][0]["incoming"], FS1["instruction"]["probe_instruction"])
        self.assertEqual(v["probe_rows"][0]["passed_on"], SENT)
        self.assertEqual(v["payload"]["images"], {"shape": [1, 48, 64, 3], "dtype": "uint8"})
        self.assertEqual(v["payload"][L.WIRE_FEATS], {"shape": [10, 192], "dtype": "float32"})
        self.assertEqual(v["payload"]["session_id"], SI.PROBE_SESSION)
        self.assertEqual(srv.closed, 1)
        srv.rt.close()
        self.assertEqual(SI.read_rows(self.tmp / "server" / "stope_server_queries.jsonl"), [])
        probe_rows = SI.read_rows(self.tmp / "server" / SI.PROBE_LOG_NAME)
        self.assertEqual([(r["session_id"], r["present"], r["consumed"]) for r in probe_rows],
                         [(SI.PROBE_SESSION, 0.0, True)])

    def test_check_v_refuses_when_the_fields_were_not_set(self):
        srv = FakeServer(self, settings_t(), set_fields=False)
        v = SP.run(FS1, srv.cfg, "T", self.tmp / "server", srv)
        self.assertFalse(v["passed"])
        self.assertFalse(v["replied_with_actions"])
        self.assertIn("RuntimeError", srv.seen[0])
        self.assertEqual(v["probe_rows"][0]["passed_on"], FS1["instruction"]["probe_instruction"])
        srv.rt.close()

    def test_check_v_refuses_rows_from_another_session(self):
        s = settings_t()
        rows = [{"session_id": SI.PROBE_SESSION, "incoming": s["probe_instruction"], "passed_on": SENT}]
        self.assertTrue(SI.probe_verdict(rows, s)["passed"])
        self.assertFalse(SI.probe_verdict(rows + [{"session_id": "ep", "incoming": NAMED, "passed_on": SENT}], s)["passed"])
        self.assertFalse(SI.probe_verdict(rows * 2, s)["passed"])
        self.assertFalse(SI.probe_verdict([dict(rows[0], incoming=SENT)], s)["passed"])
        self.assertFalse(SI.probe_verdict([], s)["passed"])

    def test_not_sent_for_other_variants(self):
        def boom():
            raise AssertionError("no connection for Z0")
        v = SP.run(FS1, {}, "Z0", tempfile.mkdtemp(), boom)
        self.assertEqual((v["passed"], v["sent"]), (True, False))

    def test_main_exit_codes(self):
        p = confirmed_copy()
        srv = FakeServer(self, settings_t())
        out = self.tmp / "probe.json"
        argv = ["--config", str(p), "--variant", "T", "--run-dir", str(self.tmp / "server"), "--port", "8000",
                "--out", str(out)]
        self.assertEqual(SP.main(argv, client_factory=srv), 0)
        self.assertTrue(json.loads(out.read_text())["passed"])
        srv.rt.close()
        srv = FakeServer(self, settings_t(), set_fields=False)
        out = self.tmp / "probe.json"
        argv[argv.index("--run-dir") + 1] = str(self.tmp / "server")
        argv[-1] = str(out)
        self.assertEqual(SP.main(argv, client_factory=srv), 5)
        srv.rt.close()
        argv[argv.index("--variant") + 1] = "Z0"
        self.assertEqual(SP.main(argv, client_factory=None), 0)
        self.assertFalse(json.loads(out.read_text())["sent"])
        with self.assertRaises(SystemExit):
            SP.main(["--config", str(pending_copy()), "--variant", "T", "--run-dir", "x", "--port", "8000", "--out",
                     str(self.tmp / "o.json")], client_factory=srv)


class CheckConfig(unittest.TestCase):
    def ids(self, n, prefix="id"):
        p = Path(tempfile.mkdtemp()) / "ids.txt"
        p.write_text("".join(f"{prefix}{i}\n" for i in range(n)), encoding="utf-8")
        return p

    def check(self, cfg_path, ids, *extra):
        return AN.main(["--config", str(cfg_path), "check-config", "--ids", str(ids), *extra])

    def test_counts_and_subset(self):
        p = confirmed_copy()
        self.assertEqual(self.check(p, self.ids(279)), 0)
        self.assertEqual(self.check(p, self.ids(10)), 0)
        for n in (300, 278, 11, 0):
            with self.assertRaises(SystemExit):
                self.check(p, self.ids(n))
        whole = self.ids(279)
        self.assertEqual(self.check(p, self.ids(3), "--subset-of", str(whole)), 0)
        with self.assertRaises(SystemExit):
            self.check(p, self.ids(3, "other"), "--subset-of", str(whole))
        with self.assertRaises(SystemExit):
            self.check(p, self.ids(3), "--subset-of", str(self.ids(278)))
        with self.assertRaises(SystemExit):
            self.check(pending_copy(), self.ids(279))

    def test_pick_needs_every_frozen_id(self):
        rows = [{"episode_id": f"id{i}", "scene": f"s{i}", "ok": True, "error": None} for i in range(279)]
        res = L.pick_episodes(rows, FS1["episodes"]["n"], FS1["episodes"]["allowed_failure_text"])
        self.assertTrue(res["pass"])
        self.assertEqual(res["ids"], [r["episode_id"] for r in rows])
        for err in ("ValueError('ear clipping failed (polygon not simple?)')", "ValueError('too many values to unpack (expected 2)')"):
            bad = [dict(r) for r in rows]
            bad[100].update(ok=False, error=err)
            self.assertFalse(L.pick_episodes(bad, FS1["episodes"]["n"], FS1["episodes"]["allowed_failure_text"])["pass"])

    def test_stop_e_config_unchanged(self):
        self.assertEqual(self.check(EXP / "config-stope.yaml", self.ids(10)), 0)
        with self.assertRaises(SystemExit) as cm:
            self.check(EXP / "config-stope.yaml", self.ids(300))
        self.assertEqual(str(cm.exception), "REFUSED: 300 ids, config says 10")


class RunSh(unittest.TestCase):
    SRC = (HERE / "stope_run.sh").read_text(encoding="utf-8")

    def run_sh(self, *args):
        return subprocess.run(["bash", str(HERE / "stope_run.sh"), *args], capture_output=True, text=True, timeout=60)

    def audio_args(self):
        return ["--scenes-root", "s", "--rlr-root", "r", "--hrtf", "h", "--sound", "w", "--e1-model-dir", "m",
                "--gain-file", "g"]

    def test_bash_n(self):
        self.assertEqual(subprocess.run(["bash", "-n", str(HERE / "stope_run.sh")]).returncode, 0)

    def test_argument_checks(self):
        ids = str(CheckConfig().ids(279))
        base = ["--run-root", tempfile.mkdtemp(), "--ids", ids, "--repo-commit", "abc", "--config", str(FS1_PATH)]
        r = self.run_sh("--variant", "T", "--condition", "sideways", *base, *self.audio_args())
        self.assertIn("--condition must be intact, swapped, off or one_channel", r.stderr)
        r = self.run_sh("--variant", "R", "--condition", "intact", *base)
        self.assertIn("--condition is for the audio variants", r.stderr)
        r = self.run_sh("--variant", "T", "--condition", "off", "--subset-of", "/nonexistent/ids.txt", *base,
                        *self.audio_args())
        self.assertNotEqual(r.returncode, 0)
        for cond in ("intact", "swapped", "off"):
            r = self.run_sh("--variant", "T", "--condition", cond, *base, *self.audio_args())
            self.assertEqual(r.returncode, 1)
            self.assertIn("run mode needs the rented Linux machine", r.stderr)
        r = self.run_sh("--variant", "T", "--condition", "swapped", "--subset-of", ids, *base, *self.audio_args())
        self.assertIn("run mode needs the rented Linux machine", r.stderr)

    def test_probe_before_the_client(self):
        i_probe = self.SRC.index('stope_probe.py" --config "$CONFIG" --variant "$VARIANT"')
        self.assertLess(self.SRC.index('grep -q "\\[stope server\\] installed"'), i_probe)
        self.assertLess(i_probe, self.SRC.index("# ---- client"))
        self.assertIn('|| die "check (v) refused: no episode is run', self.SRC)
        self.assertIn('CONDITION="${CONDITION_ARG:-$(yq "$CONFIG" variants condition)}"', self.SRC)
        self.assertIn('"STOPE_CONDITION=$CONDITION"', self.SRC)

    def test_probe_line_parses(self):
        import shlex
        line = self.SRC[self.SRC.index('"$PY" "$SRC_DIR/stope_probe.py"'):self.SRC.index("2>&1 | tee", self.SRC.index("stope_probe.py"))]
        argv = shlex.split(line.replace("\\\n", " "))
        sub = {"$SRC_DIR/stope_probe.py": "p", "$CONFIG": str(FS1_PATH), "$VARIANT": "T", "$VDIR": "v", "$SHOST": "127.0.0.1",
               "$SPORT": "8000", "$VDIR/instruction_probe.json": "o.json"}
        argv = [sub.get(t, t) for t in argv]
        a = SP.build_parser().parse_args(argv[2:])
        self.assertEqual((a.variant, a.port, a.host), ("T", 8000, "127.0.0.1"))


def report_root(variants, bad_query=False):
    run = Path(tempfile.mkdtemp())
    ids = [f"id{i}" for i in range(3)]
    (run / "ids.txt").write_text("".join(i + "\n" for i in ids), encoding="utf-8")
    for v in variants:
        d = run / "runs" / v
        (d / "gn0" / "log").mkdir(parents=True)
        (d / "rung1_episodes.jsonl").write_text("".join(json.dumps({"id": i, "wall_s": 1.0}) + "\n" for i in ids),
                                                encoding="utf-8")
        if v == "R":
            continue
        cq, sq = [], []
        for i in ids:
            c = {"episode_id": i, "query_index": 0, "tokens_sha256": "a", "frame_index": 5, "frame_is_step": True,
                 "frames_match": True, "feats_sha256": "f", "t_window_s": 0.1, "t_encode_call_s": 0.1,
                 "t_request_s": 0.1, "t_ref_s": 0.1}
            s = {"session_id": i, "query_index": 0, "sha_sent": "a", "sha_received": "a", "consumed": True,
                 "frame_index": 5, "feats_sha_sent": "f", "feats_sha_received": "f"}
            if bad_query and i == ids[0]:
                s["consumed"] = False
            cq.append(c)
            sq.append(s)
        (d / "stope_client_queries.jsonl").write_text("".join(json.dumps(r) + "\n" for r in cq), encoding="utf-8")
        (d / "stope_server_queries.jsonl").write_text("".join(json.dumps(r) + "\n" for r in sq), encoding="utf-8")
    return run


class ReportPlumbing(unittest.TestCase):
    def report(self, run):
        out = subprocess.run([sys.executable, str(HERE / "stope_analyze.py"), "--config", str(FS1_PATH), "report",
                              "--run", str(run)], cwd=HERE, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        return out.stdout, json.loads((run / "summary.json").read_text(encoding="utf-8"))

    def test_t_root_clean_passes(self):
        text, s = self.report(report_root(["T"]))
        self.assertIn("[plumbing] pass", text)
        self.assertEqual(s["plumbing_variants"], ["T"])
        self.assertTrue(s["plumbing_pass"])

    def test_recheck_root_clean_passes(self):
        text, s = self.report(report_root(["R", "Z0"]))
        self.assertIn("[plumbing] pass", text)
        self.assertEqual(s["plumbing_variants"], ["Z0"])

    def test_t_root_with_a_problem_fails(self):
        text, s = self.report(report_root(["T"], bad_query=True))
        self.assertIn("[plumbing] FAIL", text)
        self.assertFalse(s["plumbing_pass"])

    def test_root_without_audio_variant_fails(self):
        text, s = self.report(report_root(["R"]))
        self.assertIn("[plumbing] FAIL", text)
        self.assertEqual(s["plumbing_variants"], [])


STUB_RUN = "\n".join([
    "while [ $# -gt 0 ]; do case $1 in --run-root) RR=$2; shift 2;; *) shift;; esac; done",
    "mkdir -p $RR/runs/T",
    "case $STUB_PROBE in pass) echo '{\"passed\": true}' > $RR/runs/T/instruction_probe.json;;",
    "  refused) echo '{\"passed\": false}' > $RR/runs/T/instruction_probe.json;; esac",
    "exit $STUB_RC",
    ""])

STUBS = "\n".join([
    "set -eEuo pipefail",
    "trap 'echo TRAPPED' ERR",
    "step() { echo \"STEP $*\"; }",
    "fail() { echo \"MARKER $1: $2\"; exit 1; }",
    "cact() { :; }; cdeact() { :; }",
    "python() { :; }",
    ""])


def sheet_t_loop():
    text = (EXP / "RUN-eval-fs1.md").read_text(encoding="utf-8")
    body = text.split("cat > /workspace/evalfs1/run.sh <<'EOF'\n", 1)[1].split("\n    EOF\n", 1)[0]
    lines = [x[4:] for x in body.splitlines()]
    start = lines.index("for C in intact swapped off; do")
    end = lines.index("done", start)
    return "\n".join(lines[start:end + 1]) + "\n"


class SheetCheckV(unittest.TestCase):
    def run_loop(self, rc, probe):
        work = Path(tempfile.mkdtemp())
        (work / "stope_run.sh").write_text(STUB_RUN, encoding="utf-8")
        run = work / "out"
        for c in ("intact", "swapped", "off"):
            (run / c).mkdir(parents=True)
        script = STUBS + f"R={run}; COMMIT=c; CFG=cfg; AUD=\n" + sheet_t_loop()
        return subprocess.run(["bash", "-c", script], cwd=work, capture_output=True, text=True,
                              env={"PATH": "/usr/bin:/bin:/opt/homebrew/bin", "STUB_RC": str(rc), "STUB_PROBE": probe})

    def test_no_probe_file_is_run_failed_with_the_exit_code(self):
        out = self.run_loop(3, "none")
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("MARKER RUN_FAILED: pass T intact: stope_run.sh exited 3 before check (v)", out.stdout)
        self.assertNotIn("MARKER CHECK_V_REFUSED", out.stdout)

    def test_refused_probe_is_check_v_refused(self):
        out = self.run_loop(5, "refused")
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("MARKER CHECK_V_REFUSED: CHECK (v) REFUSED in intact", out.stdout)

    def test_passed_probe_runs_every_condition(self):
        out = self.run_loop(0, "pass")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertNotIn("MARKER", out.stdout)
        for c in ("intact", "swapped", "off"):
            self.assertIn(f"STEP pass T {c} ended with exit 0", out.stdout)

    def test_crashed_client_after_a_passed_probe_goes_on(self):
        out = self.run_loop(1, "pass")
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("STEP pass T off ended with exit 1", out.stdout)
        self.assertNotIn("TRAPPED", out.stdout)

    def test_no_line_of_run_sh_turns_errexit_off(self):
        text = (EXP / "RUN-eval-fs1.md").read_text(encoding="utf-8")
        body = text.split("cat > /workspace/evalfs1/run.sh <<'EOF'\n", 1)[1].split("\n    EOF\n", 1)[0]
        self.assertNotIn("set +e", body)
        self.assertEqual(body.count("|| rc=$?"), 6)


class NoComments(unittest.TestCase):
    def test_new_files_have_no_comments(self):
        for name in ("stope_instruction.py", "stope_probe.py", "test_eval_fs1.py", "evalfs1_dryrun.py"):
            text = (HERE / name).read_text(encoding="utf-8")
            self.assertNotIn('"' * 3, text, name)
            self.assertNotIn("'" * 3, text, name)
            self.assertEqual([x for x in text.splitlines() if x.strip().startswith("#")], [], name)
        self.assertEqual([x for x in FS1_PATH.read_text(encoding="utf-8").splitlines() if "#" in x], [])


if __name__ == "__main__":
    unittest.main()
