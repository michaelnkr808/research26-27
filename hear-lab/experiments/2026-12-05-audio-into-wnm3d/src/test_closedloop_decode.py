"""Mac tests: variant T's server decodes with the statistics of the training run whose weights it loaded (CODE.md
"Closed-loop decoding of trained weights (audit 2026-12-20)"). Run from src/:
    /opt/homebrew/bin/python3.11 -m unittest test_closedloop_decode
Made-up release modules restate WNM-3D 7fe2d5f's two checkpoint-metadata reads (inference_policy.py 94 to 98,
wnm_3d_common.py 117 to 120), the q99 inverse (gammanav/vln/data/transform/state_action.py 32 to 35) and the server's
division by nav_action_scale (wnm_3d_server.py 277). The statistics are train-fs1's and the release's action.nav_delta
q01 and q99 (LOG 2026-12-20). ServedStatistics uses only stop E's server entry points (runtime_from_env, install), so it
runs unchanged on the code before the fix, where it fails.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

import test_eval_fs1 as E
import stope_server as SV

TRAINED = {"q01": [-0.40965691208839417, -0.5942389369010925, -0.8680955767631531],
           "q99": [0.6129789352416992, 0.5993204712867737, 0.8204044699668884]}
RELEASE = {"q01": [-0.6557483077049255, -0.8707880973815918, -1.104737639427185],
           "q99": [1.4973504543304443, 0.861659824848175, 1.2756091356277466]}
NAV_SCALE = 4.0
TAG = "interiorgs"
POLICY = "gammanav.vln.model.wnm_3d.inference_policy"
TRANSFORM = "gammanav.vln.model.wnm_3d.transform.wnm_3d_cotrain"
COMMON = "wnm_3d_common"
OTHERS = ("gammanav.vln.model.wnm_3d.model", "openpi_client.msgpack_numpy")
Z = np.array([[-1.0, -1.0, -1.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.3, -0.2, 0.9]])

POLICY_SRC = '''import json
from pathlib import Path

import numpy as np

import test_eval_fs1 as E
from gammanav.vln.model.wnm_3d.transform.wnm_3d_cotrain import WNM3DTransform


class WNM3DInferencePolicy:
    def __init__(self, model_path, tag="interiorgs"):
        exp_cfg_dir = Path(model_path) / "experiment_cfg"
        with (exp_cfg_dir / "metadata.json").open("r", encoding="utf-8") as file:
            all_metadata = json.load(file)
        st = all_metadata[tag]["statistics"]["action"]["nav_delta"]
        self.q01, self.q99 = np.asarray(st["q01"], float), np.asarray(st["q99"], float)
        self.eval_transform = E.StubComposed(transforms=[E.StubVideo(), WNM3DTransform(
            default_instruction="Perform the default behavior.")])
        self.eval_transform.eval()

    def unapply(self, normalized_action):
        return (np.asarray(normalized_action, float) + 1) / 2 * (self.q99 - self.q01) + self.q01
'''

COMMON_SRC = '''import json
from pathlib import Path


def load_checkpoint_metadata(model_path, tag):
    metadata_path = Path(model_path) / "experiment_cfg" / "metadata.json"
    with metadata_path.open("r", encoding="utf-8") as file:
        all_metadata = json.load(file)
    return all_metadata[tag]
'''


def q99_inverse(z, stats):
    q01, q99 = np.asarray(stats["q01"], float), np.asarray(stats["q99"], float)
    return (np.asarray(z, float) + 1) / 2 * (q99 - q01) + q01


def metadata(stats) -> dict:
    return {TAG: {"statistics": {"state": {"nav_pose": {"q01": [-1.0] * 3, "q99": [1.0] * 3}},
                                 "action": {"nav_delta": dict(stats)}},
                  "modalities": {"video": {"rgb": {"resolution": [480, 360], "channels": 3}}},
                  "embodiment_tag": TAG}}


def conf(sentence: str, switch: bool, tokenizer: str, nav_scale: float = NAV_SCALE, crop: float = 0.95) -> dict:
    return {"model": {"_target_": "gammanav.vln.model.wnm_3d.model.WNM3DModel"}, "eval_bf16": True,
            "save_lora_only": False, "train_dataset": {"dataset_kwargs": {"nav_action_scale": nav_scale}},
            "transforms": {TAG: {"_target_": "gammanav.vln.data.transform.ComposedModalityTransform", "transforms": [
                {"_target_": "gammanav.vln.data.transform.VideoCrop", "apply_to": ["video.rgb"], "scale": crop},
                {"_target_": "gammanav.vln.data.transform.StateActionTransform", "apply_to": ["action.nav_delta"],
                 "normalization_modes": {"action.nav_delta": "q99"}},
                {"_target_": TRANSFORM + ".WNM3DTransform", "default_instruction": sentence,
                 "always_use_default_instruction": switch, "state_horizon": 4, "tokenizer_path": tokenizer}]}},
            "modality_configs": {TAG: {"action": {"delta_indices": [], "modality_keys": ["action.nav_delta"]}}}}


def model_config(vae: str = "/release/vae.pth", version: str = "4.51.3", horizon: int = 8) -> dict:
    return {"action_horizon": horizon, "transformers_version": version,
            "action_head_cfg": {"config": {"num_frames": 33, "target_video_height": 160, "target_video_width": 320,
                                           "vae_cfg": {"vae_pretrained_path": vae}}}}


def put(p: Path, text: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Folders:
    """A release folder (release statistics) and a training run's files (train-fs1's statistics)."""

    def __init__(self, release_conf: dict = None, release_model: dict = None, name: str = "wnm_3d_stage3_release"):
        self.root = Path(tempfile.mkdtemp())
        self.release = self.release_folder(name, release_conf, release_model)
        run = self.root / "train"
        self.files = {"metadata": put(run / "experiment_cfg" / "metadata.json", json.dumps(metadata(TRAINED))),
                      "conf": put(run / "experiment_cfg" / "conf.yaml",
                                  yaml.safe_dump(conf("Go to the sound.", True, "/workspace/WNM-3D/checkpoints/umt5-xxl"))),
                      "model_config": put(run / "config.json",
                                          json.dumps(model_config("/workspace/vae.pth", "4.52.0")))}

    def release_folder(self, name, release_conf=None, release_model=None) -> Path:
        d = self.root / name
        put(d / "experiment_cfg" / "metadata.json", json.dumps(metadata(RELEASE)))
        put(d / "experiment_cfg" / "conf.yaml",
            yaml.safe_dump(release_conf or conf("Perform the default behavior.", False, "checkpoints/umt5-xxl")))
        put(d / "config.json", json.dumps(release_model or model_config()))
        return d

    def entries(self) -> dict:
        return {k: {"file": str(p), "sha256": sha(p)} for k, p in self.files.items()}


def config_with(entries: dict, keep_only_weights: bool = False) -> Path:
    c = copy.deepcopy(E.FS1)
    c["server"]["stopa_config"] = str(E.EXP / E.FS1["server"]["stopa_config"])
    if keep_only_weights:
        c["server"]["trained_weights"] = {k: c["server"]["trained_weights"][k] for k in ("file", "sha256")}
    c["server"]["trained_weights"].update(entries)
    return E.confirmed_copy(c)


def runtime(entries: dict, variant: str = "T", keep_only_weights: bool = False):
    env = {"STOPE_CONFIG": str(config_with(entries, keep_only_weights)), "STOPE_VARIANT": variant,
           "STOPE_RUN_DIR": tempfile.mkdtemp()}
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


class Imported:
    """The made-up WNM-3D modules on a temporary path, imported through stop E's server hook (SV.install)."""

    def __init__(self, rt):
        self.rt = rt
        self.d = Path(tempfile.mkdtemp())
        pkg = self.d / "gammanav" / "vln" / "model" / "wnm_3d"
        for p in (self.d / "gammanav", self.d / "gammanav/vln", self.d / "gammanav/vln/model", pkg, pkg / "transform"):
            put(p / "__init__.py", "")
        put(pkg / "transform" / "wnm_3d_cotrain.py", "import test_eval_fs1 as E\nWNM3DTransform = E.transform_class()\n")
        put(pkg / "inference_policy.py", POLICY_SRC)
        put(self.d / "wnm_3d_common.py", COMMON_SRC)
        self.finder = None

    def __enter__(self):
        already = [m for m in (POLICY, TRANSFORM, COMMON) + OTHERS if m in sys.modules]
        if already:
            raise AssertionError(f"imported before the test: {already}")
        sys.path.insert(0, str(self.d))
        try:
            self.finder = SV.install(self.rt)
        except BaseException:
            sys.path.remove(str(self.d))
            raise
        return importlib.import_module(POLICY), importlib.import_module(COMMON)

    def __exit__(self, *exc):
        if self.finder in sys.meta_path:
            sys.meta_path.remove(self.finder)
        sys.path.remove(str(self.d))
        for m in [m for m in sys.modules if m in (COMMON, "gammanav") or m.startswith("gammanav.")]:
            del sys.modules[m]
        return False


class ServedStatistics(unittest.TestCase):
    def test_t_decodes_with_the_training_runs_statistics(self):
        f = Folders()
        rt = runtime(f.entries())
        with Imported(rt) as (pm, cm):
            policy = pm.WNM3DInferencePolicy(str(f.release))
            served = cm.load_checkpoint_metadata(f.release, TAG)
        rt.close()
        want = q99_inverse(Z, TRAINED) / NAV_SCALE
        self.assertFalse(np.allclose(q99_inverse(Z, RELEASE) / NAV_SCALE, want))
        np.testing.assert_allclose(policy.unapply(Z) / NAV_SCALE, want, rtol=0, atol=1e-12,
                                   err_msg="the server un-normalises with statistics other than the training run's")
        self.assertEqual(served["statistics"]["action"]["nav_delta"], TRAINED,
                         "wnm_3d_common read statistics other than the training run's")


class CheckpointFiles(unittest.TestCase):
    def test_report_and_the_forward_gate(self):
        import stope_ckpt as CK
        f = Folders()
        rt = runtime(f.entries())
        self.assertEqual(set(rt.ckpt), set(CK.KINDS))
        with Imported(rt) as (pm, cm):
            pm.WNM3DInferencePolicy(str(f.release))
            with self.assertRaises(RuntimeError):
                rt.forward(None, None, None, {})
            cm.load_checkpoint_metadata(f.release, TAG)
            self.assertTrue(rt.swap.complete())
        rep = json.loads((rt.out / CK.REPORT_NAME).read_text(encoding="utf-8"))
        rt.close()
        self.assertEqual([r["reader"] for r in rep["reads"]], [POLICY, COMMON])
        rel_sha = sha(f.release / "experiment_cfg" / "metadata.json")
        self.assertTrue(all(r["release_sha256"] == rel_sha and r["served_sha256"] == sha(f.files["metadata"])
                            for r in rep["reads"]))
        self.assertTrue(rep["complete"] and rep["comparison"]["passed"])
        self.assertEqual(rep["served_action_stats"], TRAINED)
        self.assertEqual(sorted(r["key"] for r in rep["comparison"]["ignored"]),
                         ["action_head_cfg.config.vae_cfg.vae_pretrained_path",
                          "transformers_version",
                          "transforms.transforms.2.always_use_default_instruction",
                          "transforms.transforms.2.default_instruction",
                          "transforms.transforms.2.tokenizer_path"])

    def test_a_trained_file_with_another_sha256_is_refused(self):
        f = Folders()
        for kind in ("metadata", "conf", "model_config"):
            e = f.entries()
            e[kind]["sha256"] = "0" * 64
            rt = runtime(e)
            with self.assertRaises(RuntimeError, msg=kind):
                SV.install(rt)
            rt.close()

    def test_t_without_the_trained_files_is_refused(self):
        f = Folders()
        with self.assertRaises(RuntimeError):
            runtime({}, keep_only_weights=True)
        for kind in ("metadata", "conf", "model_config"):
            e = f.entries()
            del e[kind]
            with self.assertRaises(RuntimeError, msg=kind):
                runtime(e, keep_only_weights=True)
        rt = runtime(f.entries(), variant="Z0")
        self.assertIsNone(rt.ckpt)
        f2 = SV.install(rt)
        sys.meta_path.remove(f2)
        self.assertEqual(set(f2.targets), set(OTHERS))
        rt.close()
        with self.assertRaises(ValueError):
            SV.Runtime(E.T.cfg_small(), "Z0", tempfile.mkdtemp(), ckpt=f.entries())

    def test_a_release_folder_that_builds_differently_is_refused(self):
        import stope_ckpt as CK
        base = conf("Perform the default behavior.", False, "checkpoints/umt5-xxl")
        cases = {"nav_action_scale": conf("Perform the default behavior.", False, "x", nav_scale=1.0),
                 "transforms.transforms.0.scale": conf("Perform the default behavior.", False, "x", crop=1.0),
                 "eval_bf16": dict(base, eval_bf16=False)}
        no_scale = copy.deepcopy(base)
        del no_scale["train_dataset"]
        cases["nav_action_scale "] = no_scale
        for key, rc in cases.items():
            f = Folders(release_conf=rc)
            rt = runtime(f.entries())
            with Imported(rt) as (pm, cm):
                with self.assertRaises(RuntimeError, msg=key):
                    pm.WNM3DInferencePolicy(str(f.release))
            rep = json.loads((rt.out / CK.REPORT_NAME).read_text(encoding="utf-8"))
            rt.close()
            self.assertIn(key.strip(), [r["key"] for r in rep["comparison"]["differs"]])
            self.assertEqual(rep["reads"], [])
        f = Folders(release_model=model_config(horizon=16))
        rt = runtime(f.entries())
        with Imported(rt) as (pm, cm):
            with self.assertRaises(RuntimeError):
                cm.load_checkpoint_metadata(f.release, TAG)
        rt.close()

    def test_one_release_folder_and_other_files_pass_through(self):
        import stope_ckpt as CK
        f = Folders()
        other = f.release_folder("another_release")
        rt = runtime(f.entries())
        with Imported(rt) as (pm, cm):
            pm.WNM3DInferencePolicy(str(f.release))
            with self.assertRaises(RuntimeError):
                cm.load_checkpoint_metadata(other, TAG)
            plain = put(f.root / "x" / "other.json", json.dumps({"a": 1}))
            with plain.open("r", encoding="utf-8") as fh:
                self.assertEqual(cm.json.load(fh), {"a": 1})
            self.assertIsInstance(cm.json, CK.JsonShim)
            self.assertEqual(cm.json.dumps([1]), "[1]")
        rt.close()

    def test_compare_command(self):
        import stope_ckpt as CK
        f = Folders()
        cfg = config_with(f.entries())
        out = f.root / "cmp" / "compare.json"
        self.assertEqual(CK.main(["compare", "--config", str(cfg), "--model-path", str(f.release), "--out", str(out)]), 0)
        rep = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(sorted(r["key"] for r in rep["metadata_differs"]),
                         [f"statistics.action.nav_delta.{q}.{i}" for q in ("q01", "q99") for i in range(3)])
        g = Folders(release_conf=conf("Perform the default behavior.", False, "x", nav_scale=1.0))
        self.assertEqual(CK.main(["compare", "--config", str(config_with(g.entries())), "--model-path", str(g.release),
                                  "--out", str(out)]), CK.EXIT_DIFFERS)


@unittest.skipUnless((E.MAIN_EXP / "results/train-fs1/runs/train/experiment_cfg/metadata.json").exists(),
                     "main checkout only")
class TrainFs1Files(unittest.TestCase):
    def test_pinned_files_and_their_statistics(self):
        import stope_ckpt as CK
        files = CK.trained_files(E.FS1["server"]["trained_weights"], E.MAIN_EXP)
        raw = {k: CK.read_pinned(files[k]) for k in CK.KINDS}
        md = json.loads(raw["metadata"])
        norm = json.loads((E.MAIN_EXP / "results/train-fs1/runs/train/action_normalization.json").read_text())
        self.assertEqual(CK.action_stats(md), {"q01": norm["q01"], "q99": norm["q99"]})
        self.assertEqual(CK.action_stats(md), TRAINED)
        tconf = CK.load_conf_text(raw["conf"].decode("utf-8"))
        self.assertEqual(CK.dig(tconf, CK.NAV_SCALE_PATH), norm["nav_action_scale"])
        self.assertEqual(json.loads(raw["model_config"])["action_horizon"], norm["action_horizon_per_chunk"])
        self.assertTrue(CK.compare(tconf, tconf, json.loads(raw["model_config"]), json.loads(raw["model_config"]))["passed"])


if __name__ == "__main__":
    unittest.main()
