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
import math
import os
import subprocess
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
TOKENIZER = "/workspace/WNM-3D/checkpoints/umt5-xxl"
VAE = "/workspace/WNM-3D/checkpoints/Wan2.2-TI2V-5B/Wan2.2_VAE.pth"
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


def conf(sentence: str = "Go to the sound.", switch: bool = True, tokenizer: str = TOKENIZER,
         nav_scale: float = NAV_SCALE, crop: float = 0.95, released: bool = False, extra: dict = None) -> dict:
    """released: the values a release run would hold in the fields the inference path does not read (stope_ckpt
    NOT_READ and every key outside conf_view)."""
    c = {"model": {"_target_": "gammanav.vln.model.wnm_3d.model.WNM3DModel"}, "eval_bf16": True,
         "save_lora_only": False, "output_dir": "/release/out" if released else "/workspace/tr/out",
         "learning_rate": 5e-5 if released else 1e-4,
         "train_dataset": {"dataset_kwargs": {"nav_action_scale": nav_scale, "nav_smooth_window": 5 if released else 7},
                           "mixture_spec": [{"dataset_path": {TAG: ["/release/data" if released else "data/x"]}}]},
         "transforms": {TAG: {"_target_": "gammanav.vln.data.transform.ComposedModalityTransform", "transforms": [
             {"_target_": "gammanav.vln.data.transform.VideoCrop", "apply_to": ["video.rgb"], "scale": crop,
              "mode": "center" if released else "random"},
             {"_target_": "gammanav.vln.data.transform.VideoColorJitter", "apply_to": ["video.rgb"],
              "brightness": 0.1 if released else 0.3, "contrast": 0.4, "saturation": 0.5, "hue": 0.08},
             {"_target_": "gammanav.vln.data.transform.StateActionTransform", "apply_to": ["action.nav_delta"],
              "normalization_modes": {"action.nav_delta": "q99"}},
             {"_target_": TRANSFORM + ".WNM3DTransform", "default_instruction": sentence,
              "always_use_default_instruction": switch, "state_horizon": 2 if released else 4,
              "action_horizon": 16 if released else 8, "max_action_dim": 64 if released else 32,
              "language_dropout_prob": 0.2 if released else 0.0, "max_state_dim": 64, "tokenizer_path": tokenizer}]}},
         "modality_configs": {TAG: {m: {"delta_indices": [1] if released else [], "modality_keys": [k]}
                                    for m, k in (("video", "video.rgb"), ("state", "state.nav_pose"),
                                                 ("action", "action.nav_delta"),
                                                 ("language", "annotation.language.language_instruction"))}}}
    c.update(extra or {})
    return c


def release_conf(**k) -> dict:
    return conf("Perform the default behavior.", False, released=True, **k)


def model_config(vae: str = VAE, version: str = "4.51.3", horizon: int = 8) -> dict:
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
                      "conf": put(run / "experiment_cfg" / "conf.yaml", yaml.safe_dump(conf())),
                      "model_config": put(run / "config.json", json.dumps(model_config(version="4.52.0")))}

    def release_folder(self, name, release_conf=None, release_model=None) -> Path:
        d = self.root / name
        put(d / "experiment_cfg" / "metadata.json", json.dumps(metadata(RELEASE)))
        put(d / "experiment_cfg" / "conf.yaml", yaml.safe_dump(release_conf or globals()["release_conf"]()))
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
    def both_ways(self, release_conf=None, release_model=None, accepted=None):
        """The server's check (through the hook) and the compare command on the same folders: the same verdict and
        the same differing keys."""
        import stope_ckpt as CK
        f = Folders(release_conf=release_conf, release_model=release_model)
        e = f.entries()
        if accepted is not None:
            e["accepted_paths"] = accepted
        rt = runtime(e)
        refused = False
        with Imported(rt) as (pm, cm):
            try:
                pm.WNM3DInferencePolicy(str(f.release))
            except RuntimeError:
                refused = True
        server = json.loads((rt.out / CK.REPORT_NAME).read_text(encoding="utf-8"))["comparison"]
        rt.close()
        out = f.root / "cmp" / "compare.json"
        rc = CK.main(["compare", "--config", str(config_with(e)), "--model-path", str(f.release), "--out", str(out)])
        cli = json.loads(out.read_text(encoding="utf-8"))

        def keys(r):
            return sorted((x["file"], x["key"]) for x in r["differs"])

        self.assertEqual(keys(server), keys(cli))
        self.assertEqual(refused, rc == CK.EXIT_DIFFERS)
        self.assertEqual(refused, not server["passed"])
        self.assertIn(rc, (0, CK.EXIT_DIFFERS))
        return refused, server

    def test_report_and_the_forward_gate(self):
        import stope_ckpt as CK
        f = Folders()
        rt = runtime(f.entries())
        self.assertEqual(set(rt.ckpt), set(CK.KINDS) | {"accepted_paths"})
        self.assertEqual(rt.ckpt["accepted_paths"], E.FS1["server"]["trained_weights"]["accepted_paths"])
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
        self.assertEqual([r["key"] for r in rep["comparison"]["ignored"]], ["transformers_version"])
        self.assertEqual(sorted((r["key"], r["status"]) for r in rep["comparison"]["asset_paths"]),
                         [("action_head_cfg.config.vae_cfg.vae_pretrained_path", "equal"),
                          ("transforms.3.tokenizer_path", "equal")])

    def hooked_server(self, body: str):
        """The server hook's own sitecustomize in a fresh Python, on the made-up release modules; body runs after both
        metadata reads. Returns the finished process and the report as left on disk."""
        import stope_ckpt as CK
        f = Folders()
        out = Path(tempfile.mkdtemp())
        src = Path(SV.__file__).resolve().parent
        env = {k: v for k, v in os.environ.items() if k not in ("STOPE_HOOKED_PID", "WORLD_SIZE")}
        env.update(LOCAL_RANK="0", STOPE_CONFIG=str(config_with(f.entries())), STOPE_VARIANT="T", STOPE_RUN_DIR=str(out),
                   PYTHONPATH=os.pathsep.join(map(str, (src / "stope_server_hook", Imported(None).d, src))))
        code = (f"import importlib, json, os, subprocess, sys\np = importlib.import_module({POLICY!r})\n"
                f"p.WNM3DInferencePolicy({str(f.release)!r})\n"
                f"importlib.import_module({COMMON!r}).load_checkpoint_metadata({str(f.release)!r}, {TAG!r})\n" + body)
        r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
        return r, json.loads((out / CK.REPORT_NAME).read_text(encoding="utf-8"))

    def test_a_python_started_by_the_server_leaves_the_report(self):
        child = "subprocess.run([sys.executable, '-c', 'pass'], check=True, stderr=subprocess.DEVNULL)\n"
        for name, body in {"no child": "", "child": child}.items():
            r, rep = self.hooked_server(body)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("[stope server] hook armed", r.stderr)
            self.assertEqual([x["reader"] for x in rep["reads"]], [POLICY, COMMON], name)
            self.assertTrue(rep["complete"] and rep["comparison"]["passed"], name)

    def test_the_child_is_not_hooked_and_says_so(self):
        r, _ = self.hooked_server("subprocess.run([sys.executable, '-c', 'pass'], check=True)\n")
        self.assertEqual(r.stderr.count("[stope server] hook armed"), 1, r.stderr)
        self.assertEqual(r.stderr.count(": not hooked"), 1, r.stderr)

    def test_fields_the_inference_path_does_not_read_do_not_refuse(self):
        refused, server = self.both_ways()
        self.assertFalse(refused)
        listed = {r["key"]: r["why"] for r in server["not_compared"]["release"]}
        for k in ("transforms.interiorgs.transforms.0.mode", "transforms.interiorgs.transforms.1.brightness",
                  "transforms.interiorgs.transforms.3.language_dropout_prob",
                  "transforms.interiorgs.transforms.3.state_horizon", "transforms.interiorgs.transforms.3.action_horizon",
                  "transforms.interiorgs.transforms.3.max_action_dim",
                  "transforms.interiorgs.transforms.3.default_instruction", "output_dir",
                  "train_dataset.mixture_spec.0.dataset_path.interiorgs.0"):
            self.assertIn(k, listed)
        self.assertIn("wnm_3d_common.py 144-156", listed["transforms.interiorgs.transforms.3.state_horizon"])
        self.assertTrue(all(r["read_at"] for r in server["asset_paths"]))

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
        no_scale = release_conf()
        del no_scale["train_dataset"]
        fewer = release_conf()
        del fewer["transforms"][TAG]["transforms"][2]
        other_key = release_conf()
        other_key["modality_configs"][TAG]["action"]["modality_keys"] = ["action.other"]
        cases = {"nav_action_scale": release_conf(nav_scale=1.0), "transforms.0.scale": release_conf(crop=1.0),
                 "eval_bf16": release_conf(extra={"eval_bf16": False}), "nav_action_scale ": no_scale,
                 "transforms.2._target_": fewer, "modality_configs.action.modality_keys": other_key}
        for key, rc in cases.items():
            refused, server = self.both_ways(release_conf=rc)
            self.assertTrue(refused, key)
            self.assertIn(key.strip(), [r["key"] for r in server["differs"]])
        refused, server = self.both_ways(release_model=model_config(horizon=16))
        self.assertTrue(refused)
        self.assertEqual([r["key"] for r in server["differs"]], ["action_horizon"])
        f = Folders(release_model=model_config(horizon=16))
        rt = runtime(f.entries())
        with Imported(rt) as (pm, cm):
            with self.assertRaises(RuntimeError):
                cm.load_checkpoint_metadata(f.release, TAG)
        rt.close()

    def test_asset_paths_are_refused_unless_the_config_accepts_the_pair(self):
        tok = {"file": "conf", "key": "transforms.3.tokenizer_path", "release": "/release/umt5-xxl", "trained": TOKENIZER}
        refused, server = self.both_ways(release_conf=release_conf(tokenizer="/release/umt5-xxl"))
        self.assertTrue(refused)
        self.assertIn("accepted_paths", server["differs"][0]["why"])
        self.assertIn(("transforms.3.tokenizer_path", "differs"),
                      [(r["key"], r["status"]) for r in server["asset_paths"]])
        refused, server = self.both_ways(release_conf=release_conf(tokenizer="/release/umt5-xxl"), accepted=[tok])
        self.assertFalse(refused)
        self.assertIn(("transforms.3.tokenizer_path", "accepted"),
                      [(r["key"], r["status"]) for r in server["asset_paths"]])
        refused, _ = self.both_ways(release_conf=release_conf(tokenizer="/elsewhere/umt5-xxl"), accepted=[tok])
        self.assertTrue(refused)
        vae_key = "action_head_cfg.config.vae_cfg.vae_pretrained_path"
        refused, server = self.both_ways(release_model=model_config(vae="/release/vae.pth"))
        self.assertTrue(refused)
        self.assertEqual([r["key"] for r in server["differs"]], [vae_key])
        refused, _ = self.both_ways(release_model=model_config(vae="/release/vae.pth"),
                                    accepted=[{"file": "model_config", "key": vae_key, "release": "/release/vae.pth",
                                               "trained": VAE}])
        self.assertFalse(refused)
        f = Folders()
        for bad in ([{"file": "conf", "key": "eval_bf16", "release": True, "trained": False}],
                    [{"file": "conf", "key": "transforms.3.tokenizer_path", "release": "a"}], {"a": 1}):
            e = f.entries()
            e["accepted_paths"] = bad
            with self.assertRaises(RuntimeError, msg=str(bad)):
                runtime(e)

    def test_placeholders_are_read_alike_and_refused_where_compared(self):
        import types
        import stope_ckpt as CK
        text = yaml.safe_dump(release_conf(nav_scale="${train_dataset.dataset_kwargs.scale}"))
        fake = types.ModuleType("omegaconf")
        old = sys.modules.get("omegaconf")
        sys.modules["omegaconf"] = fake
        try:
            with_fake = CK.load_conf_text(text)
        finally:
            if old is None:
                del sys.modules["omegaconf"]
            else:
                sys.modules["omegaconf"] = old
        self.assertEqual(with_fake, CK.load_conf_text(text))
        self.assertEqual(CK.dig(with_fake, CK.NAV_SCALE_PATH), "${train_dataset.dataset_kwargs.scale}")
        refused, server = self.both_ways(release_conf=release_conf(nav_scale="${train_dataset.dataset_kwargs.scale}"))
        self.assertTrue(refused)
        self.assertEqual([(r["key"], r["why"]) for r in server["differs"]],
                         [("nav_action_scale", "an unresolved ${...} placeholder")])
        refused, _ = self.both_ways(release_conf=release_conf(extra={"learning_rate": "${optim.lr}"}))
        self.assertFalse(refused)
        same = {"eval_bf16": "${flags.bf16}"}
        f = Folders(release_conf=release_conf(extra=same))
        put(f.files["conf"], yaml.safe_dump(conf(extra=same)))
        rt = runtime(f.entries())
        with Imported(rt) as (pm, cm):
            with self.assertRaises(RuntimeError):
                pm.WNM3DInferencePolicy(str(f.release))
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
        g = Folders(release_conf=release_conf(nav_scale=1.0))
        self.assertEqual(CK.main(["compare", "--config", str(config_with(g.entries())), "--model-path", str(g.release),
                                  "--out", str(out)]), CK.EXIT_DIFFERS)
        with self.assertRaises(Exception):
            CK.main(["compare", "--config", str(cfg), "--model-path", str(f.root / "missing"), "--out", str(out)])


def plumbing_block() -> str:
    text = (E.EXP / "RUN-eval-fs1.md").read_text(encoding="utf-8")
    body = text.split("cat > /workspace/evalfs1/run.sh <<'EOF'\n", 1)[1].split("\n    EOF\n", 1)[0]
    lines = [x[4:] for x in body.splitlines()]
    start = next(i for i, x in enumerate(lines) if x.startswith('step "PLUMBING (section 11)'))
    end = lines.index('step "PLUMBING PASSED"', start)
    return lines, start, end


PLUMBING_STUBS = '''python() {
  case "$1" in
    stope_ckpt.py) echo "COMPARE"; return $STUB_COMPARE ;;
    closedloop_plumbing.py) echo "READER"; [ -n "$STUB_READER" ] && echo "$STUB_READER"; return $STUB_READER_RC ;;
    *) return 0 ;;
  esac
}
'''


class UpstreamPins(unittest.TestCase):
    def test_setup_checks_every_pinned_file(self):
        import re
        text = (E.EXP / "RUN-eval-fs1.md").read_text(encoding="utf-8")
        sec = text.split("## 4. Setup", 1)[1].split("## 5.", 1)[0]
        listed = set(re.findall(r"((?:WNM-3D|GN0)/\S+\.(?:py|sh))", sec.split("sha256sum", 1)[1].split("> $R/env", 1)[0]))
        cfg_text = E.FS1_PATH.read_text(encoding="utf-8")
        want = dict(re.findall(r"^\s{4}(\S+\.(?:py|sh)): ([0-9a-f]{64})", cfg_text, re.M))
        self.assertEqual(want, E.FS1["upstream"]["files_sha256"])
        self.assertEqual(listed, set(want))
        self.assertIn(f"assert len(want) == {len(want)} and not bad", sec)
        self.assertIn("WNM-3D/scripts/inference/wnm_3d_common.py", want)


class SheetPlumbing(unittest.TestCase):
    def run_block(self, compare=0, reader="PLUMBING PASS", reader_rc=0, pass_rc=0):
        import subprocess
        lines, start, end = plumbing_block()
        work = Path(tempfile.mkdtemp())
        (work / "stope_run.sh").write_text("exit $STUB_RUN_RC\n", encoding="utf-8")
        r = work / "out"
        (r / "recheck").mkdir(parents=True)
        (r / "env").mkdir()
        (r / "recheck" / "ids.txt").write_text("a\nb\n", encoding="utf-8")
        (r / "plumbing").mkdir()
        script = (E.STUBS + PLUMBING_STUBS + f"R={r}; COMMIT=c; CFG=cfg; AUD=; NR=2; WNM=/w\n"
                  + "\n".join(lines[start:end + 1]) + "\necho BLOCK_END\n")
        return subprocess.run(["bash", "-c", script], cwd=work, capture_output=True, text=True,
                              env={"PATH": "/usr/bin:/bin:/opt/homebrew/bin", "STUB_COMPARE": str(compare),
                                   "STUB_READER": reader, "STUB_READER_RC": str(reader_rc),
                                   "STUB_RUN_RC": str(pass_rc)})

    def test_the_block_comes_after_the_recheck_and_before_any_t_pass(self):
        lines, start, end = plumbing_block()
        self.assertLess(end, lines.index("for C in intact swapped off; do"))
        self.assertTrue(any("RECHECK" in x for x in lines[:start]))
        self.assertFalse(any("--variant T" in x for x in lines[:start]))
        self.assertIn("WNM=/workspace/WNM-3D", "\n".join(lines[:start]))

    def test_pass(self):
        out = self.run_block()
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertNotIn("MARKER", out.stdout)
        self.assertIn("STEP PLUMBING PASSED", out.stdout)
        self.assertIn("BLOCK_END", out.stdout)

    def test_a_crashed_plumbing_pass_still_goes_to_the_reader(self):
        out = self.run_block(pass_rc=3, reader="PLUMBING FAIL: no first step", reader_rc=5)
        self.assertIn("STEP plumbing pass ended with exit 3", out.stdout)
        self.assertNotIn("TRAPPED", out.stdout)
        self.assertIn("MARKER PLUMBING_FAILED: PLUMBING FAILED: PLUMBING FAIL: no first step", out.stdout)

    def test_every_other_outcome_stops_before_the_t_passes(self):
        cases = {"differs": (dict(compare=9), "MARKER CHECKPOINT_DIFFERS"),
                 "compare crashed": (dict(compare=1), "MARKER CHECKPOINT_COMPARE_FAILED: the checkpoint comparison exited 1"),
                 "compare killed": (dict(compare=137), "MARKER CHECKPOINT_COMPARE_FAILED: the checkpoint comparison exited 137"),
                 "reader fail": (dict(reader="PLUMBING FAIL: left share 0.823 above 0.65", reader_rc=5),
                                 "MARKER PLUMBING_FAILED"),
                 "reader crashed": (dict(reader="", reader_rc=1), "MARKER PLUMBING_FAILED"),
                 "reader passed on another line": (dict(reader="PLUMBING PASS maybe", reader_rc=0), "MARKER PLUMBING_FAILED")}
        for name, (kw, marker) in cases.items():
            out = self.run_block(**kw)
            self.assertNotEqual(out.returncode, 0, name)
            self.assertIn(marker, out.stdout, name)
            self.assertNotIn("BLOCK_END", out.stdout, name)
            self.assertNotIn("STEP PLUMBING PASSED", out.stdout, name)
            if name.startswith("compare") or name == "differs":
                self.assertNotIn("READER", out.stdout, name)


class PlumbingReader(unittest.TestCase):
    SHA = "a" * 64

    def run_folder(self, step=0.14, left=(True, False), stops=("chunk_low_translation",), reads=None, passed=True,
                   n=4, drop=None, turn=0.1, jump=None):
        import closedloop_plumbing as P
        import stope_ckpt as CK
        import math
        d = Path(tempfile.mkdtemp())
        ids = [f"ep{i}" for i in range(n)]
        frames, ends = [], []
        for i, e in enumerate(ids):
            ang = 0.0
            for k in range(5):
                turn_left = left[(i + k) % len(left)]
                frames.append({"episode_id": e, "frame": k, "step_idx": k, "eye": [step * k, 0.0, 1.5],
                               "forward": [math.cos(ang), math.sin(ang), 0.0]})
                ang += turn if turn_left else -turn
            ends.append({"id": e, "stop": stops[i % len(stops)]})
        if jump is not None:
            frames[-1]["eye"][0] += jump
        if drop == "frames":
            frames = [r for r in frames if r["episode_id"] != ids[0]]
        if drop == "end":
            ends = ends[1:]
        reads = reads if reads is not None else [{"reader": r, "served_sha256": self.SHA} for r in CK.READERS]
        rep = {"complete": len(reads) == 2, "reads": reads, "comparison": {"passed": passed}}
        if drop != "report":
            (d / CK.REPORT_NAME).write_text(json.dumps(rep), encoding="utf-8")
        (d / "stope_client_frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in frames), encoding="utf-8")
        (d / "rung1_episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ends), encoding="utf-8")
        cfg = {"server": {"trained_weights": {"metadata": {"sha256": self.SHA}}}}
        return P.read(cfg, d, ids, {"left": P.TRAINED_LEFT_DEG, "right": P.TRAINED_RIGHT_DEG})

    def test_a_decoded_pass_passes(self):
        rep = self.run_folder()
        self.assertTrue(rep["passed"], rep["reasons"])
        self.assertAlmostEqual(rep["first_step_m_median"], 0.14)
        self.assertEqual(rep["left_share"], 0.5)
        self.assertEqual(rep["left_share_of_turns_above_1_deg"], 0.5)

    def test_the_left_share_is_reported_and_stops_nothing(self):
        rep = self.run_folder(left=(True,))
        self.assertTrue(rep["passed"], rep["reasons"])
        self.assertEqual(rep["left_share"], 1.0)

    def test_the_turn_limits_are_the_trained_ones_plus_the_margin(self):
        import closedloop_plumbing as P
        import math
        lim = {"left": math.degrees(TRAINED["q99"][2] / NAV_SCALE), "right": -math.degrees(TRAINED["q01"][2] / NAV_SCALE)}
        self.assertAlmostEqual(P.TRAINED_LEFT_DEG, lim["left"], places=6)
        self.assertAlmostEqual(P.TRAINED_RIGHT_DEG, lim["right"], places=6)
        for side, only in (("left", (True,)), ("right", (False,))):
            for over, ok in ((P.TURN_OVER_DEG - 0.05, True), (P.TURN_OVER_DEG + 0.05, False)):
                rep = self.run_folder(left=only, turn=math.radians(lim[side] + over))
                self.assertEqual(rep["passed"], ok, (side, over, rep["reasons"]))

    def test_the_limits_are_those_of_the_weights_under_test(self):
        import closedloop_plumbing as P
        f = Folders()
        cfg = {"server": {"trained_weights": f.entries()}}
        self.assertEqual(P.turn_limits(cfg, Path("/")), {"left": P.TRAINED_LEFT_DEG, "right": P.TRAINED_RIGHT_DEG})
        put(f.files["metadata"], json.dumps(metadata(dict(TRAINED, q99=[*TRAINED["q99"][:2], 0.4]))))
        with self.assertRaises(RuntimeError):
            P.turn_limits(cfg, Path("/"))
        self.assertAlmostEqual(P.turn_limits({"server": {"trained_weights": f.entries()}}, Path("/"))["left"], math.degrees(0.4 / NAV_SCALE))

    def test_each_rule_fails_alone(self):
        import stope_ckpt as CK
        cases = {"step": dict(step=0.352), "small step": dict(step=0.05), "one long step": dict(jump=0.12), "large turns": dict(turn=0.25),
                 "no self-stop": dict(stops=("distance_to_goal_unchanged",)),
                 "one reader": dict(reads=[{"reader": CK.READERS[0], "served_sha256": self.SHA}]),
                 "other metadata": dict(reads=[{"reader": r, "served_sha256": "b" * 64} for r in CK.READERS]),
                 "comparison": dict(passed=False), "no report": dict(drop="report"), "no frames": dict(drop="frames"),
                 "no outcome": dict(drop="end"), "no ids": dict(n=0)}
        for name, kw in cases.items():
            rep = self.run_folder(**kw)
            self.assertFalse(rep["passed"], name)
            self.assertTrue(rep["reasons"], name)

    def test_command_line(self):
        import closedloop_plumbing as P
        import io
        import contextlib
        f = Folders()
        cfg = config_with(f.entries())
        d = Path(tempfile.mkdtemp())
        (d / "ids.txt").write_text("x\n", encoding="utf-8")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = P.main(["--config", str(cfg), "--run", str(d / "missing"), "--ids", str(d / "ids.txt"),
                         "--out", str(d / "p.json")])
        self.assertEqual(rc, P.EXIT_FAIL)
        self.assertTrue(buf.getvalue().startswith("PLUMBING FAIL: "))
        self.assertFalse(json.loads((d / "p.json").read_text(encoding="utf-8"))["passed"])


class FixCheckRun(unittest.TestCase):
    def test_run_reads_the_pinned_files_beside_the_accepted_pairs(self):
        import closedloop_decode_fixcheck as FX
        import stope_ckpt as CK
        f = Folders()
        d = Path(tempfile.mkdtemp())
        pair = {"file": "conf", "key": "transforms.interiorgs.transforms.3.tokenizer_path",
                "release": "./checkpoints/umt5-xxl", "trained": TOKENIZER}
        cfg = put(d / "config.yaml", yaml.safe_dump({"server": {"trained_weights": dict(f.entries(), accepted_paths=[pair])}}))
        tn = put(d / "trained_norm.json", json.dumps(dict(TRAINED, nav_action_scale=NAV_SCALE)))
        rn = put(d / "release_norm.json", json.dumps(dict(RELEASE, nav_action_scale=NAV_SCALE)))
        chunk = [[0.14, 0.0, 0.02 * (-1) ** i] for i in range(8)]
        rows = [{"condition": "intact", "actions": chunk, "ref_actions": chunk},
                {"condition": "off", "actions": chunk, "ref_actions": chunk}]
        acts = put(d / "actions.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
        rep = FX.run(cfg, acts, tn, rn)
        self.assertEqual(rep["trained_files_sha256"], {k: f.entries()[k]["sha256"] for k in CK.KINDS})
        self.assertEqual(rep["rows"], {"all": 2, "intact": 1})
        self.assertTrue(rep["verdict"]["passed"], rep["verdict"])
        self.assertGreater(rep["release_decode"]["step_m_median"], rep["fixed_decode"]["step_m_median"])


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
        self.assertFalse([k for k, (v, _) in CK.conf_view(tconf).items() if CK.has_placeholder(v)])

    @unittest.skipUnless((E.MAIN_EXP / "results/wnm3d-release-5b8c08dd/experiment_cfg/conf.yaml").exists(),
                         "main checkout with the release's settings files only")
    def test_the_release_folder_passes_with_the_accepted_pairs(self):
        import stope_ckpt as CK
        rel = E.MAIN_EXP / "results/wnm3d-release-5b8c08dd"
        files = CK.trained_files(E.FS1["server"]["trained_weights"], E.MAIN_EXP)
        raw = {k: CK.read_pinned(files[k]) for k in CK.KINDS}
        rep = CK.compare(CK.load_conf_text((rel / "experiment_cfg/conf.yaml").read_text(encoding="utf-8")),
                         CK.load_conf_text(raw["conf"].decode("utf-8")),
                         json.loads((rel / "config.json").read_text(encoding="utf-8")), json.loads(raw["model_config"]),
                         files["accepted_paths"])
        self.assertTrue(rep["passed"], rep["differs"])
        self.assertEqual(len(rep["accepted"]), len(files["accepted_paths"]))
        self.assertEqual(rep["ignored"], [])
        self.assertTrue(all(p["release"].startswith("./checkpoints/")
                            and p["trained"].lstrip("/").replace("workspace/WNM-3D/", "", 1) == p["release"][2:]
                            for p in files["accepted_paths"]))

    def test_the_teacher_step_is_the_mac_checks(self):
        import closedloop_plumbing as P
        rep = json.loads((E.MAIN_EXP / "results/decode-fix-check-v1/decode_fix_check.json").read_text(encoding="utf-8"))
        found = [v for k, v in leaves_with_keys(rep) if k == "step_m_median" and v == P.TEACHER_STEP_M]
        self.assertTrue(found)


def leaves_with_keys(x):
    if isinstance(x, dict):
        for k, v in x.items():
            if isinstance(v, (dict, list)):
                yield from leaves_with_keys(v)
            else:
                yield k, v
    elif isinstance(x, list):
        for v in x:
            yield from leaves_with_keys(v)


if __name__ == "__main__":
    unittest.main()
