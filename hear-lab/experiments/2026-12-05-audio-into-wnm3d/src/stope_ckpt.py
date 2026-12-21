"""Variant T's checkpoint files in the WNM-3D server (CODE.md "Closed-loop decoding of trained weights (audit
2026-12-20)"). Ours.

WNM-3D 7fe2d5f reads the dataset metadata (the q99 statistics the actions are un-normalised with and the state is
normalised with, and the video metadata) from <model_path>/experiment_cfg/metadata.json in two places, both through
their module's json.load: WNM3DInferencePolicy.__init__ (gammanav/vln/model/wnm_3d/inference_policy.py 94 to 98) and
load_checkpoint_metadata (scripts/inference/wnm_3d_common.py 117 to 120). The server's --model-path is the release
folder, and variant T loads the trained weights over the release model, so without this module T decodes with the
release's statistics.

MetadataSwap replaces the json name of those two modules by a JsonShim whose load, for a file
<dir>/experiment_cfg/metadata.json, returns the training run's metadata.json (server.trained_weights.metadata in the
evaluation config, refused unless its sha256 matches) and reads every other file as before. At the first such read the
release folder's conf.yaml and config.json are compared with the training run's (server.trained_weights.conf and
.model_config) on what the server builds from them (conf_view, model_view); a difference is refused. Every read is
written to stope_server_checkpoint.json, and stope_server refuses the first forward until both modules have read.

Command line: compare --config <evaluation config> --model-path <release folder> --out <json> runs the comparison
alone (exit 9 on a difference) and lists how the two metadata files differ.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

TAG = "interiorgs"
READERS = ("gammanav.vln.model.wnm_3d.inference_policy", "wnm_3d_common")
KINDS = ("metadata", "conf", "model_config")
RELEASE_FILES = {"metadata": ("experiment_cfg", "metadata.json"), "conf": ("experiment_cfg", "conf.yaml"),
                 "model_config": ("config.json",)}
REPORT_NAME = "stope_server_checkpoint.json"
INSTRUCTION_KEYS = ("default_instruction", "always_use_default_instruction")
IGNORED_MODEL_KEYS = ("transformers_version", "torch_dtype")
NAV_SCALE_PATH = ("train_dataset", "dataset_kwargs", "nav_action_scale")
EXIT_DIFFERS = 9


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def trained_files(tw, base) -> dict:
    out = {}
    for k in KINDS:
        e = (tw or {}).get(k) if isinstance(tw, dict) else None
        e = e if isinstance(e, dict) else {}
        f, s = e.get("file"), e.get("sha256")
        if not isinstance(f, str) or not f or f == "pending" or not isinstance(s, str) or len(s) != 64:
            raise RuntimeError(f"variant T needs server.trained_weights.{k} with a file and its sha256, has {e!r}")
        out[k] = {"file": str(f if Path(f).is_absolute() else Path(base) / f), "sha256": s}
    return out


def read_pinned(entry: dict) -> bytes:
    b = Path(entry["file"]).read_bytes()
    got = sha256_bytes(b)
    if got != entry["sha256"]:
        raise RuntimeError(f"{entry['file']}: sha256 {got}, the evaluation config says {entry['sha256']}")
    return b


def load_conf_text(text: str) -> dict:
    try:
        from omegaconf import OmegaConf
    except ImportError:
        import yaml
        return yaml.safe_load(text)
    return OmegaConf.to_container(OmegaConf.create(text), resolve=True)


def leaves(x, prefix: str = "") -> dict:
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            out.update(leaves(v, f"{prefix}.{k}" if prefix else str(k)))
        return out or {prefix: {}}
    if isinstance(x, (list, tuple)):
        out = {}
        for i, v in enumerate(x):
            out.update(leaves(v, f"{prefix}.{i}" if prefix else str(i)))
        return out or {prefix: []}
    return {prefix: x}


def dig(d, path, default=None):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def conf_view(conf: dict, tag: str = TAG) -> dict:
    """What the server builds from conf.yaml: the model class (inference_policy.py 67 to 69), the LoRA switch (70),
    eval_bf16 (83), the eval transform (107 to 119), the modality configs (121 to 126) and nav_action_scale
    (wnm_3d_common.py 70 to 91), with the release's defaults where a key is absent."""
    mc = conf.get("modality_configs") or {}
    return leaves({"model._target_": dig(conf, ("model", "_target_")),
                   "save_lora_only": conf.get("save_lora_only", False),
                   "eval_bf16": conf.get("eval_bf16", False),
                   "nav_action_scale": dig(conf, NAV_SCALE_PATH, 1.0),
                   "transforms": dig(conf, ("transforms", tag)),
                   "modality_configs": mc.get(tag, mc) if isinstance(mc, dict) else mc})


def model_view(model_config: dict) -> dict:
    return leaves(model_config)


def ignored(kind: str, key: str) -> bool:
    last = key.rsplit(".", 1)[-1]
    if "path" in last:
        return True
    if kind == "conf":
        return last in INSTRUCTION_KEYS
    return key in IGNORED_MODEL_KEYS


def compare(release_conf: dict, trained_conf: dict, release_model: dict, trained_model: dict, tag: str = TAG) -> dict:
    """Leaf by leaf; file paths, the two instruction fields (set by stope_instruction for T) and config.json's
    transformers_version and torch_dtype are listed under ignored, every other difference fails."""
    differs, skipped = [], []
    for kind, a, b in (("conf", conf_view(release_conf, tag), conf_view(trained_conf, tag)),
                       ("model_config", model_view(release_model), model_view(trained_model))):
        for k in sorted(set(a) | set(b)):
            ra, tb = a.get(k, "<absent>"), b.get(k, "<absent>")
            if ra == tb:
                continue
            (skipped if ignored(kind, k) else differs).append({"file": kind, "key": k, "release": ra, "trained": tb})
    return {"passed": not differs, "differs": differs, "ignored": skipped}


def action_stats(metadata: dict, tag: str = TAG) -> dict:
    st = dig(metadata, (tag, "statistics", "action", "nav_delta")) or {}
    return {k: st.get(k) for k in ("q01", "q99")}


class MetadataSwap:
    def __init__(self, files: dict, out_dir, tag: str = TAG):
        self.files, self.tag = files, tag
        raw = {k: read_pinned(files[k]) for k in KINDS}
        self.metadata_text = raw["metadata"].decode("utf-8")
        if not isinstance(json.loads(self.metadata_text), dict) or tag not in json.loads(self.metadata_text):
            raise RuntimeError(f"{files['metadata']['file']}: no {tag!r} entry")
        self.trained_conf = load_conf_text(raw["conf"].decode("utf-8"))
        self.trained_model = json.loads(raw["model_config"].decode("utf-8"))
        self.out = Path(out_dir) / REPORT_NAME
        self.model_dir = None
        self.comparison = None
        self.reads = []
        self.write()

    def served(self) -> dict:
        return json.loads(self.metadata_text)

    def complete(self) -> bool:
        return {r["reader"] for r in self.reads} >= set(READERS)

    def require_complete(self) -> None:
        if not self.complete():
            raise RuntimeError(f"variant T: the checkpoint metadata was read by {sorted({r['reader'] for r in self.reads})},"
                               f" both of {list(READERS)} must read the training run's before the first forward")

    def write(self) -> None:
        self.out.parent.mkdir(parents=True, exist_ok=True)
        rep = {"trained_files": self.files, "model_dir": None if self.model_dir is None else str(self.model_dir),
               "comparison": self.comparison, "reads": self.reads, "complete": self.complete(),
               "served_action_stats": action_stats(self.served(), self.tag)}
        self.out.write_text(json.dumps(rep, indent=1, default=str) + "\n", encoding="utf-8")

    def check_model_dir(self, model_dir: Path) -> None:
        if self.model_dir is None:
            self.model_dir = model_dir
            rel = {k: model_dir.joinpath(*RELEASE_FILES[k]) for k in ("conf", "model_config")}
            self.comparison = compare(load_conf_text(rel["conf"].read_text(encoding="utf-8")), self.trained_conf,
                                      json.loads(rel["model_config"].read_text(encoding="utf-8")), self.trained_model,
                                      self.tag)
            self.comparison["release_sha256"] = {k: sha256_bytes(p.read_bytes()) for k, p in rel.items()}
            self.write()
        elif model_dir != self.model_dir:
            raise RuntimeError(f"checkpoint metadata read from {model_dir}, earlier from {self.model_dir}")
        if not self.comparison["passed"]:
            keys = [(r["file"], r["key"]) for r in self.comparison["differs"]]
            raise RuntimeError(f"{model_dir}: conf.yaml or config.json differs from the training run's on {keys} "
                               f"(see {self.out})")

    def load(self, real_json, reader: str, fp, *a, **k):
        p = Path(getattr(fp, "name", "") or "")
        if p.name != RELEASE_FILES["metadata"][1] or p.parent.name != RELEASE_FILES["metadata"][0]:
            return real_json.load(fp, *a, **k)
        self.check_model_dir(p.parent.parent.resolve())
        self.reads.append({"reader": reader, "path": str(p), "release_sha256": sha256_bytes(p.read_bytes()),
                           "served_sha256": self.files["metadata"]["sha256"]})
        self.write()
        return json.loads(self.metadata_text)


class JsonShim:
    def __init__(self, swap: MetadataSwap, real, reader: str):
        self._swap, self._real, self._reader = swap, real, reader

    def load(self, fp, *a, **k):
        return self._swap.load(self._real, self._reader, fp, *a, **k)

    def __getattr__(self, name):
        return getattr(self._real, name)


def arm_reader(module, swap: MetadataSwap) -> None:
    if module.__name__ not in READERS:
        raise RuntimeError(f"{module.__name__} is not one of the metadata readers {list(READERS)}")
    if getattr(module, "json", None) is not json:
        raise RuntimeError(f"{module.__name__}: its json name is {getattr(module, 'json', None)!r}, not the json module")
    module.json = JsonShim(swap, json, module.__name__)


def compare_folder(cfg_path: Path, model_path: Path) -> dict:
    import yaml
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    files = trained_files((cfg.get("server") or {}).get("trained_weights"), cfg_path.parent)
    raw = {k: read_pinned(files[k]) for k in KINDS}
    rel = {k: model_path.joinpath(*RELEASE_FILES[k]) for k in KINDS}
    rep = compare(load_conf_text(rel["conf"].read_text(encoding="utf-8")), load_conf_text(raw["conf"].decode("utf-8")),
                  json.loads(rel["model_config"].read_text(encoding="utf-8")), json.loads(raw["model_config"]))
    rm, tm = json.loads(rel["metadata"].read_text(encoding="utf-8")), json.loads(raw["metadata"])
    a, b = leaves(rm.get(TAG, {})), leaves(tm.get(TAG, {}))
    rep["metadata_differs"] = [{"key": k, "release": a.get(k, "<absent>"), "trained": b.get(k, "<absent>")}
                               for k in sorted(set(a) | set(b)) if a.get(k, "<absent>") != b.get(k, "<absent>")]
    rep["release_sha256"] = {k: sha256_bytes(p.read_bytes()) for k, p in rel.items()}
    rep["trained_files"] = files
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="variant T: the release folder's conf.yaml and config.json against the "
                                             "training run's, and how the two metadata.json differ")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--config", type=Path, required=True)
    c.add_argument("--model-path", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    rep = compare_folder(a.config, a.model_path)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1, default=str) + "\n", encoding="utf-8")
    print(("PASSED" if rep["passed"] else "DIFFERS") + f": {len(rep['differs'])} differing, {len(rep['ignored'])} "
          f"ignored, {len(rep['metadata_differs'])} metadata leaves differ (served from the training run); {a.out}")
    return 0 if rep["passed"] else EXIT_DIFFERS


if __name__ == "__main__":
    sys.exit(main())
