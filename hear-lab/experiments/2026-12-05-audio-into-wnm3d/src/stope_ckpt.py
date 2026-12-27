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
.model_config): conf.yaml on the keys the inference path reads (CONF_TOP, MODALITIES, TRANSFORM_FIELDS, each with the
release line that reads it), config.json on every key but IGNORED_MODEL_KEYS. A difference is refused, also for an asset
path (a key naming "path") unless server.trained_weights.accepted_paths names that exact pair, and so is a ${...}
placeholder in a compared key (load_conf_text does not resolve them, the same rule in the server and on the command
line). Every read is written to stope_server_checkpoint.json, and stope_server refuses the first forward until both
modules have read.

Command line: compare --config <evaluation config> --model-path <release folder> --out <json> runs the comparison
alone (exit 0 equal, 9 different; anything else is a failure of the command) and lists how the two metadata files
differ.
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
IGNORED_MODEL_KEYS = ("transformers_version", "torch_dtype")
NAV_SCALE_PATH = ("train_dataset", "dataset_kwargs", "nav_action_scale")
EXIT_DIFFERS = 9
LOCATION_WORDS = ("path", "dir", "root")
REQUIRED = "<required>"
ABSENT = "<absent>"
MODEL_READ_AT = "config.json: the model build, inference_policy.py 75 (model.py 300-329)"

CONF_TOP = {
    "model._target_": (("model", "_target_"), REQUIRED, "inference_policy.py 67-69"),
    "save_lora_only": (("save_lora_only",), False, "inference_policy.py 70-75"),
    "eval_bf16": (("eval_bf16",), False, "inference_policy.py 83-85, 164-170"),
    "nav_action_scale": (NAV_SCALE_PATH, 1.0, "wnm_3d_common.py 70-91, wnm_3d_server.py 277, 801-805"),
}
MODALITIES = ("video", "state", "action", "language")
MODALITY_READ_AT = "wnm_3d_server.py 219-222, 769 (instantiated at inference_policy.py 121-126)"
VIDEO_BASE = {"apply_to": (REQUIRED, "base.py 14, video.py 101-121, 171, 220"),
              "backend": ("torchvision", "video.py 20-22, 100-123, 186-214")}
TRANSFORM_FIELDS = {
    "VideoToTensor": dict(VIDEO_BASE, output_on_cuda=(False, "video.py 402-405, 416-420")),
    "VideoCrop": dict(VIDEO_BASE, scale=(REQUIRED, "video.py 255-258, 283-288")),
    "VideoResize": dict(VIDEO_BASE, height=(REQUIRED, "video.py 317, 342-349"), width=(REQUIRED, "video.py 318, 342-349"),
                        interpolation=("linear", "video.py 319, 336-349"), antialias=(True, "video.py 320, 343")),
    "VideoColorJitter": {},
    "VideoToNumpy": dict(VIDEO_BASE),
    "StateActionToTensor": {"apply_to": (REQUIRED, "state_action.py 67, 84"),
                            "input_dtypes": ({}, "state_action.py 41, 91-95"),
                            "output_dtypes": ({}, "state_action.py 42, 76-80")},
    "StateActionTransform": {"apply_to": (REQUIRED, "state_action.py 130, 147"),
                             "normalization_modes": ({}, "state_action.py 102, 121-127")},
    "ConcatTransform": {"video_concat_order": (REQUIRED, "concat.py 15, 35-45"),
                        "state_concat_order": (None, "concat.py 16, 47-53, 88-96, 110-111"),
                        "action_concat_order": (None, "concat.py 17, 55-63, 77-87, 108-109")},
    "WNM3DTransform": {"formalize_language": (False, "wnm_3d_cotrain.py 134, 241-245"),
                       "max_state_dim": (REQUIRED, "wnm_3d_cotrain.py 139, 247-266"),
                       "max_length": (512, "wnm_3d_cotrain.py 141, 153-157"),
                       "tokenizer_path": ("google/umt5-xxl", "wnm_3d_cotrain.py 144, 153-157")},
}
NOT_READ = {
    "VideoCrop.height": "overwritten before use, wnm_3d_common.py 135-137",
    "VideoCrop.width": "overwritten before use, wnm_3d_common.py 135-137",
    "VideoCrop.mode": "not a VideoCrop field (video.py 250-258); the eval crop is always central, video.py 287-288",
    "VideoColorJitter": "no transform in eval mode, video.py 380-381, 157-159",
    "WNM3DTransform.default_instruction": "set by stope_instruction for T and checked there",
    "WNM3DTransform.always_use_default_instruction": "set by stope_instruction for T and checked there",
    "WNM3DTransform.state_horizon": "overwritten before use, wnm_3d_common.py 144-156 (wnm_3d_server.py 778)",
    "WNM3DTransform.action_horizon": "training only, wnm_3d_cotrain.py 268-289, 314-318",
    "WNM3DTransform.max_action_dim": "training only, wnm_3d_cotrain.py 268-289, 314-318",
    "WNM3DTransform.language_dropout_prob": "training only, wnm_3d_cotrain.py 231-236",
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def accepted_pairs(tw) -> list:
    pairs = (tw or {}).get("accepted_paths", []) if isinstance(tw, dict) else []
    if not isinstance(pairs, list):
        raise RuntimeError(f"server.trained_weights.accepted_paths must be a list, is {pairs!r}")
    for p in pairs:
        if (not isinstance(p, dict) or set(p) != {"file", "key", "release", "trained"}
                or p["file"] not in ("conf", "model_config") or not is_path_key(str(p["key"]))):
            raise RuntimeError(f"server.trained_weights.accepted_paths: each entry is {{file: conf or model_config, key "
                               f"(an asset path key), release, trained}}, got {p!r}")
    return pairs


def trained_files(tw, base) -> dict:
    out = {}
    for k in KINDS:
        e = (tw or {}).get(k) if isinstance(tw, dict) else None
        e = e if isinstance(e, dict) else {}
        f, s = e.get("file"), e.get("sha256")
        if not isinstance(f, str) or not f or f == "pending" or not isinstance(s, str) or len(s) != 64:
            raise RuntimeError(f"variant T needs server.trained_weights.{k} with a file and its sha256, has {e!r}")
        out[k] = {"file": str(f if Path(f).is_absolute() else Path(base) / f), "sha256": s}
    out["accepted_paths"] = accepted_pairs(tw)
    if tw.get("record") is not None:
        check_record(tw, base)
    return out


def check_record(tw: dict, base) -> None:
    e = tw["record"]
    if not isinstance(e, dict) or e.get("file") in (None, "", "pending") or len(str(e.get("sha256"))) != 64:
        raise RuntimeError(f"variant T needs server.trained_weights.record with a file and its sha256, has {e!r}")
    want = json.loads(read_pinned({"file": str(Path(base) / e["file"]), "sha256": e["sha256"]}))["files_sha256"]
    have = {"weights": tw.get("sha256"), **{k: tw[k]["sha256"] for k in KINDS}}
    if have != want:
        raise RuntimeError(f"server.trained_weights: {sorted(k for k in have if have[k] != want.get(k))} are not the files of the training run on record")


def read_pinned(entry: dict) -> bytes:
    b = Path(entry["file"]).read_bytes()
    got = sha256_bytes(b)
    if got != entry["sha256"]:
        raise RuntimeError(f"{entry['file']}: sha256 {got}, the evaluation config says {entry['sha256']}")
    return b


def load_conf_text(text: str) -> dict:
    """The one loader for conf.yaml, in the server and on the command line: yaml as written, ${...} kept as text."""
    import yaml
    d = yaml.safe_load(text)
    if not isinstance(d, dict):
        raise RuntimeError(f"conf.yaml is not a mapping: {type(d).__name__}")
    return d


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


def is_path_key(key: str) -> bool:
    return "path" in key.rsplit(".", 1)[-1]


def names_a_location(key: str) -> bool:
    return any(w in seg for seg in key.split(".") for w in LOCATION_WORDS)


def has_placeholder(v) -> bool:
    return isinstance(v, str) and "${" in v


def class_name(t) -> str:
    return str((t or {}).get("_target_", "")).rsplit(".", 1)[-1] if isinstance(t, dict) else ""


def conf_view(conf: dict, tag: str = TAG) -> dict:
    """key -> (value, the release line that reads it), for the conf.yaml keys the inference path reads."""
    out = {}
    for name, (path, default, at) in CONF_TOP.items():
        out[name] = (dig(conf, path, default), at)
    mc = conf.get("modality_configs") or {}
    mc = mc.get(tag, mc) if isinstance(mc, dict) else {}
    for m in MODALITIES:
        out[f"modality_configs.{m}.modality_keys"] = (dig(mc, (m, "modality_keys"), REQUIRED), MODALITY_READ_AT)
    tr = dig(conf, ("transforms", tag))
    out["transforms._target_"] = (dig(tr, ("_target_",), REQUIRED), "inference_policy.py 107-116")
    for i, t in enumerate((tr or {}).get("transforms") or [] if isinstance(tr, dict) else []):
        name = class_name(t)
        out[f"transforms.{i}._target_"] = (t.get("_target_") if isinstance(t, dict) else t,
                                          "inference_policy.py 112 (base.py 90-108)")
        if name in TRANSFORM_FIELDS:
            for field, (default, at) in TRANSFORM_FIELDS[name].items():
                out[f"transforms.{i}.{field}"] = (t.get(field, default), at)
        else:
            for k, v in leaves({k: v for k, v in (t or {}).items() if k != "_target_"} if isinstance(t, dict) else {}).items():
                if k:
                    out[f"transforms.{i}.{k}"] = (v, "a transform class not in TRANSFORM_FIELDS: every field compared")
    return out


def conf_not_compared(conf: dict, tag: str = TAG) -> list:
    """The transform fields left out of conf_view, with the reason, and every path-named key of conf.yaml outside it
    (data, output and training-time asset paths, which the inference path does not read)."""
    rows = []
    tr = dig(conf, ("transforms", tag))
    for i, t in enumerate((tr or {}).get("transforms") or [] if isinstance(tr, dict) else []):
        name = class_name(t)
        if name not in TRANSFORM_FIELDS or not isinstance(t, dict):
            continue
        for field in t:
            if field == "_target_" or field in TRANSFORM_FIELDS[name]:
                continue
            why = NOT_READ.get(f"{name}.{field}") or NOT_READ.get(name) or "not a field read at inference"
            rows.append({"key": f"transforms.{tag}.transforms.{i}.{field}", "why": why})
    for k in sorted(leaves(conf)):
        if names_a_location(k) and not k.startswith(f"transforms.{tag}."):
            rows.append({"key": k, "why": "a data, output or training-time path the inference path does not read "
                                          "(only the keys in conf_view are)"})
    return rows


def model_view(model_config: dict) -> dict:
    return {k: (v, MODEL_READ_AT) for k, v in leaves(model_config).items()}


def compare(release_conf: dict, trained_conf: dict, release_model: dict, trained_model: dict, accepted=(),
            tag: str = TAG) -> dict:
    differs, ignored, accepted_rows, asset_paths = [], [], [], []
    acc = {(p["file"], p["key"], json.dumps(p["release"]), json.dumps(p["trained"])) for p in accepted}
    for kind, a, b in (("conf", conf_view(release_conf, tag), conf_view(trained_conf, tag)),
                       ("model_config", model_view(release_model), model_view(trained_model))):
        for k in sorted(set(a) | set(b)):
            ra, at_a = a.get(k, (ABSENT, None))
            tb, at_b = b.get(k, (ABSENT, None))
            row = {"file": kind, "key": k, "release": ra, "trained": tb, "read_at": at_a or at_b}
            placeholder = has_placeholder(ra) or has_placeholder(tb)
            if is_path_key(k):
                status = ("equal" if ra == tb and not placeholder else
                          "accepted" if (kind, k, json.dumps(ra), json.dumps(tb)) in acc and not placeholder else
                          "differs")
                asset_paths.append(dict(row, status=status))
                if status == "accepted":
                    accepted_rows.append(row)
                if status != "differs":
                    continue
                row["why"] = ("an unresolved ${...} placeholder" if placeholder else
                              "an asset path that differs and is not in server.trained_weights.accepted_paths")
                differs.append(row)
                continue
            if placeholder:
                differs.append(dict(row, why="an unresolved ${...} placeholder"))
            elif ra == tb:
                continue
            elif kind == "model_config" and k in IGNORED_MODEL_KEYS:
                ignored.append(row)
            else:
                differs.append(dict(row, why="differs"))
    return {"passed": not differs, "differs": differs, "ignored": ignored, "accepted": accepted_rows,
            "asset_paths": asset_paths, "not_compared": {"release": conf_not_compared(release_conf, tag),
                                                         "trained": conf_not_compared(trained_conf, tag)}}


def action_stats(metadata: dict, tag: str = TAG) -> dict:
    st = dig(metadata, (tag, "statistics", "action", "nav_delta")) or {}
    return {k: st.get(k) for k in ("q01", "q99")}


class MetadataSwap:
    def __init__(self, files: dict, out_dir, tag: str = TAG):
        self.files, self.tag = files, tag
        self.accepted = files.get("accepted_paths", [])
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
                                      self.accepted, self.tag)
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
                  json.loads(rel["model_config"].read_text(encoding="utf-8")), json.loads(raw["model_config"]),
                  files["accepted_paths"])
    rm, tm = json.loads(rel["metadata"].read_text(encoding="utf-8")), json.loads(raw["metadata"])
    a, b = leaves(rm.get(TAG, {})), leaves(tm.get(TAG, {}))
    rep["metadata_differs"] = [{"key": k, "release": a.get(k, ABSENT), "trained": b.get(k, ABSENT)}
                               for k in sorted(set(a) | set(b)) if a.get(k, ABSENT) != b.get(k, ABSENT)]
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
    print(("PASSED" if rep["passed"] else "DIFFERS") + f": {len(rep['differs'])} differing, {len(rep['accepted'])} "
          f"accepted asset paths, {len(rep['ignored'])} ignored, {len(rep['metadata_differs'])} metadata leaves differ "
          f"(served from the training run); {a.out}")
    for r in rep["differs"]:
        print(f"  {r['file']} {r['key']}: release {r['release']!r}, trained {r['trained']!r} ({r['why']}; {r['read_at']})")
    return 0 if rep["passed"] else EXIT_DIFFERS


if __name__ == "__main__":
    sys.exit(main())
