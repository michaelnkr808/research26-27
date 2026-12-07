"""Shared helpers for stop A (PLAN.md section 6, stop A): config loading with its refusal, the paths of the code
stop A reuses from earlier experiments, and a few small file helpers. Ours throughout.

Reused code (imported from the same repository commit, never copied):
- Step 2's render and synthesis (../../2026-11-26-step2-audio-check/src: render_audio.py, step2lib.py) and the shared
  hear-lab/src (rlr_binding, geometry, poses, c3lib) for the audio along the reference paths;
- the encoder check's E1 runner (../../2026-12-03-encoder-check/src: run_features.E1Runner, features.py) for T1;
- route A check 2's step logger and key check helpers (../../2026-11-20-route-a-checks/src/check2).
"""
from __future__ import annotations

import datetime
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
EXPERIMENTS = EXP.parent
STEP2_SRC = EXPERIMENTS / "2026-11-26-step2-audio-check" / "src"
STEP2_CONFIG = EXPERIMENTS / "2026-11-26-step2-audio-check" / "config.yaml"
ENCODER_CHECK_SRC = EXPERIMENTS / "2026-12-03-encoder-check" / "src"
CHECK2_SRC = EXPERIMENTS / "2026-11-20-route-a-checks" / "src" / "check2"
SHARED_SRC = EXPERIMENTS.parent / "src"
DEFAULT_CONFIG = EXP / "config-stopa.yaml"

# Batch keys the stop A data hook adds and the model wrapper consumes (stopa_patch.py).
KEY_TOKENS = "stopa_audio_tokens"
KEY_SWAPPED = "stopa_audio_tokens_swapped"
KEY_PRESENT = "stopa_audio_present"
# The training build's second audio stream (PLAN amendment 2026-12-07, A1 and A2: F2 with S2): stop D's hand-computed
# level-and-phase features ref/ild_ipd, RAW (not standardised; the model standardises them, stopa_patch.FeatureProjector),
# (B, 10, 192) per sample, and the same of the ears-exchanged window (measurement only).
KEY_FEATS = "stopa_audio_feats"
KEY_FEATS_SWAPPED = "stopa_audio_feats_swapped"


def add_path(p: Path) -> None:
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)


def confirmed_date(v) -> bool:
    if isinstance(v, datetime.date) and not isinstance(v, datetime.datetime):
        return True
    if not isinstance(v, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
        return False
    try:
        datetime.date.fromisoformat(v)
    except ValueError:
        return False
    return True


def pending_values(d: dict, prefix: str = "") -> list:
    """Dotted keys whose value is the string 'pending' (an owner decision not yet made)."""
    out = []
    for k, v in d.items():
        if isinstance(v, dict):
            out += pending_values(v, f"{prefix}{k}.")
        elif v == "pending":
            out.append(prefix + k)
    return out


def load_config(path=None, allow_pending: bool = False) -> dict:
    """config-stopa.yaml. Refuses unless plan_confirmed holds a date; refuses a value left 'pending' unless
    allow_pending (the Mac tests use the committed file as it is)."""
    import yaml

    p = Path(path) if path else DEFAULT_CONFIG
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not confirmed_date(cfg.get("plan_confirmed")):
        raise SystemExit(f"{p}: plan_confirmed is not a date")
    pend = pending_values(cfg)
    if pend and not allow_pending:
        raise SystemExit(f"{p}: values still pending (the owner's decisions): {pend}")
    cfg["_path"] = str(p)
    return cfg


def sha256_file(path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def read_jsonl(path) -> list:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def episode_key(scene: str, trajectory) -> str:
    """Step 2's episode id: <scene>_<trajectory id> (episode_order.txt, export_poses.py)."""
    return f"{scene}_{trajectory}"


def converted_episodes(meta_dir) -> list:
    """meta/episodes.jsonl of a dataset made by WNM-3D's converter, in episode_index order, with our key added."""
    rows = read_jsonl(Path(meta_dir) / "episodes.jsonl")
    rows.sort(key=lambda r: int(r["episode_index"]))
    for r in rows:
        r["key"] = episode_key(r["scene"], r["trajectory"])
    return rows


def exp_path(p) -> Path:
    """A path from the config: absolute as given, else relative to the experiment folder."""
    p = Path(p)
    return p if p.is_absolute() else EXP / p


def checked_ids(path, sha256: str, what: str) -> set:
    """The ids of a file named in the config, refused unless its sha256 equals the config's (ours: the train and
    held-out id files are written by another step, and the lead fills in their hashes)."""
    if not isinstance(sha256, str) or sha256 == "pending" or len(sha256) != 64:
        raise SystemExit(f"{what}: sha256 not set in the config ({sha256!r})")
    got = sha256_file(exp_path(path))
    if got != sha256:
        raise SystemExit(f"{what}: {path} has sha256 {got}, the config says {sha256}")
    return {x for x in exp_path(path).read_text(encoding="utf-8").split() if x}


def train_heldout_ids(cfg: dict):
    """(train ids, held-out ids) from config train.train_ids_file / heldout_ids_file, each checked against its sha256;
    (None, None) when the config names no train-ids file (stop A's config). Refuses an id in both."""
    t = cfg.get("train") or {}
    if not t.get("train_ids_file"):
        return None, None
    train = checked_ids(t["train_ids_file"], t.get("train_ids_sha256"), "train ids")
    if not t.get("heldout_ids_file"):
        raise SystemExit("train.train_ids_file is set without train.heldout_ids_file")
    held = checked_ids(t["heldout_ids_file"], t.get("heldout_ids_sha256"), "held-out ids")
    both = sorted(train & held)
    if both:
        raise SystemExit(f"{len(both)} ids are both train and held-out, e.g. {both[:5]}")
    if not train:
        raise SystemExit("the train-ids file is empty")
    return train, held


def write_json(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")
