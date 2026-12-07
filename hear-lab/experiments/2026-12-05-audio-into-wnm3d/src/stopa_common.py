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


class Unresolved(str):
    """A config value that train.split resolves ("from_split", or overfit.episodes_file "split") while train.split is
    still pending (ours). It reads as the string "pending", so every consumer that refuses "pending" refuses it, and it
    never reaches one as a path or a number; pending_values leaves it out, since train.split is listed once for all."""

    def __new__(cls, key: str):
        s = super().__new__(cls, "pending")
        s.key = key
        return s


FROM_SPLIT = "from_split"
# (dotted key, the split entry's field): the values train.split fills in (config-train.yaml's "splits" table)
SPLIT_FIELDS = (("train.heldout_share", "heldout_share"), ("train.train_ids_sha256", "train_ids_sha256"),
                ("train.heldout_ids_sha256", "heldout_ids_sha256"), ("audio.features.standardize.stats_file", "stats_file"),
                ("audio.features.standardize.stats_sha256", "stats_sha256"),
                ("m0.frames_per_episode", "m0_frames_per_episode"))
SPLIT_ID_FILES = (("train.train_ids_file", "train_ids.txt"), ("train.heldout_ids_file", "heldout_ids.txt"))
SPLIT_UNRESOLVED_WORDS = (FROM_SPLIT, "split", "pending")


def _get(d: dict, dotted: str):
    for part in dotted.split("."):
        if not isinstance(d, dict) or part not in d:
            return KeyError
        d = d[part]
    return d


def _set(d: dict, dotted: str, value) -> None:
    parts = dotted.split(".")
    for part in parts[:-1]:
        d = d[part]
    d[parts[-1]] = value


def resolve_split(cfg: dict, where="config") -> None:
    """In place (ours): with a top-level "splits" table, train.split names one entry; its values go into the
    "from_split" keys (the five train values, the two S2 stats values, m0.frames_per_episode), the id files are
    <dir>/train_ids.txt and <dir>/heldout_ids.txt, and an overfit.episodes_file of "split" becomes <dir>/overfit_ids.txt
    with its expected sha256 kept in overfit.episodes_sha256. A value set by hand must equal the split's. While
    train.split is pending these values become Unresolved. Without "splits" a "from_split" or "split" is refused."""
    splits = cfg.get("splits")
    targets = [k for k, _ in SPLIT_FIELDS] + [k for k, _ in SPLIT_ID_FILES]
    over = (cfg.get("overfit") or {}).get("episodes_file")
    if splits is None:
        left = [k for k in targets if _get(cfg, k) == FROM_SPLIT] + (["overfit.episodes_file"] if over == "split" else [])
        if left:
            raise SystemExit(f"{where}: {left} say from_split/split but the config has no splits table")
        return
    if not isinstance(splits, dict) or not splits:
        raise SystemExit(f"{where}: splits must be a non-empty table")
    name = (cfg.get("train") or {}).get("split", KeyError)
    if name is KeyError:
        raise SystemExit(f"{where}: a splits table needs train.split")
    if name == "pending":
        for k in targets:
            if _get(cfg, k) == FROM_SPLIT:
                _set(cfg, k, Unresolved(k))
        if over == "split":
            cfg["overfit"]["episodes_file"] = Unresolved("overfit.episodes_file")
        return
    if name not in splits:
        raise SystemExit(f"{where}: train.split {name!r} is not one of {sorted(splits)}")
    e = splits[name]
    need = [f for _, f in SPLIT_FIELDS] + ["dir"]
    miss = [f for f in need if f not in e]
    if miss:
        raise SystemExit(f"{where}: splits.{name} lacks {miss}")
    want = {k: e[f] for k, f in SPLIT_FIELDS}
    want.update({k: f"{e['dir']}/{fn}" for k, fn in SPLIT_ID_FILES})
    for k, v in want.items():
        cur = _get(cfg, k)
        if cur is KeyError:
            raise SystemExit(f"{where}: no key {k} for train.split to fill")
        if cur == FROM_SPLIT:
            _set(cfg, k, v)
        elif cur != v:
            raise SystemExit(f"{where}: {k} is {cur!r} by hand, but splits.{name} gives {v!r}")
    if over == "split":
        if "overfit_ids_sha256" not in e:
            raise SystemExit(f"{where}: splits.{name} lacks overfit_ids_sha256")
        cfg["overfit"]["episodes_file"] = f"{e['dir']}/overfit_ids.txt"
        cfg["overfit"]["episodes_sha256"] = e["overfit_ids_sha256"]


def pending_values(d: dict, prefix: str = "") -> list:
    """Dotted keys whose value is the string 'pending' (an owner decision not yet made). Values that train.split
    resolves (Unresolved) are not listed again: train.split is."""
    out = []
    for k, v in d.items():
        if isinstance(v, dict):
            out += pending_values(v, f"{prefix}{k}.")
        elif isinstance(v, Unresolved):
            continue
        elif v == "pending":
            out.append(prefix + k)
    return out


def _unresolved_left(d, prefix=""):
    out = []
    for k, v in (d.items() if isinstance(d, dict) else []):
        if isinstance(v, dict) and k != "splits":
            out += _unresolved_left(v, f"{prefix}{k}.")
        elif isinstance(v, str) and not isinstance(v, Unresolved) and v == FROM_SPLIT:
            out.append(prefix + k)
    return out


def load_config(path=None, allow_pending: bool = False) -> dict:
    """config-stopa.yaml (or config-train.yaml). Refuses unless plan_confirmed holds a date; resolves train.split
    (resolve_split; configs without a "splits" table are unchanged); refuses a value left 'pending' unless
    allow_pending (the Mac tests use the committed file as it is)."""
    import yaml

    p = Path(path) if path else DEFAULT_CONFIG
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not confirmed_date(cfg.get("plan_confirmed")):
        raise SystemExit(f"{p}: plan_confirmed is not a date")
    resolve_split(cfg, str(p))
    left = _unresolved_left(cfg)
    if left:
        raise SystemExit(f"{p}: from_split left unresolved at {left}")
    pend = pending_values(cfg)
    if pend and not allow_pending:
        raise SystemExit(f"{p}: values still pending (the owner's decisions): {pend}")
    cfg["_path"] = str(p)
    return cfg


def _register_yaml():
    try:
        import yaml
    except ImportError:          # pragma: no cover - yaml is in every environment that loads a config
        return
    yaml.SafeDumper.add_representer(Unresolved, lambda d, v: d.represent_str(str(v)))


_register_yaml()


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
    """A path from the config: absolute as given, else relative to the experiment folder. A value still to be
    resolved or decided ("pending", "from_split", "split") is refused, never turned into a path."""
    if isinstance(p, Unresolved) or (isinstance(p, str) and p in SPLIT_UNRESOLVED_WORDS):
        raise ValueError(f"config path {p!r} is not set (train.split or an owner's value is still pending)")
    p = Path(p)
    return p if p.is_absolute() else EXP / p


def checked_ids(path, sha256: str, what: str) -> set:
    """The ids of a file named in the config, refused unless its sha256 equals the config's (ours: the train and
    held-out id files are written by another step, and the lead fills in their hashes)."""
    if not isinstance(sha256, str) or isinstance(sha256, Unresolved) or sha256 == "pending" or len(sha256) != 64:
        raise SystemExit(f"{what}: sha256 not set in the config ({sha256!r})")
    got = sha256_file(exp_path(path))
    if got != sha256:
        raise SystemExit(f"{what}: {path} has sha256 {got}, the config says {sha256}")
    return {x for x in exp_path(path).read_text(encoding="utf-8").split() if x}


def check_split_counts(cfg: dict) -> dict:
    """The split folder's own record (ours, PR #186 review): counts.json beside the id lists, written by train_data.py
    splitrun, must give the same heldout_share, train_ids_sha256 and heldout_ids_sha256 as the resolved config.
    Returns its splitrun block."""
    t = cfg["train"]
    d_tr, d_ho = exp_path(t["train_ids_file"]).parent, exp_path(t["heldout_ids_file"]).parent
    if d_tr != d_ho:
        raise SystemExit(f"the train and held-out id files are in different folders ({d_tr}, {d_ho})")
    cp = d_tr / "counts.json"
    if not cp.exists():
        raise SystemExit(f"{cp}: missing (the split folder's record of its share and hashes)")
    sr = json.loads(cp.read_text(encoding="utf-8")).get("splitrun")
    if not isinstance(sr, dict):
        raise SystemExit(f"{cp}: no splitrun block")
    share = t.get("heldout_share")
    if isinstance(share, str):
        raise SystemExit(f"train.heldout_share is not set ({share!r})")
    bad = []
    if share is None or sr.get("heldout_share") is None or abs(float(sr["heldout_share"]) - float(share)) > 1e-12:
        bad.append(f"heldout_share {sr.get('heldout_share')} vs {share}")
    for k in ("train_ids_sha256", "heldout_ids_sha256"):
        if sr.get(k) != t.get(k):
            bad.append(f"{k} {sr.get(k)} vs {t.get(k)}")
    if bad:
        raise SystemExit(f"{cp} disagrees with the config: {bad}")
    return sr


def check_overfit_file(cfg: dict, path) -> None:
    """When train.split resolved overfit.episodes_file ("split"), the list a run reads must have that sha256."""
    want = (cfg.get("overfit") or {}).get("episodes_sha256")
    if want is None:
        return
    got = sha256_file(path)
    if got != want:
        raise SystemExit(f"overfit list {path}: sha256 {got}, the chosen split's overfit_ids.txt is {want}")


def train_heldout_ids(cfg: dict):
    """(train ids, held-out ids) from config train.train_ids_file / heldout_ids_file, each checked against its sha256
    and, together with train.heldout_share, against the split folder's counts.json (check_split_counts); (None, None)
    when the config names no train-ids file (stop A's config). Refuses an id in both."""
    t = cfg.get("train") or {}
    if not t.get("train_ids_file"):
        return None, None
    train = checked_ids(t["train_ids_file"], t.get("train_ids_sha256"), "train ids")
    if not t.get("heldout_ids_file"):
        raise SystemExit("train.train_ids_file is set without train.heldout_ids_file")
    held = checked_ids(t["heldout_ids_file"], t.get("heldout_ids_sha256"), "held-out ids")
    check_split_counts(cfg)
    both = sorted(train & held)
    if both:
        raise SystemExit(f"{len(both)} ids are both train and held-out, e.g. {both[:5]}")
    if not train:
        raise SystemExit("the train-ids file is empty")
    return train, held


def write_json(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")
