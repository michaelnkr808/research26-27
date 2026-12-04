"""Config loading with the confirmation check, and uid helpers, shared by every script of the encoder check."""
from __future__ import annotations

import datetime
import re
from pathlib import Path

import yaml

import _paths

LEVELS = ("R1", "R2", "R3")
SETS = ("train", "test_a", "test_b", "test_30")


def confirmed_date(v) -> bool:
    """True only for a real calendar date written YYYY-MM-DD (a string, or a date YAML already parsed)."""
    if isinstance(v, datetime.date) and not isinstance(v, datetime.datetime):
        return True
    if not isinstance(v, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
        return False
    try:
        datetime.date.fromisoformat(v)
    except ValueError:
        return False
    return True


def load_config(path: Path | str | None = None) -> dict:
    """config.yaml of this experiment; refuses unless proposals_confirmed_by_lead holds a date (PLAN amendment)."""
    p = Path(path) if path else _paths.EXP / "config.yaml"
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not confirmed_date(cfg.get("proposals_confirmed_by_lead")):
        raise SystemExit("config.yaml: proposals_confirmed_by_lead is not a date; the PROPOSED choices are not confirmed")
    return cfg


def scene_uid(level: str, length_s: float, set_name: str, index: int) -> str:
    if level not in LEVELS or set_name not in SETS:
        raise ValueError((level, set_name))
    return f"{level}-{int(round(float(length_s)))}-{set_name}-{int(index):04d}"


def parse_uid(uid: str) -> dict:
    level, length, set_name, index = uid.split("-")
    return {"level": level, "length_s": float(length), "set": set_name, "index": int(index)}
