#!/usr/bin/env python3
"""Frozen scene order for the generator (PLAN.md, "Scenes"): the train_seen scenes of route A check 3's scenes.jsonl,
minus the possibly mirrored scenes (step2lib.mirrored_scenes, Step 2's rule), permuted by default_rng(order_seed).
Writes scene_order.txt (scene ids only; committed) and prints its sha256 and length for config.yaml.

  python src/pick_scenes.py --scenes-jsonl <path> --write      # once, on the Mac
  python src/pick_scenes.py --scenes-jsonl <path> --check      # recompute and compare with the committed file
  python src/pick_scenes.py --print-scenes 20                  # first 20 ids (the scenes to download)
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import scenelib as sl  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=EXP / "config.yaml")
    ap.add_argument("--scenes-jsonl", type=Path, default=None, help="default: config scenes.scenes_jsonl, from this folder")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--print-scenes", type=int, default=None)
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))["scenes"]
    out = EXP / cfg["order_file"]
    if a.print_scenes is not None:
        print("\n".join(out.read_text(encoding="utf-8").split()[: a.print_scenes]))
        return 0
    path = a.scenes_jsonl or (EXP / cfg["scenes_jsonl"])
    if sl.sha256_file(path) != cfg["scenes_jsonl_sha256"]:
        print("REFUSED: scenes.jsonl sha256 differs from the config", file=sys.stderr)
        return 2
    order = sl.scene_order(path.read_text(encoding="utf-8").splitlines(), cfg["split"], cfg["order_seed"])
    txt = "".join(f"{x}\n" for x in order)
    sha = hashlib.sha256(txt.encode()).hexdigest()
    print(f"{len(order)} scenes, sha256 {sha}")
    if a.write:
        out.write_text(txt, encoding="utf-8")
        print(f"wrote {out}")
    if a.check:
        ok = out.read_text(encoding="utf-8") == txt and sha == cfg["order_sha256"] and len(order) == cfg["order_length"]
        print("order OK" if ok else "ORDER DIFFERS")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
