#!/usr/bin/env python3
"""Check downloaded files against the sha256 values pinned in ../config.yaml (RUN.md, setup). Exit 1 on any difference.

  python check_pins.py --model-dir <snapshot of the pinned revision>
  python check_pins.py --star-bench-dir <dir with meta_info/ and the tarball>

The model check covers the 7 weight shards (Hugging Face LFS sha256) and the code and config files the model's
trust_remote_code runs (hashes computed from the files at the pinned revision). The STAR-Bench check covers the
meta file and, when present, the audio tarball.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def check_files(root: Path, want: dict) -> list:
    """List of problems: (name, what). Empty list means every file is present with the pinned hash."""
    bad = []
    for name, h in want.items():
        p = root / name
        if not p.is_file():
            bad.append((name, "missing"))
        elif sha256(p) != h:
            bad.append((name, "sha256 differs"))
        else:
            print(f"OK  {name}", flush=True)
    return bad


def main(argv=None) -> int:
    import yaml

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=EXP / "config.yaml")
    ap.add_argument("--model-dir", type=Path)
    ap.add_argument("--star-bench-dir", type=Path)
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    bad = []
    if a.model_dir:
        m = cfg["pins"]["model"]
        bad += check_files(a.model_dir, m["safetensors_sha256"])
        bad += check_files(a.model_dir, m["code_and_config_sha256"])
    if a.star_bench_dir:
        sb = cfg["pins"]["star_bench"]
        bad += check_files(a.star_bench_dir, {sb["meta_file"]: sb["meta_sha256"]})
        tar = a.star_bench_dir / sb["audio_tarball"]
        if tar.is_file():
            bad += check_files(a.star_bench_dir, {sb["audio_tarball"]: sb["audio_tarball_sha256"]})
        else:
            print(f"note: {tar} not present, tarball not checked")
    if not (a.model_dir or a.star_bench_dir):
        ap.error("give --model-dir and/or --star-bench-dir")
    for name, what in bad:
        print(f"BAD {name}: {what}", file=sys.stderr)
    print("pins OK" if not bad else f"{len(bad)} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
