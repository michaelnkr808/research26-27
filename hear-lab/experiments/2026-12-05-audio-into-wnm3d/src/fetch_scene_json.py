from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
STEP1_SETUP = EXP.parent / "2026-11-21-rung1-wnm3d-baseline/src/setup.sh"
FILES = ("structure.json", "labels.json")


def pinned() -> tuple:
    text = STEP1_SETUP.read_text(encoding="utf-8")
    repo = re.search(r'^INTERIORGS_REPO="([^"]+)"', text, re.M).group(1)
    rev = re.search(r'^INTERIORGS_REVISION="([0-9a-f]{40})"', text, re.M).group(1)
    return repo, rev


def scenes_of(ids_file: Path) -> list:
    ids = [x for x in ids_file.read_text(encoding="utf-8").split() if x]
    return sorted({i.rsplit("_", 1)[0] for i in ids})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Fetch each scene's structure.json and labels.json (InteriorGS, Step 1's pinned revision) for the Mac scene check")
    ap.add_argument("--ids", type=Path, required=True)
    ap.add_argument("--dest", type=Path, required=True)
    a = ap.parse_args(argv)
    from huggingface_hub import snapshot_download
    repo, rev = pinned()
    scenes = scenes_of(a.ids)
    snapshot_download(repo, repo_type="dataset", revision=rev, local_dir=str(a.dest),
                      allow_patterns=[f"{s}/{f}" for s in scenes for f in FILES], max_workers=8)
    missing = [f"{s}/{f}" for s in scenes for f in FILES if not (a.dest / s / f).exists()]
    if missing:
        raise SystemExit(f"REFUSED: {len(missing)} files missing after the download")
    print(f"[fetch] {len(scenes)} scenes, {2 * len(scenes)} files at {repo}@{rev}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
