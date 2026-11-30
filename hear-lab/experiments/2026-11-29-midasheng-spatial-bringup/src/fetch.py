#!/usr/bin/env python3
"""Download the pinned files of this experiment (RUN.md step 3): the model, the STAR-Bench spatial subset, the scenes' two
small files. Every revision comes from ../config.yaml; nothing is fetched at a moving name. Needs huggingface_hub.

  python fetch.py model      --dest <dir>                    # mispeech/midashenglm-spatial at the pinned revision (33.5 GB)
  python fetch.py starbench  --dest <dir>                    # STAR-Bench meta file and audio tarball, then the spatial audio is extracted
  python fetch.py interiorgs --dest <dir>                    # structure.json and labels.json of the run's scenes; token from /dev/shm/hft

Check the files afterwards with check_pins.py.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))

import midasheng_lib as ml  # noqa: E402

SCENE_FILES = ("structure.json", "labels.json")


def scene_patterns(scenes) -> list:
    return [f"{s}/{f}" for s in scenes for f in SCENE_FILES]


def run_scenes(cfg: dict, config_dir: Path) -> list:
    order = (config_dir / cfg["step2"]["order_file"]).read_text(encoding="utf-8").split()
    # PLAN amendment 2026-11-29: the render may walk down the frozen order, so every scene it may try is fetched
    return ml.first_distinct_scenes(order, int(cfg["part2"]["scene_walk_max"]))


def missing_audio(dest: Path, meta_file: Path) -> list:
    items = json.loads(meta_file.read_text(encoding="utf-8"))
    return [p for it in items for p in it["audio_paths"] if not (dest / p).is_file()]


def main(argv=None) -> int:
    import yaml

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["model", "starbench", "interiorgs"])
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=EXP / "config.yaml")
    ap.add_argument("--token-file", type=Path, default=Path("/dev/shm/hft"))
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    pend = ml.gate_problems(cfg)
    if pend:
        print(f"REFUSED: config values not confirmed: {pend}", file=sys.stderr)
        return 2
    pins = cfg["pins"]
    from huggingface_hub import snapshot_download

    if a.what == "model":
        snapshot_download(repo_id=pins["model"]["repo"], revision=pins["model"]["revision"], local_dir=str(a.dest))
    elif a.what == "starbench":
        sb = pins["star_bench"]
        snapshot_download(repo_id=sb["repo"], repo_type="dataset", revision=sb["revision"], local_dir=str(a.dest),
                          allow_patterns=[sb["meta_file"], sb["audio_tarball"]])
        print(subprocess.run(f"tar -tzf {a.dest / sb['audio_tarball']} | head -3", shell=True, capture_output=True, text=True).stdout)
        subprocess.run(["tar", "-xzf", str(a.dest / sb["audio_tarball"]), "-C", str(a.dest), "--wildcards", "*" + sb["audio_prefix"].split("/", 1)[1] + "*"],
                       check=True)
        miss = missing_audio(a.dest, a.dest / sb["meta_file"])
        print(f"{sb['meta_n_items']} items expected; {len(miss)} audio files missing")
        if miss:
            print(f"missing, first 3: {miss[:3]}", file=sys.stderr)
            return 1
    else:
        scenes = run_scenes(cfg, a.config.parent)
        print(scenes)
        snapshot_download(repo_id=pins["interiorgs"]["repo"], repo_type="dataset", revision=pins["interiorgs"]["revision"],
                          local_dir=str(a.dest), token=a.token_file.read_text().strip(), allow_patterns=scene_patterns(scenes))
        n = sum(1 for s in scenes for f in SCENE_FILES if (a.dest / s / f).is_file())
        print(f"{n} of {len(scenes) * len(SCENE_FILES)} scene files present")
        return 0 if n == len(scenes) * len(SCENE_FILES) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
