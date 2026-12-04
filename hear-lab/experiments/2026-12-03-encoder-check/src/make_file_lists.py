#!/usr/bin/env python3
"""Build the extraction file list of the encoder check: one JSONL line per audio file with what the encoders must do with it.

Design: ../PLAN.md section 8 (file counts), section 2 (inputs, level readout), section 3 (frames); values: ../config.yaml
(inputs, level_rule, known_answer, r4); formats: ../CODE.md. Reads scenes.jsonl (still scenes R1 to R3), the known-answer
clips.csv and the R4 ground truth, through the same label builders the read-out uses (readout.build_known_answer,
readout.build_r4), so a uid here is the uid the read-out looks up.

  python make_file_lists.py --run <run dir> [--out <run>/file_list.jsonl] [--known-answer clips.csv --ka-clips-dir <dir>]
                            [--r4-gt <ground_truth dir> --r4-clips-dir <run>/r4/gen/clips] [--check-files]

Line: {"uid": ..., "wav": <relative to the list's folder>, "inputs": {"two_ear": [0.0, -10.0, 10.0], "one_channel": [0.0]},
"frames": true}. "inputs" maps each input to the offsets (dB around the level rule) it is run at; "frames" asks for the
per-frame features of two_ear at offset 0. What each set gets (PLAN section 8's counts; ours where the PLAN is silent):
  train (R1 to R3, 10 s)    two_ear                       3,000 files
  test_a (10 s)             two_ear, swapped, one_channel   900 files
  test_b (10 s)             two_ear, one_channel            900 files (PLAN section 1 and 8: "two inputs"; no swapped)
  test_30 (30 s)            two_ear, swapped, one_channel   900 files
  level readout             two_ear again at the readout offsets, for the first config level_rule.readout_n uids of
                            R1 test_a and R2 test_b at 10 s (features.readout_subset), config level_rule.readout_inputs
  R4 (180 scenes)           all three inputs; known answer (48 clips) all three inputs
  frames                    every R1 to R3 scene and every R4 scene (two_ear, offset 0); not the known-answer clips
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import _paths
import common
import features as F
import readout as ro

SET_INPUTS = {"train": ("two_ear",), "test_a": ("two_ear", "swapped", "one_channel"),
              "test_b": ("two_ear", "one_channel"), "test_30": ("two_ear", "swapped", "one_channel")}   # PLAN section 8


def read_scenes(path) -> list:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def build_records(scenes, ka, r4, cfg, audio_dir, ka_clips_dir, r4_clips_dir) -> list:
    """Records with absolute wav paths (make_list relativises them). scenes: scenes.jsonl rows; ka: readout.build_known_answer();
    r4: readout.build_r4()."""
    for s in scenes:
        p = common.parse_uid(s["uid"])
        if (p["level"], p["set"], int(p["length_s"])) != (s["level"], s["set"], int(round(s["length_s"]))):
            raise ValueError(f"scenes.jsonl: uid {s['uid']} does not match its level, set and length")
        if p["set"] not in SET_INPUTS:
            raise ValueError(f"unknown set in {s['uid']}")
    uids = [s["uid"] for s in scenes] + [k["uid"] for k in ka] + list(r4)
    if len(set(uids)) != len(uids):
        raise ValueError("a uid appears twice across scenes, known-answer clips and R4")
    readout = set(F.readout_subset([s["uid"] for s in scenes], cfg)) if cfg["level_rule"]["readout_n"] else set()
    offs = [0.0] + [float(v) for v in cfg["level_rule"]["readout_offsets_db"]]
    out = []
    for s in sorted(scenes, key=lambda s: s["uid"]):
        inputs = {i: [0.0] for i in SET_INPUTS[s["set"]]}
        if s["uid"] in readout:
            for i in cfg["level_rule"]["readout_inputs"]:
                inputs[i] = list(offs)
        out.append({"uid": s["uid"], "wav": Path(audio_dir) / f"{s['uid']}.wav", "inputs": inputs, "frames": True})
    for k in sorted(ka, key=lambda k: k["uid"]):
        out.append({"uid": k["uid"], "wav": Path(ka_clips_dir) / f"{k['uid'][len('KA-'):]}_two_ear.wav",
                    "inputs": {i: [0.0] for i in cfg["inputs"]}, "frames": False})
    for u in sorted(r4):                                         # the uid is the ground truth's scene_uid
        out.append({"uid": u, "wav": Path(r4_clips_dir) / f"{u}_two_ear.wav", "inputs": {i: [0.0] for i in cfg["inputs"]},
                    "frames": True})
    return out


def counts(records) -> dict:
    """File counts and (file, input, offset) counts, for the log and the tests."""
    n_io = sum(len(o) for r in records for o in r["inputs"].values())
    return {"files": len(records), "file_input_offsets": n_io}


def make_list(records, out_path: Path, check_files: bool = False) -> None:
    out_path = Path(out_path)
    if out_path.exists():
        raise SystemExit(f"REFUSED: {out_path} exists; not overwritten")
    base = out_path.parent.resolve()
    lines = []
    for r in records:
        w = Path(r["wav"])
        if check_files and not w.exists():
            raise SystemExit(f"{w}: not found")
        wav = os.path.relpath(w.resolve(), base)
        lines.append(json.dumps({"uid": r["uid"], "wav": wav, "inputs": r["inputs"], "frames": r["frames"]}))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--run", type=Path, required=True, help="run folder: scenes.jsonl, audio/<uid>.wav")
    ap.add_argument("--out", type=Path, default=None, help="default <run>/file_list.jsonl (refuses to overwrite)")
    ap.add_argument("--known-answer", type=Path, default=None, help="clips.csv (default: config known_answer.clips_csv)")
    ap.add_argument("--ka-clips-dir", type=Path, default=None, help="folder with <clip_id>_two_ear.wav (default: <clips.csv folder>/clips)")
    ap.add_argument("--r4-gt", type=Path, default=None, help="ground_truth dir (default: config r4.source_run/gen/ground_truth)")
    ap.add_argument("--r4-clips-dir", type=Path, default=None, help="default <run>/r4/gen/clips")
    ap.add_argument("--check-files", action="store_true", help="refuse when a wav does not exist (on the machine, after the render)")
    a = ap.parse_args(argv)
    cfg = common.load_config(a.config)
    ka_csv = a.known_answer or (_paths.EXP / cfg["known_answer"]["clips_csv"])
    ka_dir = a.ka_clips_dir or (Path(ka_csv).parent / "clips")
    r4_gt = a.r4_gt or (_paths.EXP / cfg["r4"]["source_run"] / "gen" / "ground_truth")
    r4_dir = a.r4_clips_dir or (a.run / "r4" / "gen" / "clips")
    scenes = read_scenes(a.run / "scenes.jsonl")
    recs = build_records(scenes, ro.build_known_answer(ka_csv), ro.build_r4(r4_gt, cfg["r4"]["scenes"]), cfg,
                         a.run / "audio", ka_dir, r4_dir)
    out = a.out or (a.run / "file_list.jsonl")
    make_list(recs, out, a.check_files)
    print(f"{out}: {counts(recs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
