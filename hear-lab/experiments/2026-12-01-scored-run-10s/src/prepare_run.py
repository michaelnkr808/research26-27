#!/usr/bin/env python3
"""Before the render (RUN.md): the scene generator's config for this run, and the clip check.

  gen-config --out FILE   The generator's config.yaml with only this run's overrides (config.yaml generator.overrides;
                          any other key refuses) and clip_list pointing to this run's clips.yaml. Refuses until
                          proposals_confirmed_by_lead is a date and every clip sha256 is filled in.
  clip-check --clips-root DIR --out FILE
                          Loads every clip with the generator's own loader (sha256 checked, mono, 44.1 kHz, RMS
                          normalised), measures its length, quiet share and longest quiet stretch (looped, wrap-around:
                          scenelib.longest_quiet_stretch_s), applies the clip rule (under max_quiet_stretch_s), checks one
                          speech clip per speaker, and stops (exit 3) if fewer than clip_check.min_nonspeech_classes
                          non-speech classes keep a clip (PLAN section 2: the lead decides). Writes the record.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter
from pathlib import Path

import _paths  # noqa: F401
import midasheng_lib as ml  # noqa: E402

ALLOWED = {"batch": {"name", "purpose", "pairs_per_scenario", "scene_walk", "min_pairs_to_render", "max_pair_indices"},
           "clip_rules": {"max_quiet_stretch_s", "c_hard_class", "c_allow_repeated_clip"},
           "audibility": {"min_nonquiet_per_interval_s", "windows_s"}}


def unfilled(clip_list: dict) -> list:
    return [c["id"] for c in clip_list["clips"] if str(c.get("sha256", "")).startswith("FILL")]


def merged_generator_config(cfg: dict, exp: Path) -> dict:
    import yaml
    g = yaml.safe_load((exp / cfg["generator"]["config"]).read_text(encoding="utf-8"))
    out = copy.deepcopy(g)
    for sec, vals in cfg["generator"]["overrides"].items():
        if sec not in ALLOWED:
            raise ValueError(f"override section {sec!r} not allowed")
        bad = set(vals) - ALLOWED[sec]
        if bad:
            raise ValueError(f"override keys {sorted(bad)} in {sec!r} not allowed")
        out[sec] = dict(out.get(sec) or {}, **copy.deepcopy(vals))
    out["sound"] = dict(out["sound"], clip_list=str((exp / cfg["clip_list"]).resolve()))
    if out["batch"]["purpose"] != cfg["batch_purpose"] or int(out["batch"]["pairs_per_scenario"]) != int(cfg["pairs_per_scenario"]) \
            or int(out["batch"]["min_pairs_to_render"]) != int(cfg["min_pairs"]):
        raise ValueError("generator overrides disagree with this run's batch_purpose, pairs_per_scenario or min_pairs")
    return out


def clip_check(cfg: dict, gcfg: dict, clips_root: Path) -> dict:
    import generate_scenes as gs
    sr = int(gcfg["rlr"]["sample_rate_hz"])
    clip_list = Path(gcfg["sound"]["clip_list"])
    clips, info, problems = gs.load_clips(clip_list, clips_root, sr, float(gcfg["sound"]["loudness"]["target_dbfs"]),
                                          gcfg["batch"]["purpose"])
    import yaml
    entries = {e["id"]: e for e in yaml.safe_load(clip_list.read_text(encoding="utf-8"))["clips"]}
    lim = float(gcfg["clip_rules"]["max_quiet_stretch_s"])
    rows = []
    for c, i in zip(clips, info):
        rows.append({"id": c.clip_id, "class": c.cls, "speaker": entries[c.clip_id].get("speaker"),
                     "duration_s": i["samples"] / sr, "quiet_share": i["share_of_10ms_frames_below_minus40db"],
                     "longest_quiet_stretch_s": c.longest_quiet_s, "passes": c.longest_quiet_s < lim,
                     "lead_mac_longest_quiet_s": entries[c.clip_id].get("lead_mac_longest_quiet_s")})
    sp = cfg["clip_check"]["speech_class"]
    speakers = Counter(r["speaker"] for r in rows if r["class"] == sp)
    if any(v > 1 for v in speakers.values()) or None in speakers:
        problems.append(f"speech clips must have one distinct speaker each: {dict(speakers)}")
    kept = Counter(r["class"] for r in rows if r["passes"])
    nonspeech = sorted(k for k in kept if k != sp)
    flips = [r["id"] for r in rows if r["lead_mac_longest_quiet_s"] is not None and
             (float(r["lead_mac_longest_quiet_s"]) < lim) != r["passes"]]
    return {"problems": problems, "clips": rows, "max_quiet_stretch_s": lim, "kept_per_class": dict(kept),
            "failed": [r["id"] for r in rows if not r["passes"]], "nonspeech_classes_kept": nonspeech,
            "min_nonspeech_classes": int(cfg["clip_check"]["min_nonspeech_classes"]),
            "enough_classes": len(nonspeech) >= int(cfg["clip_check"]["min_nonspeech_classes"]),
            "differs_from_lead_mac_measure": flips}


def main(argv=None) -> int:
    import yaml
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=_paths.EXP / "config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen-config")
    g.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("clip-check")
    c.add_argument("--gen-config", type=Path, required=True)
    c.add_argument("--clips-root", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    exp = a.config.parent
    bad = ml.gate_problems(cfg)
    if bad:
        print(f"REFUSED: config values not confirmed: {bad}", file=sys.stderr)
        return 2
    cl = yaml.safe_load((exp / cfg["clip_list"]).read_text(encoding="utf-8"))
    if unfilled(cl):
        print(f"REFUSED: sha256 not filled in for {len(unfilled(cl))} clips (RUN.md step 0b): {unfilled(cl)[:5]} ...", file=sys.stderr)
        return 2
    if a.cmd == "gen-config":
        if a.out.exists():
            print(f"REFUSED: {a.out} exists", file=sys.stderr)
            return 2
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(yaml.safe_dump(merged_generator_config(cfg, exp), sort_keys=False), encoding="utf-8")
        print(f"[gen-config] wrote {a.out}")
        return 0
    gcfg = yaml.safe_load(a.gen_config.read_text(encoding="utf-8"))
    if gcfg != merged_generator_config(cfg, exp):
        print("REFUSED: --gen-config is not this run's merged generator config", file=sys.stderr)
        return 2
    r = clip_check(cfg, gcfg, a.clips_root)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(r, indent=1, default=float), encoding="utf-8")
    print(f"[clip-check] {len(r['clips'])} clips; fail the {r['max_quiet_stretch_s']} s rule: {r['failed']}")
    print(f"[clip-check] kept per class: {r['kept_per_class']}; non-speech classes kept: {len(r['nonspeech_classes_kept'])}")
    if r["differs_from_lead_mac_measure"]:
        print(f"[clip-check] pass/fail differs from the lead's Mac measurement for: {r['differs_from_lead_mac_measure']}")
    if r["problems"]:
        print("REFUSED: " + "; ".join(r["problems"]), file=sys.stderr)
        return 2
    if not r["enough_classes"]:
        print(f"[stop] fewer than {r['min_nonspeech_classes']} non-speech classes keep a clip: the lead decides (PLAN section 2).",
              file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
