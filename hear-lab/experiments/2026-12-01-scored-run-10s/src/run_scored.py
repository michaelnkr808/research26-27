#!/usr/bin/env python3
"""The model stage of the first scored run (PLAN.md section 3): MiDashengLM-Spatial on every rendered scene of the
scored batch, two inputs (two-ear, one-channel), every question and rotation of questions.py, one record per run.

The release's path, as in the bring-up: the model, its loader and its generate function are the release's own
(eval/utils.py of the authors' repo at the bring-up's pinned commit), through the bring-up's run_model.ReleaseModel,
imported. Each run is one generate call: one user turn, audio then text, no system message, greedy, float32, a fresh
conversation every time. A scene's two files are read once by the release's loader (resampled to 16 kHz; the
generator's one-channel file is the mean of the ears, mono, and the loader up-mixes it to two channels) and that array
is passed for each of the scene's runs.

Refuses (exit 2) until: config proposals_confirmed_by_lead is a date; the bring-up's pins hold (authors' repo commit,
demo manifest hash, torch and transformers versions, a CUDA device); the peak check (peak_check.py) has passed for this
generator output; the known-answer check at the scored level (known_answer_check.py, PLAN amendment 2026-12-02) has
passed for the same gain and scenes.jsonl. Exit 6: the release's loader clipped a test file with samples beyond 1.0 (PLAN S3: then the lead
decides on a shared gain). Every response is parsed by the vendored parser and by the release's own; the counts are in
run_summary.json (score.py turns a disagreement into INVALID).

Outputs under --out: questions.json (instances, not-asked tallies), runs.jsonl (one record per run, appended as it
goes, so a crash resumes with --resume), run_summary.json, loader_check.json, run_config.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import _paths  # noqa: F401
import midasheng_lib as ml  # noqa: E402
import questions as qs  # noqa: E402

SR_MODEL = 16000
INPUT_FILES = {"two_ear": "_two_ear.wav", "one_channel": "_one_channel.wav"}


def make_record(run: dict, response: str, vendored: str, release: str, gen_s: float) -> dict:
    letter = ml.to_letter(vendored)
    return {**run, "response": response, "vendored_parse": vendored, "release_parse": release,
            "parsers_agree": vendored == release, "letter": letter,
            "correct": letter is not None and f"<{letter}>" == run["answer_letter"], "gen_s": gen_s,
            "leading_letter": ml.leading_letter(response)}


def run_all(model, runs, gen_dir: Path, out: Path, max_new_tokens: int, done=frozenset(), say=print,
            gain_db=None) -> dict:
    """Every run, grouped by scene and input so each file is loaded once; records appended to out/runs.jsonl.
    gain_db: PLAN S3's one shared gain (None = none), applied to the loader's array of every file and recorded per run."""
    gain = 1.0 if gain_db is None else 10 ** (float(gain_db) / 20)
    by_scene = {}
    for r in runs:
        if r["run_id"] not in done:
            by_scene.setdefault((r["scene_uid"], r["input"]), []).append(r)
    n, n_diff, secs = 0, 0, []
    for (uid, inp), rs in sorted(by_scene.items()):
        n_ok = 0
        audio = model.load_audio(Path(gen_dir) / "clips" / f"{uid}{INPUT_FILES[inp]}")
        if gain_db is not None:
            audio = audio * gain                      # linear, so the same as scaling the file before the resample
        for r in rs:
            model.sync()
            t0 = time.perf_counter()
            resp = model.generate(audio, r["prompt"], max_new_tokens)
            model.sync()
            dt = time.perf_counter() - t0
            rec = make_record(r, resp, ml.parse_multi_choice_response(resp, r["options"]),
                              model.release_parse(resp, r["options"]), dt)
            rec["shared_gain_db"] = gain_db
            ml.jsonl_append(out / "runs.jsonl", rec)
            n += 1
            n_diff += int(not rec["parsers_agree"])
            n_ok += int(rec["correct"])
            secs.append(dt)
        say(f"[model] {uid} {inp}: {len(rs)} runs, {n_ok} correct")
    return {"n_runs": n, "n_parser_disagree": n_diff, "gen_s": ml.timing_stats(secs) if secs else None}


def loader_check(model, out: Path) -> dict:
    """PLAN S3: what the release's loader does with samples beyond 1.0. A 1 s two-channel 32-bit float file at 44.1 kHz
    with peak 2.0 is written and read back; if the result never exceeds 1.0 the loader clips (exit 6)."""
    t = np.arange(44100) / 44100.0
    x = np.stack([2.0 * np.sin(2 * np.pi * 300 * t), 1.5 * np.sin(2 * np.pi * 500 * t)], axis=1).astype(np.float32)
    p = out / "loader_check_peak2.wav"
    try:                                   # the release's environment has soundfile (its requirements), not scipy
        import soundfile as sf
        sf.write(str(p), x, 44100, subtype="FLOAT")
    except ImportError:                    # the Mac test interpreter has scipy, not soundfile
        from scipy.io import wavfile
        wavfile.write(str(p), 44100, x)
    y = np.asarray(model.load_audio(p))
    res = {"written_peak": 2.0, "read_shape": list(y.shape), "read_peak": float(np.abs(y).max()),
           "clips": bool(float(np.abs(y).max()) <= 1.0 + 1e-6)}
    (out / "loader_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def peaks_ok(out: Path, gen_dir: Path, gain_db=None) -> tuple:
    p = out / "peaks.json"
    if not p.is_file():
        return False, "peaks.json not found in --out: run peak_check.py first (RUN.md)"
    pk = json.loads(p.read_text(encoding="utf-8"))
    if Path(pk["gen_dir"]).resolve() != Path(gen_dir).resolve():
        return False, f"peaks.json is for {pk['gen_dir']}, not {gen_dir}"
    import peak_check
    if pk.get("scenes_jsonl_sha256") != peak_check.scenes_sha256(gen_dir):
        return False, "scenes.jsonl changed since the peak check (sha256 differs): run peak_check.py again"
    if pk.get("shared_gain_db") != gain_db:
        return False, (f"peaks.json was made with shared gain {pk.get('shared_gain_db')} dB, the config says {gain_db}: "
                       "run peak_check.py again")
    if not pk["pass"]:
        return False, "the peak check did not pass: the lead decides on a shared gain (PLAN S3)"
    return True, ""


def ka_ok(cfg: dict, out: Path, gain_db=None) -> tuple:
    """PLAN amendment 2026-12-02, part 2: the known-answer check at the scored level passed for this gain and these scenes."""
    if not (cfg.get("known_answer_check") or {}).get("required"):
        return True, ""
    p = out / "ka_check.json"
    if not p.is_file():
        return False, "ka_check.json not found in --out: run known_answer_check.py first (RUN.md)"
    k = json.loads(p.read_text(encoding="utf-8"))
    pk = json.loads((out / "peaks.json").read_text(encoding="utf-8"))
    if (k.get("scored_shared_gain_db") != gain_db or k.get("scenes_jsonl_sha256") != pk.get("scenes_jsonl_sha256")
            or k.get("scored_max_two_ear_after_gain") != pk.get("max_two_ear")):
        return False, "ka_check.json was made for another shared gain or another scenes.jsonl: run known_answer_check.py again"
    if not k.get("pass"):
        return False, f"the known-answer check at the scored level is {k.get('verdict')}, not PASS: the lead decides"
    return True, ""


def main(argv=None) -> int:
    import yaml
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=_paths.EXP / "config.yaml")
    ap.add_argument("--gen-dir", type=Path, required=True, help="the generator's output folder (scenes.jsonl, ground_truth/, clips/)")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--repo-dir", type=Path, required=True, help="clone of the authors' repo at the bring-up's pinned commit")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true", help="skip runs already in out/runs.jsonl (after a crash)")
    a = ap.parse_args(argv)

    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    bad = ml.gate_problems(cfg)
    if bad:
        print(f"REFUSED: config values not confirmed: {bad}", file=sys.stderr)
        return 2
    import peak_check
    try:
        gain_db, _gain = peak_check.shared_gain(cfg)
    except ValueError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    ok, why = peaks_ok(a.out, a.gen_dir, gain_db)
    if ok:
        ok, why = ka_ok(cfg, a.out, gain_db)
    if not ok:
        print(f"REFUSED: {why}", file=sys.stderr)
        return 2
    bcfg = yaml.safe_load((a.config.parent / cfg["model"]["bringup_config"]).read_text(encoding="utf-8"))
    pins = bcfg["pins"]["authors_repo"]
    man = a.repo_dir / pins["demo_manifest"]
    if hashlib.sha256(man.read_bytes()).hexdigest() != pins["demo_manifest_sha256"]:
        print("REFUSED: demo manifest sha256 differs from the bring-up's pin", file=sys.stderr)
        return 2
    commit = subprocess.run(["git", "-C", str(a.repo_dir), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if commit != pins["commit"]:
        print(f"REFUSED: the authors' repo is at {commit}, the bring-up pins {pins['commit']}", file=sys.stderr)
        return 2
    import torch
    import transformers
    got = {"torch": torch.__version__.split("+")[0], "transformers": transformers.__version__}
    want = bcfg["environment"]
    if got["torch"] != str(want["torch"]) or got["transformers"] != str(want["transformers"]):
        print(f"REFUSED: versions {got}, the bring-up pins torch {want['torch']}, transformers {want['transformers']}", file=sys.stderr)
        return 2
    if not torch.cuda.is_available():
        print("REFUSED: no CUDA device", file=sys.stderr)
        return 2

    gts = qs.load_scenes(a.gen_dir)
    built = qs.build_all(gts, cfg)
    a.out.mkdir(parents=True, exist_ok=True)
    done = set()
    if (a.out / "runs.jsonl").exists():
        if not a.resume:
            print("REFUSED: runs.jsonl exists; results are never overwritten (use --resume after a crash)", file=sys.stderr)
            return 2
        done = {r["run_id"] for r in ml.jsonl_read(a.out / "runs.jsonl")}
    (a.out / "questions.json").write_text(json.dumps({k: built[k] for k in ("instances", "not_asked", "n_instances_asked", "n_runs")},
                                                     indent=1, default=float), encoding="utf-8")
    print(f"[questions] {len(gts)} scenes, {built['n_instances_asked']} questions asked, {built['n_runs']} runs; "
          f"not asked: {built['not_asked']}", flush=True)
    (a.out / f"run_config{'_resume_' + time.strftime('%H%M%S') if done else ''}.json").write_text(json.dumps({
        "argv": sys.argv, "config": cfg, "bringup_pins": bcfg["pins"], "release_settings": bcfg["release_settings"],
        "versions": {**got, "python": sys.version, "numpy": np.__version__, "cuda": torch.version.cuda,
                     "platform": platform.platform()}, "gpu": torch.cuda.get_device_name(0),
        "authors_repo_commit": commit, "repo_commit": os.environ.get("REPO_COMMIT", "not set"),
        "n_scenes": len(gts), "n_runs": built["n_runs"], "resumed_after": len(done), "shared_gain_db": gain_db,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1, default=str), encoding="utf-8")

    import run_model as brm            # the bring-up's wrapper of the release's eval/utils.py
    model = brm.ReleaseModel(a.model_dir, a.repo_dir, bcfg["release_settings"]["dtype"])
    try:
        lc = loader_check(model, a.out)
        print(f"[loader] peak 2.0 written, {lc['read_peak']:.3f} read back: {'CLIPS' if lc['clips'] else 'no clipping'}", flush=True)
        if lc["clips"]:
            print("[stop] the release's loader clips samples beyond 1.0 (PLAN S3): no model run; the lead decides.", file=sys.stderr)
            return 6
        if gain_db is not None:
            print(f"[gain] shared gain {gain_db:+.2f} dB applied to every file after the loader (PLAN S3)", flush=True)
        res = run_all(model, built["runs"], a.gen_dir, a.out, int(cfg["model"]["max_new_tokens"]), done,
                      say=lambda s: print(s, flush=True), gain_db=gain_db)
    finally:
        try:
            model.close()
        except Exception:  # noqa: BLE001
            pass
    allrecs = ml.jsonl_read(a.out / "runs.jsonl")
    summ = {"n_runs_expected": built["n_runs"], "n_runs_recorded": len(allrecs), "this_session": res,
            "parser_check": {"n_checked": len(allrecs), "n_disagree": sum(1 for r in allrecs if not r["parsers_agree"])},
            "n_leading_letter_differs": sum(1 for r in allrecs if r["leading_letter"] != r["letter"]),
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (a.out / "run_summary.json").write_text(json.dumps(summ, indent=1, default=float), encoding="utf-8")
    print(f"[done] {len(allrecs)} of {built['n_runs']} runs; parser disagreements {summ['parser_check']['n_disagree']}", flush=True)
    return 0 if len(allrecs) == built["n_runs"] else 1


if __name__ == "__main__":
    sys.exit(main())
