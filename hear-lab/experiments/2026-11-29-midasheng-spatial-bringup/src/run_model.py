#!/usr/bin/env python3
"""Run the MiDashengLM-Spatial parts that need the model (PLAN.md): Part 1A (the repo's worked examples), Part 2
scoring (the known-answer clips rendered by render_known_answer.py), Part 3 (inference cost).

Runs on the rented GPU machine in the release's environment (Python 3.13, torch 2.8.0, transformers 4.57.6; see RUN.md).
The model and the generate function are the release's own: this script imports eval/utils.py (load_model, load_audio,
generate) from a clone of the authors' repo at the pinned commit, so the input handling is theirs, not ours. Part 1B
(STAR-Bench) is the authors' scripts run unchanged from RUN.md; summarize_bringup.py reads their score file.

Stages run in this order and the script stops after 1A when it is not PASS (exit 5): the model or the setup is not
behaving as released, so the later numbers would not be readable; the lead decides. Every stage refuses to overwrite
an existing output folder.

Outputs under --out: demo/{demo_results.jsonl, demo_summary.json}, known_answer/{ka_runs.jsonl (local), ka_runs.csv,
ka_summary.json} (next to the clips render_known_answer.py wrote there), cost/cost.json, run_config.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))

import midasheng_lib as ml  # noqa: E402

SR_MODEL = 16000


# ----------------------------------------------------------------------------- the real model (release's own code)
class ReleaseModel:
    """The release's eval/utils.py functions on one loaded model. Needs torch, the model and the clone of the repo."""

    def __init__(self, model_dir: Path, repo_dir: Path, dtype_name: str):
        sys.path.insert(0, str(repo_dir))
        import torch
        from eval import utils as release_utils            # eval/utils.py of the authors' repo (pinned commit)
        self.torch, self.ru, self.dtype_name = torch, release_utils, dtype_name
        self.model, self.processor, self.device = release_utils.load_model(str(model_dir), dtype=getattr(torch, dtype_name))

    def load_audio(self, path) -> np.ndarray:
        return self.ru.load_audio(str(path))                # (2, T) float32 at 16 kHz, the release's loader

    def generate(self, audio, text: str, max_new_tokens: int) -> str:
        return self.ru.generate(audio, text, self.model, self.processor, self.device, max_new_tokens=max_new_tokens)

    def count_tokens(self, text: str) -> int:
        return len(self.processor.tokenizer(text)["input_ids"])

    def release_parse(self, response: str, options) -> str:
        from eval.starbench.eval import parse_multi_choice_response
        return parse_multi_choice_response(response, list(options))

    def sync(self):
        self.torch.cuda.synchronize()

    def reset_peak(self):
        self.torch.cuda.reset_peak_memory_stats()

    def peak_bytes(self) -> int:
        return int(self.torch.cuda.max_memory_allocated())

    def allocated_bytes(self) -> int:
        return int(self.torch.cuda.memory_allocated())

    def gpu_name(self) -> str:
        return str(self.torch.cuda.get_device_name(0))

    def close(self):
        import gc
        del self.model
        gc.collect()
        self.torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- stages
def timed_generate(model, audio, text: str, max_new_tokens: int):
    model.sync()
    t0 = time.perf_counter()
    out = model.generate(audio, text, max_new_tokens)
    model.sync()
    return out, time.perf_counter() - t0


def level_dbfs(x: np.ndarray) -> float:
    r = float(np.sqrt(np.mean(np.square(np.asarray(x, dtype=np.float64)))))
    return 20.0 * np.log10(r) if r > 0 else float("-inf")


def stage_demo(model, cfg: dict, repo_dir: Path, out: Path) -> dict:
    d = out / "demo"
    if d.exists():
        raise FileExistsError(f"{d} exists; results are never overwritten")
    d.mkdir(parents=True)
    manifest = Path(repo_dir) / cfg["pins"]["authors_repo"]["demo_manifest"]
    items = ml.jsonl_read(manifest)
    if len(items) != int(cfg["part1a"]["expected_items"]):
        raise RuntimeError(f"demo manifest has {len(items)} items, expected {cfg['part1a']['expected_items']}")
    rows = []
    for item in items:
        path = manifest.parent / item["filename"]
        arr = model.load_audio(path)
        resp, secs = timed_generate(model, str(path), item["prompt"], int(cfg["release_settings"]["max_new_tokens"]["demo"]))
        row = ml.demo_row(item, resp)
        row.update({"gen_s": secs, "gen_s_includes_file_load": True, "audio_s": arr.shape[-1] / SR_MODEL, "level_dbfs": level_dbfs(arr),
                    "level_dbfs_ch0": level_dbfs(arr[0]), "level_dbfs_ch1": level_dbfs(arr[1]),
                    "n_audio_tokens": ml.n_audio_tokens(arr.shape[-1])})
        rows.append(row)
        ml.jsonl_append(d / "demo_results.jsonl", row)
        print(f"[demo] {item['filename']}: {'match' if row.get('match_authors') else ('open' if not row['closed_choice'] else 'DIFFERENT')}", flush=True)
    summ = ml.demo_verdict(rows, float(cfg["part1a"]["min_share_match_authors"]), int(cfg["part1a"]["expected_closed_choice"]))
    summ["gen_s"] = ml.timing_stats([r["gen_s"] for r in rows])        # includes the release's file load (path form), demo only
    summ["channel_level_check"] = ml.channel_level_check(rows)         # reported, no bar
    (d / "demo_summary.json").write_text(json.dumps(summ, indent=2, default=float), encoding="utf-8")
    print(f"[demo] verdict {summ['verdict']}: {summ['n_match_authors']} of {summ['n_closed_choice']} closed-choice items match the authors' option", flush=True)
    return summ


def stage_known_answer(model, cfg: dict, clips_dir: Path, out: Path, gain_db=None) -> dict:
    """gain_db (None = none, the bring-up's own run): one shared gain on every clip's loaded arrays, both files, before the
    three conditions are made. Added for the scored run's known-answer check at the scored level (its PLAN amendment
    2026-12-02, part 2); recorded in every run record and in ka_summary.json."""
    p2 = cfg["part2"]
    gain = 1.0 if gain_db is None else 10 ** (float(gain_db) / 20)
    d = out / "known_answer"                      # render_known_answer.py wrote its files here; this stage adds its own
    if (d / "ka_summary.json").exists() or (d / "ka_runs.jsonl").exists():
        raise FileExistsError(f"{d} already holds known-answer results; they are never overwritten")
    d.mkdir(parents=True, exist_ok=True)
    with open(Path(clips_dir) / "clips.csv", encoding="utf-8", newline="") as fh:
        clips = list(csv.DictReader(fh))
    if not clips:
        raise RuntimeError("clips.csv is empty")
    options = list(p2["options"])
    runs, n_parse, n_parse_diff, n_lead_diff = [], 0, 0, 0
    for c in clips:
        clip = {"clip_id": c["clip_id"], "scene": c["scene"], "position_index": int(c["position_index"]),
                "azimuth_deg": float(c["azimuth_deg"]), "true_side": c["true_side"]}
        two = model.load_audio(Path(clips_dir) / "clips" / f"{c['clip_id']}_two_ear.wav")
        mono = model.load_audio(Path(clips_dir) / "clips" / f"{c['clip_id']}_one_channel.wav")
        if gain_db is not None:
            two, mono = two * gain, mono * gain            # linear, so the same as scaling the files before the resample
        for cond in ml.CONDITIONS:
            audio = ml.make_condition(two, mono, cond)
            truth = ml.run_truth(clip["true_side"], cond)
            answer_text = options[0] if truth == ml.LEFT else options[1]
            for r in range(int(p2["rotations"])):
                rot = ml.rotate_options(options, answer_text, r)
                prompt = ml.build_prompt(p2["question"], rot["options"])
                resp, secs = timed_generate(model, audio, prompt, int(p2["max_new_tokens"]))
                rec = ml.ka_run_record(clip, cond, rot, resp)
                theirs = model.release_parse(resp, rot["options"])
                n_parse += 1
                n_parse_diff += int(theirs != ml.parse_multi_choice_response(resp, rot["options"]))
                lead_differs = rec["letter"] != ml.to_letter(theirs)     # scoring takes a leading letter first; log where it differs
                n_lead_diff += int(lead_differs)
                rec.update({"gen_s": secs, "prompt": prompt, "release_parse": theirs, "leading_letter_differs_from_release_parse": lead_differs,
                            "shared_gain_db": gain_db})
                runs.append(rec)
                ml.jsonl_append(d / "ka_runs.jsonl", rec)
        print(f"[known-answer] {clip['clip_id']}: " + " ".join(
            f"{cond}={sum(1 for x in runs if x['clip_id'] == clip['clip_id'] and x['condition'] == cond and x['correct'])}/{p2['rotations']}"
            for cond in ml.CONDITIONS), flush=True)
    tally = ml.ka_tally(runs)
    verdict = ml.ka_verdict(tally, p2["bar"])
    if n_parse_diff:
        verdict = {"verdict": "INVALID", "reason": f"the vendored parser and the release's disagree on {n_parse_diff} of {n_parse} responses", "was": verdict}
    summ = {"verdict": verdict, "tally": tally, "parser_check": {"n_checked": n_parse, "n_different": n_parse_diff, "n_leading_letter_differs_from_release_parse": n_lead_diff},
            "n_clips": len(clips), "n_runs": len(runs), "gen_s_10s_clips": ml.timing_stats([r["gen_s"] for r in runs]),
            "shared_gain_db": gain_db, "shared_gain_linear": gain}
    with open(d / "ka_runs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["clip_id", "scene", "position_index", "azimuth_deg", "condition", "rotate_id", "options", "truth", "letter",
                    "pred", "unparsed", "correct", "gen_s", "response"])
        for r in runs:
            w.writerow([r["clip_id"], r["scene"], r["position_index"], r["azimuth_deg"], r["condition"], r["rotate_id"],
                        "|".join(r["options"]), r["truth"], r["letter"], r["pred"], r["unparsed"], r["correct"],
                        f"{r['gen_s']:.4f}", r["response"].replace("\n", " ")])
    (d / "ka_summary.json").write_text(json.dumps(summ, indent=2, default=float), encoding="utf-8")
    sh = {c: tally[c]["share_correct"] for c in tally}
    print(f"[known-answer] verdict {verdict['verdict']}; shares of runs correct: {sh}", flush=True)
    return summ


def cost_for_model(model, cfg: dict, base_clip_16k: np.ndarray) -> dict:
    p2, p3 = cfg["part2"], cfg["part3"]
    options = list(p2["options"])
    rot = ml.rotate_options(options, options[0], int(p3["prompt_rotation"]))
    prompt = ml.build_prompt(p2["question"], rot["options"])
    res = {"gpu": model.gpu_name(), "weights_allocated_bytes": model.allocated_bytes(), "lengths": {}}
    for L in p3["lengths_s"]:
        audio = ml.tile_to_duration(base_clip_16k, SR_MODEL, float(L))
        model.reset_peak()
        for _ in range(int(p3["warmup"])):
            timed_generate(model, audio, prompt, int(p2["max_new_tokens"]))
        secs, ntok = [], []
        for _ in range(int(p3["repeats"])):
            out, s = timed_generate(model, audio, prompt, int(p2["max_new_tokens"]))
            secs.append(s)
            ntok.append(model.count_tokens(out))
        res["lengths"][str(L)] = {"audio_s": float(L), "n_audio_tokens": ml.n_audio_tokens(audio.shape[-1]),
                                  "tiled_from_10s_clip": float(L) != float(p2["clip_duration_s"]),
                                  "seconds": ml.timing_stats(secs), "new_tokens_per_run": ntok,
                                  "peak_allocated_bytes": model.peak_bytes()}
        print(f"[cost] {res['gpu']} {L:>4} s: median {res['lengths'][str(L)]['seconds']['median_s']:.2f} s, "
              f"peak {model.peak_bytes() / 2**30:.1f} GiB", flush=True)
    return res


def main(argv=None) -> int:
    import yaml

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=EXP / "config.yaml")
    ap.add_argument("--model-dir", type=Path, required=True, help="snapshot of the pinned revision (RUN.md step 3)")
    ap.add_argument("--repo-dir", type=Path, required=True, help="clone of the authors' repo at the pinned commit")
    ap.add_argument("--clips-dir", type=Path, required=True, help="render_known_answer.py output folder")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stages", default="demo,ka,cost")
    ap.add_argument("--ka-gain-db", type=float, default=None,
                    help="one shared gain in dB on every known-answer clip (stage ka alone); the scored run's check, its PLAN amendment 2026-12-02")
    a = ap.parse_args(argv)
    if a.ka_gain_db is not None and ([s for s in a.stages.split(",") if s] != ["ka"] or not np.isfinite(a.ka_gain_db)):
        print("REFUSED: --ka-gain-db needs --stages ka alone and a finite number", file=sys.stderr)
        return 2

    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    pend = ml.gate_problems(cfg)
    if pend:
        print(f"REFUSED: config values not confirmed: {pend}", file=sys.stderr)
        return 2
    import hashlib
    man = a.repo_dir / cfg["pins"]["authors_repo"]["demo_manifest"]
    if hashlib.sha256(man.read_bytes()).hexdigest() != cfg["pins"]["authors_repo"]["demo_manifest_sha256"]:
        print("REFUSED: demo manifest sha256 differs from the config (wrong commit of the authors' repo?)", file=sys.stderr)
        return 2
    import torch
    import transformers
    want = cfg["environment"]
    got = {"torch": torch.__version__.split("+")[0], "transformers": transformers.__version__}
    if got["torch"] != want["torch"] or got["transformers"] != want["transformers"]:
        print(f"REFUSED: versions {got}, config wants torch {want['torch']}, transformers {want['transformers']}", file=sys.stderr)
        return 2
    if not torch.cuda.is_available():
        print("REFUSED: no CUDA device", file=sys.stderr)
        return 2
    stages = [s for s in a.stages.split(",") if s]
    a.out.mkdir(parents=True, exist_ok=True)
    rc = a.out / "run_config.json"
    if rc.exists():
        rc = a.out / f"run_config_{time.strftime('%H%M%S')}.json"
    try:
        commit = subprocess.run(["git", "-C", str(a.repo_dir), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = "unknown"
    if commit != cfg["pins"]["authors_repo"]["commit"]:
        print(f"REFUSED: the authors' repo is at {commit}, config pins {cfg['pins']['authors_repo']['commit']}", file=sys.stderr)
        return 2
    rc.write_text(json.dumps({
        "argv": sys.argv, "stages": stages, "config": cfg, "versions": {**got, "python": sys.version, "numpy": np.__version__,
                                                                          "cuda": torch.version.cuda, "platform": platform.platform()},
        "gpu": torch.cuda.get_device_name(0), "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory,
        "authors_repo_commit": commit, "repo_commit": os.environ.get("REPO_COMMIT", "not set"), "ka_gain_db": a.ka_gain_db,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=2, default=str), encoding="utf-8")

    rs = cfg["release_settings"]
    model = ReleaseModel(a.model_dir, a.repo_dir, rs["dtype"])
    code = 0
    try:
        if "demo" in stages:
            s = stage_demo(model, cfg, a.repo_dir, a.out)
            if s["verdict"] != "PASS":
                print("[stop] Part 1A is not PASS: the model does not behave as released. Parts 2 and 3 are not run. Tell the lead.", file=sys.stderr)
                return 5
        if "ka" in stages:
            stage_known_answer(model, cfg, a.clips_dir, a.out, gain_db=a.ka_gain_db)
        if "cost" in stages:
            cd = a.out / "cost"
            if cd.exists():
                raise FileExistsError(f"{cd} exists; results are never overwritten")
            cd.mkdir(parents=True)
            first = sorted(Path(a.clips_dir, "clips").glob("*_two_ear.wav"))[0]
            base = model.load_audio(first)
            result = {"base_clip": first.name.rsplit("_two_ear", 1)[0], "dtypes": {}}
            for dt in cfg["part3"]["dtypes"]:
                try:
                    if dt != rs["dtype"]:
                        model.close()
                        model = ReleaseModel(a.model_dir, a.repo_dir, dt)
                    result["dtypes"][dt] = cost_for_model(model, cfg, base)
                except Exception as e:                      # a bfloat16 failure is a result, not hidden
                    result["dtypes"][dt] = {"error": f"{type(e).__name__}: {e}"}
                    print(f"[cost] {dt} failed: {e}", file=sys.stderr, flush=True)
            (cd / "cost.json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    finally:
        try:
            model.close()
        except Exception:
            pass
    return code


if __name__ == "__main__":
    sys.exit(main())
