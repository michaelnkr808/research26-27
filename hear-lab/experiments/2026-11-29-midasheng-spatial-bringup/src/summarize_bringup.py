#!/usr/bin/env python3
"""Collect the four parts' results of one run into summary.json and print the verdict lines (PLAN.md).

  python summarize_bringup.py --run-dir <results/<run>>

Reads (written by run_model.py and the release's STAR-Bench scripts): demo/demo_summary.json,
known_answer/ka_summary.json, starbench/standard/sr/performance.json, starbench/lrswap/lrswap_runs.jsonl.report.json,
cost/cost.json. A missing part is reported as NOT_RUN. Writes starbench/starbench_summary.json and summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))

import midasheng_lib as ml  # noqa: E402


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def main(argv=None) -> int:
    import yaml

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=EXP / "config.yaml")
    ap.add_argument("--run-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    r = a.run_dir
    demo = load(r / "demo" / "demo_summary.json")
    ka = load(r / "known_answer" / "ka_summary.json")
    perf = load(r / "starbench" / "standard" / "sr" / "performance.json")
    lrswap = load(r / "starbench" / "lrswap" / "lrswap_runs.jsonl.report.json")
    cost = load(r / "cost" / "cost.json")

    sbv = None
    if perf:
        sbv = ml.starbench_verdict(perf, cfg["part1b"]["published"], float(cfg["part1b"]["tolerance_points"]))
        sbv["lrswap_report_total"] = (lrswap or {}).get("Total")
        sbv["published_channel_swap_acr"] = cfg["part1b"]["published"]["channel_swap_acr"]
        (r / "starbench").mkdir(exist_ok=True)
        (r / "starbench" / "starbench_summary.json").write_text(json.dumps(sbv, indent=2, default=float), encoding="utf-8")
    p1 = ml.part1_verdict(demo, sbv, bool(cfg["part1b"]["enabled"]))
    kav = (ka or {}).get("verdict")
    summary = {"part1": p1, "part1a": demo, "part1b": sbv, "part2": ka, "part3": cost}
    (r / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")

    print(f"Part 1 (reproduce from the release): {p1['verdict']} (1A {p1['1A']}, 1B {p1['1B']})")
    if demo:
        print(f"  1A: {demo['n_match_authors']} of {demo['n_closed_choice']} closed-choice demo items match the authors' option "
              f"(bar {demo['min_share']:.2f}); {demo['n_correct_vs_truth']} correct against the ground truth")
    if sbv:
        print(f"  1B: STAR-Bench spatial AA {sbv['aa']:.2f} (published {sbv['published_aa']}), ACR {sbv['acr']:.2f} "
              f"(published {sbv['published_acr']}), tolerance {sbv['tolerance_points']} points: {sbv['verdict']}")
    if ka:
        v = kav["verdict"] if isinstance(kav, dict) else kav
        sh = {c: round(t["share_correct"], 3) for c, t in ka["tally"].items()}
        print(f"Part 2 (known-answer on our renders): {v}; shares of runs correct {sh}")
    else:
        print("Part 2: NOT_RUN")
    if cost:
        for dt, res in cost["dtypes"].items():
            if "error" in res:
                print(f"Part 3 {dt}: error {res['error']}")
                continue
            for L, x in res["lengths"].items():
                print(f"Part 3 {dt} {L:>4} s: median {x['seconds']['median_s']:.2f} s per clip, peak {x['peak_allocated_bytes'] / 2**30:.1f} GiB ({res['gpu']})")
    else:
        print("Part 3: NOT_RUN")
    return 0


if __name__ == "__main__":
    sys.exit(main())
