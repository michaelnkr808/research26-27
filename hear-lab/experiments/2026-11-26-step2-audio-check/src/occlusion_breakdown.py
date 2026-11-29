"""Breakdown of the occluded (no line of sight) steps of a Step 2 run, descriptive only (no bar).

Asked by the planning lead on 2026-11-29: of the steps behind obstacles, how many give no cue and how many point to
the wrong side, and is the source inside another object's box in most of them? Reads the local-only per-step records
(render/episodes/<id>/steps.jsonl and episode.json); prints counts only (no coordinates).

Usage: python src/occlusion_breakdown.py results/<run>/render
"""
import collections
import json
import statistics
import sys
from pathlib import Path

SR = 44100.0
C = 343.0
MIN_LATERAL_DEG = 20.0


def main(render_dir: str) -> int:
    rows = []
    for d in sorted((Path(render_dir) / "episodes").iterdir()):
        e = json.loads((d / "episode.json").read_text())
        enclosed = len(e["source_inside_other_boxes"]) > 0
        for line in (d / "steps.jsonl").read_text().splitlines():
            s = json.loads(line)
            if s["los"]:
                continue
            lateral = abs(s["lateral_deg"]) >= MIN_LATERAL_DEG
            cue = s["cue_side"]
            kind = "no_cue" if cue == 0 else ("right" if cue == s["true_side"] else "wrong")
            delay_ms = None if s.get("onset_index") is None else 1000 * (s["onset_index"] / SR - s["distance_m"] / C)
            rows.append((enclosed, lateral, kind, delay_ms))
    print(f"occluded steps: {len(rows)}")
    cnt = collections.Counter((r[0], r[1], r[2]) for r in rows)
    for enc in (True, False):
        for lat in (True, False):
            sub = {k[2]: v for k, v in cnt.items() if k[0] == enc and k[1] == lat}
            print(f"source {'inside another box' if enc else 'not enclosed      '} | lateral {'>=' if lat else '< '}{MIN_LATERAL_DEG:.0f} deg | "
                  f"n {sum(sub.values()):4d} | right {sub.get('right', 0):4d} wrong {sub.get('wrong', 0):4d} no cue {sub.get('no_cue', 0):4d}")
    print("onset minus straight-line travel time (ms), lateral >= 20 deg: median [10th, 90th percentile]")
    for enc in (True, False):
        for kind in ("right", "wrong", "no_cue"):
            ds = sorted(r[3] for r in rows if r[0] == enc and r[1] and r[2] == kind and r[3] is not None)
            if ds:
                print(f"  {'enclosed' if enc else 'not enclosed'} {kind:7s}: {statistics.median(ds):6.2f} "
                      f"[{ds[len(ds) // 10]:6.2f}, {ds[9 * len(ds) // 10]:6.2f}] n {len(ds)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
