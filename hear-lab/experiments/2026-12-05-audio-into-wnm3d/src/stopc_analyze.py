#!/usr/bin/env python3
"""Stop C, the reading: the stop rule on occluded steps along the paths (amendment 2026-12-05, change 2) and the
descriptive parts (the R1 level cue with indirect sound on and off; the paths' line-of-sight check; the enclosed
split; the re-render check against Step 2's batch). Writes RUN/summary.json (committed: counts and shares only) and
RUN/episode_table.csv (local: per episode). Runs on the machine after the renders, and again on the Mac on the
copied run (with --main-v1-cues, the local main-v1 cue table, for the re-render comparison of the R1 files).

The stop rule is applied by stopc_lib.rule_outcome to the two candidate renders (config stop_rule.candidates);
indirect_off is reported with the same numbers, outside the rule. Every reading is mechanical and printed; the
decisions it leads to are the owner's (S3-9 stays undecided here: the mesh-rule render is one of the compared renders).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import stopc_lib as lib  # noqa: E402
import stopc_paths as sp  # noqa: E402

RENDERS = ("indirect_on", "indirect_off", "mesh_rule")
BATCH_KEYS = ("n_steps", "n_los", "n_occluded", "n_counted", "n_correct", "n_occluded_correct")


def read_csv(p: Path) -> list:
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def share_block(n, k, idx, ci, bar=None) -> dict:
    pt = lib.pooled_share(n, k)
    iv = lib.bootstrap_interval(n, k, idx, ci) if pt is not None else None
    out = {"n_episodes": len(n), "n_steps": int(sum(n)), "n_correct": int(sum(k)), "share": pt, "ci": iv,
           "n_resamples_without_steps": lib.bootstrap_dropped(n, idx) if len(n) else 0}
    if bar is not None:
        out["outcome"] = lib.rule_outcome(pt, iv[1] if iv else None, bar)
    return out


def analyse_paths(run: Path, cfg: dict, s2cfg: dict, renders=RENDERS) -> tuple:
    sel = json.loads((run / "selection.json").read_text(encoding="utf-8"))
    ids = sel["selected"]
    min_lat = float(s2cfg["direction_check"]["min_lateral_deg"])
    sr = cfg["stop_rule"]
    steps = {v: {eid: sp.read_steps(run / "paths" / v, eid) for eid in ids} for v in renders}
    enclosed = {}
    for eid in ids:
        e = json.loads((run / "paths" / renders[0] / "episodes" / eid / "episode.json").read_text(encoding="utf-8"))
        enclosed[eid] = len(e["source_inside_other_boxes"]) > 0
    base = renders[0]
    for v in renders[1:]:
        for eid in ids:
            d = lib.check_same_path(steps[base][eid], steps[v][eid])
            if d:
                raise SystemExit(f"STOP: {v} and {base} differ on {eid}: {d}")
    masks_plain = {eid: lib.unit_mask(steps[base][eid], min_lat) for eid in ids}
    idx = lib.bootstrap_indices(len(ids), int(sr["n_boot"]), int(sr["boot_seed"]))
    out, table = {}, {eid: {"episode_id": eid, "order_position": sel["positions"][eid], "enclosed": enclosed[eid]}
                      for eid in ids}
    for v in renders:
        per = {}
        for set_name in ("plain_mesh", "own_los"):
            masks = masks_plain if set_name == "plain_mesh" else {e: lib.unit_mask(steps[v][e], min_lat) for e in ids}
            cnt = {e: lib.count_steps(steps[v][e], masks[e]) for e in ids}
            n = [cnt[e]["n"] for e in ids]
            k = [cnt[e]["correct"] for e in ids]
            bar = float(sr["bar"]) if (v in sr["candidates"] and set_name == sr["step_set"]) else None
            blk = share_block(n, k, idx, float(sr["ci"]), bar)
            blk["cue_kinds"] = {c: int(sum(cnt[e][c] for e in ids)) for c in ("right", "wrong", "no_cue")}
            for enc in (True, False):
                sub = [i for i, e in enumerate(ids) if enclosed[e] == enc]
                sidx = lib.bootstrap_indices(len(sub), int(sr["n_boot"]), int(sr["boot_seed"])) if sub else None
                blk["enclosed" if enc else "not_enclosed"] = (
                    share_block([n[i] for i in sub], [k[i] for i in sub], sidx, float(sr["ci"])) if sub else None)
            per[set_name] = blk
            for e in ids:
                table[e][f"{v}_{set_name}_n"] = cnt[e]["n"]
                table[e][f"{v}_{set_name}_correct"] = cnt[e]["correct"]
        # Step 2's line-of-sight measure (its pass bar's quantity), on this render's own test; descriptive here
        los_n = sum(1 for e in ids for s in steps[v][e] if s["counted"])
        los_k = sum(1 for e in ids for s in steps[v][e] if s["counted"] and s["correct"])
        per["line_of_sight_counted"] = {"n_steps": los_n, "n_correct": los_k, "share": (los_k / los_n) if los_n else None}
        out[v] = per
    outcomes = {v: out[v][sr["step_set"]].get("outcome") for v in sr["candidates"] if v in out}
    reading = lib.combined_reading(outcomes) if len(outcomes) == 2 else {"label": "incomplete", "text": "not every candidate render was read"}
    return {"selection": {k: sel[k] for k in ("n_selected", "n_scanned", "target", "cap", "reached_target",
                                               "failed_skipped")},
            "renders": out, "outcomes": outcomes, "reading": reading,
            "n_enclosed_episodes": sum(enclosed.values())}, list(table.values())


def batch_check(run: Path, cfg: dict) -> dict:
    """The first 12 episodes of the indirect_on render against Step 2's committed batch1-v1 tallies (descriptive: the
    library's indirect rays may not repeat exactly)."""
    import step2lib as s2
    p = Path(sp.EXP) / cfg["step2"]["batch1_records"]
    if s2.sha256_file(p) != cfg["step2"]["batch1_records_sha256"]:
        raise SystemExit("REFUSED: batch1-v1 records differ from config")
    old = {json.loads(l)["episode_id"]: json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}
    new = {}
    rp = run / "paths" / "indirect_on" / "episode_records.jsonl"
    for l in rp.read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            new[r["episode_id"]] = r
    same, diffs = 0, {}
    for eid, o in old.items():
        if eid not in new:
            diffs[eid] = "not rendered"
            continue
        d = {k: (o[k], new[eid][k]) for k in BATCH_KEYS if o[k] != new[eid][k]}
        if d:
            diffs[eid] = d
        else:
            same += 1
    return {"n_batch": len(old), "n_identical_tallies": same, "differences": diffs}


def analyse_r1(run: Path, cfg: dict, main_v1_cues: Path | None) -> dict:
    r = cfg["r1"]
    rows = {v: read_csv(run / "r1" / v / "cues" / "r1_cues.csv") for v in r["variants"]}
    uids = None
    for v, rr in rows.items():
        u = [x["uid"] for x in rr]
        if uids is None:
            uids = u
        elif u != uids:
            raise SystemExit("STOP: the two R1 cue tables list different files")
    summ = {v: lib.ild_summary(rr, float(r["lateral_exclude_deg"]), r["ild_column"]) for v, rr in rows.items()}
    reading = lib.ild_reading(summ["indirect_on"].get("median_abs_db"), summ["indirect_off"].get("median_abs_db"),
                              float(r["ratio_clearly_larger"]))
    out = {"n_files": len(uids or []), "by_variant": summ, "reading": reading}
    if main_v1_cues is not None:
        old = {x["uid"]: x for x in read_csv(main_v1_cues)}
        d = [abs(float(x[r["ild_column"]]) - float(old[x["uid"]][r["ild_column"]])) for x in rows["indirect_on"]]
        out["rerender_vs_main_v1"] = {"n": len(d), "max_abs_diff_db": max(d) if d else None,
                                      "n_equal_to_4_decimals": sum(x < 5e-5 for x in d)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--renders", default=",".join(RENDERS), help="dry pass only: a subset, first one the base")
    ap.add_argument("--no-r1", action="store_true", help="dry pass only")
    ap.add_argument("--no-batch-check", action="store_true", help="dry pass only")
    ap.add_argument("--main-v1-cues", type=Path, default=None)
    ap.add_argument("--summary-name", default="summary.json")
    a = ap.parse_args(argv)
    cfg = sp.load_cfg(a.config)
    s2cfg, _order = sp.load_step2(cfg)
    dry = a.renders != ",".join(RENDERS) or a.no_r1 or a.no_batch_check
    if dry and a.summary_name == "summary.json":
        raise SystemExit("REFUSED: --renders, --no-r1 and --no-batch-check are for dry passes; give another --summary-name")
    import os
    import step2lib as s2
    cfg_path = Path(a.config) if a.config else sp.EXP / "config-stopc.yaml"
    out_p = a.run / a.summary_name
    if out_p.exists():
        raise SystemExit(f"{out_p} exists; results are never overwritten (use --summary-name for the Mac's reading)")
    renders = tuple(x for x in a.renders.split(",") if x)
    paths, table = analyse_paths(a.run, cfg, s2cfg, renders)
    summary = {"what": "stop C, Step 3 (config-stopc.yaml); counts and shares only",
               "config_sha256": s2.sha256_file(cfg_path), "argv": sys.argv, "dry_pass": bool(dry),
               "repo_commit": os.environ.get("REPO_COMMIT", "not set"), "paths": paths,
               "reference_step2": cfg["stop_rule"]["reference_step2"],
               "batch_check": None if a.no_batch_check else batch_check(a.run, cfg),
               "r1": None if a.no_r1 else analyse_r1(a.run, cfg, a.main_v1_cues),
               "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out_p.write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
    tp = a.run / (a.summary_name.replace(".json", "") + "_episode_table.csv")
    with open(tp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0].keys()) if table else ["episode_id"])
        w.writeheader()
        w.writerows(table)
    for v, per in paths["renders"].items():
        b = per[cfg["stop_rule"]["step_set"]]
        ci = "none" if not b["ci"] else f"[{b['ci'][0]:.3f}, {b['ci'][1]:.3f}]"
        print(f"[stop rule] {v}: {b['n_correct']} of {b['n_steps']} occluded steps correct over {b['n_episodes']} episodes, "
              f"share {b['share'] if b['share'] is None else round(b['share'], 3)}, 95 % {ci}, outcome {b.get('outcome', 'reported only')}")
    print(f"[stop rule] reading: {paths['reading']['label']}: {paths['reading']['text']}")
    if summary["r1"]:
        print(f"[r1] {summary['r1']['reading']}")
    print(f"[done] {out_p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
