#!/usr/bin/env python3
"""End-to-end dry pass on the Mac (no model, no rental): the committed listen-v1 ground truth of the scene generator
goes through questions.py, then made-up responses, then run_scored.make_record (both parsers), then score.py, and every
verdict path is reached. Stand-ins, named here and never used for results:
- the responses are written by fixed policies below (an "oracle" that answers the truth, and variants that answer
  wrong on purpose); they are not model answers;
- the release's own parser cannot be imported on the Mac (no clone of the authors' repo here), so the "release" parse
  is the vendored copy, except where the INVALID case changes it on purpose;
- listen-v1 predates the scored run: it has the telephone (listening_only) in some scenes, two pairs per scenario and no
  audibility record, so the dry pass allows listening clips, skips the audibility checks, names the telephone class
  "the telephone", and lowers min_pairs from 40 to 2 for every case except the TOO_FEW one;
- both listen-v1 (a) pairs start on the left, so "Right side" is right for every (a) A1 and no constant-answer bar can
  be beaten (the gate rule working as written). The dry pass therefore adds a mirrored copy of each (a) pair (pair ids
  a_gap-m00, a_gap-m01: every azimuth sign flipped, made by this script in memory, never written), so (a) has
  both start sides as the real run's seeded draw gives.
Exit 0 when every case gives the verdicts written below; 1 otherwise.

Run from this folder:  /opt/homebrew/bin/python3.11 dry_pass.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

import _paths  # noqa: F401
import midasheng_lib as ml  # noqa: E402
import questions as qs  # noqa: E402
import run_scored as rs  # noqa: E402
import score  # noqa: E402

LISTEN_V1 = _paths.GENERATOR / "results" / "listen-v1" / "gen"
DRY = {"require_scored": False, "require_audibility": False, "class_names": {"telephone": "the telephone"}}


def wrong(run, inst, cfg, kind):
    o = run["options"]
    if run["family"] == "K":
        return "Two" if run["truth"] != "Two" else "Three"
    if kind == "start_side" and inst.get("start_side"):
        side = {qs.LEFT: 0, qs.RIGHT: 1, qs.AHEAD: 2}[inst["start_side"]]
        return cfg["questions"]["options"]["side"][side]
    return next(x for x in o if x != run["truth"])


def policy(name):
    def oracle(run, inst, cfg):
        return run["truth"]

    def hard_wrong(run, inst, cfg):
        if run["variant"] == "hard" and (run["family"] == "K" and run["scenario"] != "b_cross" or run["family"] == "B2"):
            return wrong(run, inst, cfg, "start_side")
        return run["truth"]

    def control_partly_off(run, inst, cfg):
        if run["variant"] == "control" and ((run["family"] == "K" and run["rotate_id"] == 3) or
                                            (run["family"] == "B2" and run["rotate_id"] == 2)):
            return wrong(run, inst, cfg, "other")
        return run["truth"]

    def control_wrong(run, inst, cfg):
        return wrong(run, inst, cfg, "other") if run["variant"] == "control" else run["truth"]
    return {"oracle": oracle, "hard_wrong": hard_wrong, "control_partly_off": control_partly_off,
            "control_wrong": control_wrong}[name]


def records(runs, inst, cfg, pol, break_parser=False):
    out = []
    for k, r in enumerate(runs):
        ans = pol(r, inst[(r["scene_uid"], r["qid"])], cfg)
        letter = ml.UPPER[r["options"].index(ans)]
        resp = f"<{letter}>: {ans}"
        v = ml.parse_multi_choice_response(resp, r["options"])
        rel = v if not (break_parser and k == 0) else "Z"
        out.append(rs.make_record(r, resp, v, rel, 0.0))
    return out


# name, policy, min_pairs, parser, break_parser, scenarios not rendered (TOO_FEW: their scenes are left out, as the
# generator leaves a scenario under min_pairs unrendered), expected verdicts (a, b, c)
CASES = [
    ("all correct", "oracle", 2, "vendored", False, (), ("NO_GAP_SEEN", "NO_GAP_SEEN", "NO_GAP_SEEN")),
    ("hard answers wrong", "hard_wrong", 2, "vendored", False, (), ("GAP", "GAP_NOT_ROBUST", "GAP_NOT_ROBUST")),
    ("control a bit wrong", "control_partly_off", 2, "vendored", False, (), ("REVERSED", "REVERSED", "REVERSED")),
    ("control all wrong", "control_wrong", 2, "vendored", False, (), ("NOT_READABLE", "NOT_READABLE", "NOT_READABLE")),
    ("real min_pairs 40", "oracle", None, "vendored", False, (), ("TOO_FEW", "TOO_FEW", "TOO_FEW")),
    ("parsers disagree", "oracle", 2, "vendored", True, (), ("INVALID", "INVALID", "INVALID")),
    ("re-scored with the release parser", "oracle", 2, "release", True, (), ("NO_GAP_SEEN", "NO_GAP_SEEN", "NO_GAP_SEEN")),
    # PLAN amendment 2026-12-01: gates over the scenarios that were run
    ("(a) TOO_FEW", "hard_wrong", 2, "vendored", False, ("a_gap",), ("TOO_FEW", "GAP_NOT_ROBUST", "GAP_NOT_ROBUST")),
    ("(c) TOO_FEW", "hard_wrong", 2, "vendored", False, ("c_same_class",), ("GAP", "GAP_NOT_ROBUST", "TOO_FEW")),
    ("(a) and (c) TOO_FEW", "oracle", 2, "vendored", False, ("a_gap", "c_same_class"), ("TOO_FEW", "NO_GAP_SEEN", "TOO_FEW")),
    ("(b) and (c) TOO_FEW", "oracle", 2, "vendored", False, ("b_cross", "c_same_class"), ("NOT_READABLE", "TOO_FEW", "TOO_FEW")),
]


def mirrored(gt: dict) -> dict:
    """A copy of an (a) scene with every azimuth sign flipped and new ids (dry pass only, see the docstring)."""
    m = json.loads(json.dumps(gt))
    pair = gt["pair_uid"].replace("a_gap-", "a_gap-m")
    m["pair_uid"], m["scene_uid"] = pair, f"{pair}-{gt['variant']}"
    for s in m["sources"]:
        for st in s["steps"]:
            st["azimuth_deg"] = -st["azimuth_deg"]
    return m


def main() -> int:
    cfg = yaml.safe_load((_paths.EXP / "config.yaml").read_text(encoding="utf-8"))
    all_gts = qs.load_scenes(LISTEN_V1)
    all_gts += [mirrored(g) for g in all_gts if g["scenario"] == "a_gap"]
    full = qs.build_all(all_gts, cfg, **DRY)
    print(f"[dry] listen-v1 and the mirrored (a) copies: {len(all_gts)} scenes, {full['n_instances_asked']} questions asked, "
          f"{full['n_runs']} runs; not asked: {full['not_asked']}")
    ok = True
    for name, pol, mp, parser, brk, drop, want in CASES:
        built = qs.build_all([x for x in all_gts if x["scenario"] not in drop], cfg, **DRY)
        inst = {(i["scene_uid"], i["qid"]): i for i in built["instances"]}
        recs = records(built["runs"], inst, cfg, policy(pol), brk)
        s = score.Scorer(recs, built["instances"], cfg, parser=parser, min_pairs=mp).summary()
        got = tuple(s["scenarios"][sc]["verdict"] for sc in qs.SCENARIO_FAMILIES)
        line = []
        for sc in qs.SCENARIO_FAMILIES:
            r = s["scenarios"][sc]
            ci = r["headline"]["ci"]
            line.append(f"{sc} {r['verdict']}" + ("" if ci is None else f" {ci['estimate']:+.2f} [{ci['lo']:+.2f}, {ci['hi']:+.2f}]")
                        + (f" gates failed {r['failed_gates']}" if r["failed_gates"] else ""))
        ex = s["excess_b_over_a_floor"]["excess"]
        if "a_gap" in drop:
            ok &= ex is None and not s["excess_b_over_a_floor"]["identity_switch_wording"] and \
                (s["scenarios"]["b_cross"]["verdict"] == "TOO_FEW" or bool(s["scenarios"]["b_cross"]["notes"]))
        print(f"[dry] {name} ({pol}, min_pairs {mp or cfg['min_pairs']}, parser {parser}, disagreements "
              f"{s['parser_check']['n_disagree']}): " + "; ".join(line)
              + ("; excess not computed" if ex is None else f"; excess {ex['estimate']:+.2f}")
              + (f"; pooled K bar {s['gates']['K_pooled']['bar']:.3f}" if "K_pooled" in s["gates"] else "; no pooled K gate")
              + (" OK" if got == want else f"  EXPECTED {want}"))
        ok &= got == want
    json.dumps(s, default=float)        # the summary is JSON-serialisable
    verdicts = {v for c in CASES for v in c[6]}
    print(f"[dry] verdict paths reached: {sorted(verdicts)}")
    print("[dry] " + ("all cases as expected" if ok else "MISMATCH"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
