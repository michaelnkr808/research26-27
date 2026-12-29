"""The plumbing check for trained weights (RUN-eval-fs1.md section 11): its pass rule applied to one T pass's run
folder. Ours. Prints PLUMBING PASS or PLUMBING FAIL with the reasons, writes the reading as json, exits 0 or 5; the run
sheet starts the 279-id passes only after the line PLUMBING PASS.

Rule (section 11; part 2 is PLAN amendment 2026-12-23's, which replaced the left-share limit; the owner's yes 2026-12-23):
1. stope_server_checkpoint.json: complete, one read from each of stope_ckpt.READERS, each serving the metadata.json
   sha256 the config names, and the comparison passed.
2. Over the episodes of the ids file, the median first step (horizontal eye movement, frame 0 to frame 1, in
   stope_client_frames.jsonl) lies within FIRST_STEP_RANGE times TEACHER_STEP_M, no step between two consecutive frames is
   above STEP_MAX_M, and no turn between them is more than TURN_OVER_DEG beyond the trained limits (turn_limits: the action
   q99 and q01 of the metadata.json of the weights under test, divided by their conf.yaml's nav_action_scale; both files at
   the sha256 the config names). The share of left turns (the yaw of the forward vector grows) is
   reported, over all turns and over those above BIG_TURN_DEG, and fails nothing; LEFT_SHARE_MAX is its old limit.
3. At least MIN_SELF_STOPS episodes end by one of SELF_STOPS (rung1_episodes.jsonl, field stop).
Every id of the ids file needs a row in rung1_episodes.jsonl and frames 0 and 1; a missing file, row or frame fails.

With --routes (PLAN amendment 2026-12-24 item 6, for weights retrained against the early stop), a fourth rule, read apart from
the three: at most EARLY_MAX of the EARLY_OF episodes end in a premature stop (dagger_read.premature). Rules 1 to 3 kept and
this one missed prints EARLY STOP: <the plan's sentence> and exits 7. Without it the reading says it was not asked for.
With --early-reported beside it (PLAN amendment 2026-12-29, the development drive) rule 4 is printed and written down, and only
rules 1 to 3 decide.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import stope_ckpt as CK

TEACHER_STEP_M = 0.14283093191172402
FIRST_STEP_RANGE = (0.5, 1.5)
LEFT_SHARE_MAX = 0.65
STEP_MAX_M = 0.25
TURN_OVER_DEG = 1.5
TRAINED_LEFT_DEG = 11.751428405692502
TRAINED_RIGHT_DEG = 12.434553190625913
BIG_TURN_DEG = 1.0
SELF_STOPS = ("chunk_low_translation", "action_near_zero")
MIN_SELF_STOPS = 1
EXIT_FAIL = 5
EARLY_MAX, EARLY_OF = 3, 10
EARLY_SAYS = "the early stop is back in the development rooms"
EXIT_EARLY = 7


def rows(path: Path) -> list:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def yaw(forward) -> float:
    return math.atan2(forward[1], forward[0])


def turn(a, b) -> float:
    return (yaw(b) - yaw(a) + math.pi) % (2 * math.pi) - math.pi


def turn_limits(cfg: dict, base: Path) -> dict:
    files = CK.trained_files((cfg.get("server") or {}).get("trained_weights"), base)
    stats = CK.action_stats(json.loads(CK.read_pinned(files["metadata"])))
    scale = CK.dig(CK.load_conf_text(CK.read_pinned(files["conf"]).decode("utf-8")), CK.NAV_SCALE_PATH)
    return {"left": math.degrees(stats["q99"][2] / scale), "right": -math.degrees(stats["q01"][2] / scale)}


def files_check(rep: dict, metadata_sha256: str) -> list:
    bad = []
    if not rep.get("complete"):
        bad.append("the checkpoint metadata was not read by both readers")
    readers = [r.get("reader") for r in rep.get("reads", [])]
    if sorted(readers) != sorted(CK.READERS):
        bad.append(f"reads by {readers}, expected one by each of {list(CK.READERS)}")
    if any(r.get("served_sha256") != metadata_sha256 for r in rep.get("reads", [])):
        bad.append("a read served a metadata.json other than the config's")
    if not (rep.get("comparison") or {}).get("passed"):
        bad.append("the release folder's conf.yaml or config.json comparison did not pass")
    return bad


def frames_check(frames: list, ids: list, limits: dict) -> tuple:
    by = {}
    for r in frames:
        by.setdefault(r["episode_id"], {})[r["frame"]] = r
    bad, first, turns, steps = [], [], [], []
    for e in ids:
        f = by.get(e, {})
        if 0 not in f or 1 not in f:
            bad.append("an episode without frames 0 and 1")
            continue
        first.append(math.hypot(f[1]["eye"][0] - f[0]["eye"][0], f[1]["eye"][1] - f[0]["eye"][1]))
        for k in range(1, max(f) + 1):
            if k - 1 in f and k in f:
                turns.append(math.degrees(turn(f[k - 1]["forward"], f[k]["forward"])))
                steps.append(math.dist(f[k]["eye"][:2], f[k - 1]["eye"][:2]))
    out = {"episodes_with_first_step": len(first), "frame_steps": len(turns)}
    if first:
        lo, hi = (FIRST_STEP_RANGE[0] * TEACHER_STEP_M, FIRST_STEP_RANGE[1] * TEACHER_STEP_M)
        out.update(first_step_m_median=statistics.median(first), first_step_range_m=[lo, hi])
        if not lo <= out["first_step_m_median"] <= hi:
            bad.append(f"median first step {out['first_step_m_median']:.3f} m outside [{lo:.3f}, {hi:.3f}] m")
    else:
        bad.append("no first step")
    if turns:
        big = [t for t in turns if abs(t) > BIG_TURN_DEG]
        out.update(largest_step_m=max(steps), largest_left_deg=max(turns), largest_right_deg=-min(turns),
                   left_share=sum(t > 0 for t in turns) / len(turns),
                   left_share_of_turns_above_1_deg=sum(t > 0 for t in big) / len(big) if big else None)
        if out["largest_step_m"] > STEP_MAX_M:
            bad.append(f"largest step {out['largest_step_m']:.3f} m above {STEP_MAX_M} m")
        for side, limit in limits.items():
            if out[f"largest_{side}_deg"] > limit + TURN_OVER_DEG:
                bad.append(f"largest {side} turn {out[f'largest_{side}_deg']:.2f} deg above {limit + TURN_OVER_DEG:.2f} deg")
    else:
        bad.append("no frame steps")
    return sorted(set(bad), key=bad.index), out


def ends_check(ends: list, ids: list) -> tuple:
    by = {r.get("id"): r for r in ends}
    missing = sum(1 for e in ids if e not in by)
    n_self = sum(1 for e in ids if e in by and by[e].get("stop") in SELF_STOPS)
    bad = []
    if missing:
        bad.append(f"{missing} ids without an outcome")
    if n_self < MIN_SELF_STOPS:
        bad.append(f"{n_self} episodes end by {list(SELF_STOPS)}, need at least {MIN_SELF_STOPS}")
    return bad, {"episodes_with_outcome": len(ids) - missing, "self_stops": n_self}


def read(cfg: dict, run: Path, ids: list, limits: dict) -> dict:
    sha = (((cfg.get("server") or {}).get("trained_weights") or {}).get("metadata") or {}).get("sha256")
    reasons, out = [], {"n_ids": len(ids)}
    if not ids:
        reasons.append("the ids file is empty")
    try:
        reasons += files_check(json.loads((run / CK.REPORT_NAME).read_text(encoding="utf-8")), sha)
    except (OSError, ValueError) as exc:
        reasons.append(f"{CK.REPORT_NAME}: {exc.__class__.__name__}")
    try:
        bad, o = frames_check(rows(run / "stope_client_frames.jsonl"), ids, limits)
        reasons += bad
        out.update(o)
    except (OSError, ValueError, KeyError, IndexError) as exc:
        reasons.append(f"stope_client_frames.jsonl: {exc.__class__.__name__}")
    try:
        bad, o = ends_check(rows(run / "rung1_episodes.jsonl"), ids)
        reasons += bad
        out.update(o)
    except (OSError, ValueError) as exc:
        reasons.append(f"rung1_episodes.jsonl: {exc.__class__.__name__}")
    out.update(passed=not reasons, reasons=reasons,
               rule={"teacher_step_m": TEACHER_STEP_M, "first_step_range": list(FIRST_STEP_RANGE),
                     "step_max_m": STEP_MAX_M, "turn_max_deg": {k: v + TURN_OVER_DEG for k, v in limits.items()},
                     "self_stops": list(SELF_STOPS), "min_self_stops": MIN_SELF_STOPS})
    return out


def early_stops(run: Path, ids: list, routes: Path) -> dict:
    import dagger_read as DR
    import teacher_turns as TT
    try:
        n = DR.count(DR.episodes(run, ids, TT.gn_matrix_rows(routes)))
    except (DR.Broken, OSError, ValueError, KeyError, TypeError) as exc:
        return {"passed": None, "reason": f"rule 4 has no reading: {exc if isinstance(exc, DR.Broken) else exc.__class__.__name__}"}
    if len(ids) != EARLY_OF:
        return {"passed": None, "reason": f"rule 4 is written for {EARLY_OF} episodes, not {len(ids)}"}
    return dict(n, passed=n["premature"] <= EARLY_MAX, at_most=EARLY_MAX)


def main(argv=None) -> int:
    import yaml
    ap = argparse.ArgumentParser(description="RUN-eval-fs1.md section 11: the plumbing check's pass rule")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True, help="the T variant folder of the plumbing pass (runs/T)")
    ap.add_argument("--ids", type=Path, required=True)
    ap.add_argument("--routes", type=Path, help="GN-Matrix's parquet with these ids' routes: also read rule 4")
    ap.add_argument("--early-reported", action="store_true", help="with --routes: rule 4 decides nothing")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.early_reported and not a.routes:
        ap.error("--early-reported needs --routes")
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    ids = a.ids.read_text(encoding="utf-8").split()
    rep = read(cfg, a.run, ids, turn_limits(cfg, a.config.parent))
    early = early_stops(a.run, ids, a.routes) if a.routes else None
    rep["rule_4"] = dict(early, decides=not a.early_reported) if early else "not asked for"
    if early and early["passed"] is None and not a.early_reported:
        rep.update(passed=False, reasons=rep["reasons"] + [early["reason"]])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    if early and early["passed"] is not None:
        print(f"RULE 4: {early['premature']} of {early['episodes']} premature; median share of the route driven at the model's own "
              f"stops {early['route_share_driven_at_own_stops_median']}" + ("; reported only" if a.early_reported else ""))
    elif early:
        print("RULE 4: " + early["reason"])
    if rep["passed"] and early and not early["passed"] and not a.early_reported:
        print(f"EARLY STOP: {EARLY_SAYS}")
        return EXIT_EARLY
    print("PLUMBING PASS" if rep["passed"] else "PLUMBING FAIL: " + "; ".join(rep["reasons"]))
    return 0 if rep["passed"] else EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
