#!/usr/bin/env python3
"""The readers of PLAN amendment 2026-12-24 item 6, by the bars written there before any run (config-dagger-checks.yaml). Ours.

  dagger_read.py starts --config C --results DIR --out F                         Mac: check B's list (episode ids, stays local)
  dagger_read.py a0     --config C --run T --ids F --gn PARQUET --out F          before collecting (2026-12-24's pass)
  dagger_read.py drive  --config C --run T --out F                               the model's own steps in the collection, so far or whole
  dagger_read.py a1     --config C --run T --ids F --gn PARQUET --weights SHA --out F                after training
  dagger_read.py gate   --config C --targeted READING --losses DIR --weights SHA --out F            the decision-step gate, from targeted_read.py's --out
  dagger_read.py b      --config C --before DIR --after DIR --starts F --weights SHA --out F         reported only: no bar here stops anything

A1 is read against A0's saved reading, which the config names with its sha256 (PLAN amendment 2026-12-25).
T is a pass's variant folder (runs/T), DIR a folder with the two files of stopa_measure.py losses (gate) or actions (b), SHA the
new weights' sha256, one value for all three: each refuses a file measured with any other weights. Last line and exit:
"<CHECK> PASS" 0; "<CHECK> MISS: <the plan's sentence>" 5; "<CHECK> BROKEN: <why>" 6 (a file, episode or number is missing or
is not the one the plan names, so there is no reading). No ids in the output, apart from starts.

A stop is premature if the model stops itself (OWN) before it has driven half the route's length and more than NEAR_M from the
goal; it came near if GN-Bench's oracle_success is set (within 3 m at any time); it stopped where it should if it stopped
itself and GN-Bench counts a success.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np

import closedloop_plumbing as P
import stopa_common as C
import teacher_turns as TT

OWN = ("chunk_low_translation", "action_near_zero")
NEAR_M, HALF, STOP_M, STOP_EPS = 3.0, 0.5, 0.15, 1e-3
EXIT = {"PASS": 0, "MISS": 5, "BROKEN": 6}
SAYS = {"A0": "the problem does not show in these rooms, so the corrections may not contain it: stop, copy off, back to planning",
        "A1": "the retraining did not fix the early stop",
        "A1_STOPS": "it is not shown to stop where it should",
        "GATE": "the use of the sound is not shown for the new model"}
KINDS = ("teacher_stop", "on_the_way")
TEACHER_STEPS = "dagger_teacher_steps.jsonl"


class Broken(Exception):
    pass


def premature(stop: str, driven: float, route: float, left_m: float) -> bool:
    return stop in OWN and driven < HALF * route and left_m > NEAR_M


def ends_episode(block) -> bool:
    a = np.asarray(block, float)[:, :3]
    return bool(np.hypot(a[:, 0], a[:, 1]).sum() < STOP_M or (np.abs(a) <= STOP_EPS).all(1).any())


def episodes(run: Path, ids: list, gn: dict) -> list:
    if not ids or len(set(ids)) != len(ids):
        raise Broken(f"{len(ids)} ids, {len(set(ids))} different")
    rows = C.read_jsonl(Path(run) / "rung1_episodes.jsonl")
    by = {r["id"]: r for r in rows}
    if len(rows) != len(ids) or set(by) != set(ids):
        raise Broken(f"{len(rows)} outcomes ({len(set(by) & set(ids))} of the ids) for {len(ids)} ids")
    out = []
    for e in ids:
        r, g = by[e], gn.get(e)
        route = TT.raster_length(g) if g else 0.0
        v = {"driven": float(r["path_length"]), "left_m": float(r["distance_to_goal"]), "success": float(r["success"]),
             "near": float(r["oracle_success"]), "route": route}
        if not all(math.isfinite(x) for x in v.values()) or route <= 0 or not r.get("stop"):
            raise Broken("an episode without a route length, a stop reason or a finite number")
        out.append(dict(v, own=r["stop"] in OWN, premature=premature(r["stop"], v["driven"], route, v["left_m"])))
    return out


def count(eps: list) -> dict:
    near = [e for e in eps if e["near"] > 0]
    own = [e for e in eps if e["own"]]
    return {"episodes": len(eps), "own_stops": len(own), "premature": sum(e["premature"] for e in eps),
            "own_stops_more_than_3_m_from_the_goal": sum(e["left_m"] > NEAR_M for e in own),
            "successes": sum(e["success"] > 0 for e in eps), "came_within_3_m": len(near),
            "came_within_3_m_and_own_stop_success": sum(e["own"] and e["success"] > 0 for e in near),
            "route_share_driven_at_own_stops_median": statistics.median(e["driven"] / e["route"] for e in own) if own else None}


def intact_only(run: Path, ids: list) -> None:
    rows = C.read_jsonl(Path(run) / "stope_client_queries.jsonl")
    if {r["condition"] for r in rows} != {"intact"} or {r["episode_id"] for r in rows} != set(ids):
        raise Broken("the pass is not one with the audio intact for every one of the ids")


def moves_of(run: Path) -> tuple:
    """(the episodes with a frame, every executed step as (episode, the frame it starts at, metres, degrees to the left))"""
    by = {}
    for r in C.read_jsonl(Path(run) / "stope_client_frames.jsonl"):
        by.setdefault(r["episode_id"], {})[r["frame"]] = r
    moves = [(e, k - 1, math.dist(f[k]["eye"][:2], f[k - 1]["eye"][:2]), math.degrees(P.turn(f[k - 1]["forward"], f[k]["forward"])))
             for e, f in by.items() for k in sorted(f) if k - 1 in f]
    if not all(math.isfinite(s) and math.isfinite(t) for _, _, s, t in moves):
        raise Broken("a step without a number")
    return set(by), moves


def decoded(run: Path, ids: list, share_max: float) -> dict:
    """How many executed steps are beyond the plumbing gate's step and turn limits (PLAN amendment 2026-12-23, new rule 2, items
    2 and 3). More than share_max of them means the actions were decoded with other statistics than the training's, so the
    pass is not read (PLAN note 2026-12-24 on the decode check); fewer are reported with their sizes."""
    seen, moves = moves_of(run)
    if seen != set(ids):
        raise Broken("the frames are not those of the ids")
    left, right = P.TRAINED_LEFT_DEG + P.TURN_OVER_DEG, P.TRAINED_RIGHT_DEG + P.TURN_OVER_DEG
    if {m[0] for m in moves} != seen:
        raise Broken("an episode without an executed step")
    beyond = [(e, s, t) for e, _, s, t in moves if s > P.STEP_MAX_M or t > left or -t > right]
    out = {"executed_steps": len(moves), "steps_beyond_a_limit": len(beyond), "episodes_with_a_step_beyond": len({e for e, _, _ in beyond}),
           "largest_step_m": max(m[2] for m in moves), "largest_left_deg": max(m[3] for m in moves), "largest_right_deg": -min(m[3] for m in moves)}
    if len(beyond) > share_max * len(moves):
        raise Broken(f"more than {share_max:.0%} of the steps are beyond the plumbing gate's limits, so the decode is not shown to be right ("
                     + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in out.items()) + ")")
    return dict(out, sizes_beyond=[{"step_m": round(s, 3), "left_turn_deg": round(t, 2)} for _, s, t in beyond])


def new_weights(cfg: dict, sha: str) -> str:
    if len(sha) != 64 or sha == cfg["rooms"]["weights_before_sha256"]:
        raise Broken("--weights is not the sha256 of new weights")
    return sha


def measured_with(folder: Path, name: str, sha: str) -> dict:
    s = json.loads((Path(folder) / name).read_text(encoding="utf-8"))
    if s["weights"]["sha256"] != sha:
        raise Broken(f"{Path(folder).name}: not measured with the weights named")
    return s


def weights_of(run: Path) -> str:
    rep = json.loads((Path(run) / "stope_server_install.json").read_text(encoding="utf-8"))
    return rep["install"]["trained_weights"]["sha256"]


def rooms(cfg: dict, a) -> dict:
    c = cfg["rooms"]
    if C.sha256_file(a.ids) != c["ids_sha256"]:
        raise Broken("the ids file is not the one the config names")
    ids = Path(a.ids).read_text(encoding="utf-8").split()
    if len(ids) != c["episodes"]:
        raise Broken(f"{len(ids)} ids, the plan has {c['episodes']}")
    intact_only(a.run, ids)
    return dict(count(episodes(a.run, ids, TT.gn_matrix_rows(a.gn))), **decoded(a.run, ids, c["steps_beyond_limits_max_share"]), weights_sha256=weights_of(a.run), ids_sha256=c["ids_sha256"])


def read_a0(cfg: dict, a) -> tuple:
    c, out = cfg["rooms"], rooms(cfg, a)
    if out["weights_sha256"] != c["weights_before_sha256"]:
        raise Broken("the run did not serve train-fs1's weights")
    return out, [] if out["premature"] >= c["premature_before_min"] else [
        f"{SAYS['A0']} ({out['premature']} of {out['episodes']} premature, at least {c['premature_before_min']} are needed)"]


def read_drive(cfg: dict, a) -> tuple:
    """The collection drives with steps of the training's size (PLAN amendment 2026-12-25). The teacher's own steps, which
    dagger_client.py lists, are left out."""
    share_max, run = cfg["drive"]["long_steps_share_max"], Path(a.run)
    _, moves = moves_of(run)
    teacher = {(r["episode_id"], r["frame"]) for r in C.read_jsonl(run / TEACHER_STEPS)}
    own = [s for e, k, s, _ in moves if (e, k) not in teacher]
    if not own:
        raise Broken("no step that the model drove")
    n = sum(s > P.STEP_MAX_M for s in own)
    says = f"{n} of the {len(own)} steps the model drove are above {P.STEP_MAX_M:g} m"
    if n > share_max * len(own):
        raise Broken(f"{says}, more than {share_max:.0%}, so the decode is not shown to be right")
    return {"steps_the_model_drove": len(own), "steps_the_teacher_drove": len(moves) - len(own), "steps_above_the_limit": n, "largest_step_m": max(own),
            "says": says}, []


def saved_before(cfg: dict) -> dict:
    c = cfg["rooms"]
    p = C.exp_path(c["before_file"])
    if C.sha256_file(p) != c["before_sha256"]:
        raise Broken("A0's saved reading is not the one the config names")
    before = json.loads(p.read_text(encoding="utf-8"))
    if (before["weights_sha256"], before["ids_sha256"]) != (c["weights_before_sha256"], c["ids_sha256"]):
        raise Broken("A0's saved reading is not train-fs1's on these ids")
    return before


def most_allowed(cfg: dict, before: dict) -> int:
    c = cfg["rooms"]
    return min(c["premature_after_max"], math.floor(c["premature_after_max_share_of_before"] * before["premature"]))


def read_a1(cfg: dict, a) -> tuple:
    c, before, out = cfg["rooms"], saved_before(cfg), rooms(cfg, a)
    if out["weights_sha256"] != new_weights(cfg, a.weights):
        raise Broken("the run did not serve the new weights")
    most = most_allowed(cfg, before)
    near, good, miss = out["came_within_3_m"], out["came_within_3_m_and_own_stop_success"], []
    if out["premature"] > most:
        miss.append(f"{SAYS['A1']} ({out['premature']} of {out['episodes']} premature, {before['premature']} before, at most {most} allowed)")
    if near < c["came_near_min"] or good < c["own_success_min_share"] * near:
        miss.append(f"{SAYS['A1_STOPS']} ({near} episodes came within 3 m, {good} of them a success by the model's own stop)")
    far = "own_stops_more_than_3_m_from_the_goal"
    return dict(out, premature_before=before["premature"], premature_allowed=most, own_stops_more_than_3_m_from_the_goal_before=before[far],
                says=f"own stops more than 3 m from the goal: {out[far]} of {out['episodes']}, {before[far]} before"), miss


def read_gate(cfg: dict, a) -> tuple:
    c, t = cfg["gate"], json.loads(Path(a.targeted).read_text(encoding="utf-8"))
    measured_with(a.losses, "losses_summary.json", new_weights(cfg, a.weights))
    if t["inputs"]["losses_sha256"] != C.sha256_file(Path(a.losses) / "losses.jsonl"):
        raise Broken("the reading was not made from these losses")
    if t["inputs"]["steps_sha256"] != c["steps_sha256"]:
        raise Broken("the reading is not on train-fs1's samples")
    primary = t["primary_set"]
    if primary != "decision":
        raise Broken(f"the reading's primary set is {primary!r}")
    r = t[primary]["intact_minus_swapped"]
    if t[primary]["n_scenes"] < 2 or not math.isfinite(r["interval"]["mean"]):
        raise Broken("the reading has no scenes or no number")
    out = {"step": int(r["step"]), "reading": r["reading"], "interval": r["interval"], "n_samples": t[primary]["n_samples"],
           "n_scenes": t[primary]["n_scenes"]}
    return out, [] if out["step"] == c["reading"] else [f"{SAYS['GATE']} (reading {out['step']}: {out['reading']})"]


def list_starts(cfg: dict, results: Path) -> list:
    c = cfg["open_loop"]
    held = (results / "train-split-v2-h20" / "heldout_ids.txt").read_text(encoding="utf-8").split()
    stops, way = [], []
    for e in sorted(held):
        ext = TT.collector_ext(json.loads((results / "stopd-v1" / "export" / "poses" / f"{e}.json").read_text(encoding="utf-8")))
        for t in range(len(ext)):
            b = TT.nav_actions(ext, t)[:TT.BLOCK]
            if np.hypot(b[:, 0], b[:, 1]).sum() < STOP_M:
                stops.append((e, t))
            elif len(ext) - 1 - t >= TT.BLOCK:
                way.append((e, t))
    if len(stops) != c["teacher_stops"] or len(way) < c["on_the_way"]:
        raise Broken(f"{len(stops)} starts with a stopping teacher and {len(way)} on the way")
    pick = np.random.default_rng(c["seed"]).choice(len(way), c["on_the_way"], replace=False)
    return [{"episode": e, "step": t, "set": c["set"], "kind": k} for k, v in zip(KINDS, (stops, [way[i] for i in sorted(pick)]))
            for e, t in v]


def blocks(folder: Path, cfg: dict, starts: dict, sha: str) -> dict:
    c = cfg["open_loop"]
    rows = C.read_jsonl(Path(folder) / "actions.jsonl")
    if (measured_with(folder, "actions_summary.json", sha).get("sampler") or {}).get("name") != c["sampler"]:
        raise Broken(f"{Path(folder).name}: not measured with sampler {c['sampler']}")
    by = {(r["episode"], int(r["step"])): r for r in rows if r["condition"] == "intact"}
    if len(by) != len(rows) or set(by) != set(starts):
        raise Broken(f"{Path(folder).name}: {len(rows)} rows for {len(starts)} starts")
    if not all(np.shape(r["actions"]) == (TT.BLOCK, 3) and np.isfinite(np.asarray(r["actions"], float)).all() for r in by.values()):
        raise Broken(f"{Path(folder).name}: a prediction that is not {TT.BLOCK} actions of three numbers")
    return by


def read_b(cfg: dict, a) -> tuple:
    c = cfg["open_loop"]
    if C.sha256_file(a.starts) != c["starts_sha256"]:
        raise Broken("the starts file is not the one the config names")
    starts = {(r["episode"], int(r["step"])): r["kind"] for r in C.read_jsonl(a.starts)}
    new = new_weights(cfg, a.weights)
    b, f = blocks(a.before, cfg, starts, cfg["rooms"]["weights_before_sha256"]), blocks(a.after, cfg, starts, new)
    if any(b[k]["input_sha256"] != f[k]["input_sha256"] for k in starts):
        raise Broken("before and after did not get the same inputs")
    n = {k: sum(v == k for v in starts.values()) for k in KINDS}
    ends = {name: {k: sum(ends_episode(x[s]["actions"]) for s, v in starts.items() if v == k) for k in KINDS}
            for name, x in (("before", b), ("after", f))}
    drop = (ends["before"]["teacher_stop"] - ends["after"]["teacher_stop"]) / n["teacher_stop"]
    miss = []
    if ends["after"]["on_the_way"] > c["on_the_way_ends_max"]:
        miss.append(f"{ends['after']['on_the_way']} of {n['on_the_way']} starts on the way would end the episode, at most {c['on_the_way_ends_max']} allowed")
    if drop > c["teacher_stops_share_drop_max"] + 1e-9:
        miss.append(f"where the teacher stops, the share that would end the episode fell by {100 * drop:.1f} points, at most "
                    f"{100 * c['teacher_stops_share_drop_max']:.0f} allowed")
    return {"starts": n, "would_end_the_episode": ends, "teacher_stop_share_drop": drop}, miss


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    more = {"starts": ("results",), "a0": ("run", "ids", "gn"), "drive": ("run",), "a1": ("run", "ids", "gn", "weights"),
            "gate": ("targeted", "losses", "weights"), "b": ("before", "after", "starts", "weights")}
    for name, args in more.items():
        p = sub.add_parser(name)
        for x in ("config", *args, "out"):
            p.add_argument(f"--{x}", type=str if x == "weights" else Path, required=True)
    a = ap.parse_args(argv)
    cfg = C.load_config(a.config)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.cmd == "starts":
        rows = list_starts(cfg, a.results)
        a.out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        print(f"{len(rows)} starts from {len({r['episode'] for r in rows})} episodes, sha256 {C.sha256_file(a.out)}")
        return 0
    name = a.cmd.upper()
    try:
        out, miss = {"a0": read_a0, "drive": read_drive, "a1": read_a1, "gate": read_gate, "b": read_b}[a.cmd](cfg, a)
        word = "MISS" if miss else "PASS"
        result = f"{name} {word}" + (": " + "; ".join(miss) if miss else "")
    except (Broken, OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
        out, word = {}, "BROKEN"
        result = f"{name} BROKEN: {exc if isinstance(exc, Broken) else exc.__class__.__name__}"
    C.write_json(a.out, dict(out, result=result))
    print(json.dumps(out))
    if "says" in out:
        print(f"{name}, reported with no bar: {out['says']}" if a.cmd == "a1" else f"{name}: {out['says']}")
    print(result)
    return EXIT[word]


if __name__ == "__main__":
    sys.exit(main())
