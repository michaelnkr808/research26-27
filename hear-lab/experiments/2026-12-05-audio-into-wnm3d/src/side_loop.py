#!/usr/bin/env python3
"""The capped loop from our own starts: its inputs, the check of a pass and the reading (PLAN.md amendments 2026-12-25 "heading after 2 m" and
2026-12-26 "the source beside or behind", items 7 to 9). Ours.

  side_loop.py starts     --inputs <folder of side_walks.py inputs> --windows <windows.jsonl of the renders> --gn-matrix <InteriorGS_*.parquet> --set test --out-dir D
                          (audible starts only: D/starts.parquet for GN-Bench, D/ids.txt in the frozen order, D/starts.jsonl, D/counts.json)
  side_loop.py exp-config --base <GN0's test_unseen.yaml> --parquet D/starts.parquet --out YAML
  side_loop.py check      --root R --condition intact --starts D/starts.jsonl [--ids FILE] --out J [--left FILE [--aside FILE]]
                          (one condition, and what the model was given at the first query against the intact pass; exit 0 clean, 6 not; left: the ids
                          without an outcome, but for those set aside)
  side_loop.py read       --root R --starts D/starts.jsonl --out J                                       (the three conditions; exit 0 read, 6 not read)

A start is handed to GN-Bench as a GN-Matrix row: its donor route's row with our place, heading and number in it. The route itself stays, because the
simulator fits its map from the world to the scene's picture to it. R holds one run root per condition (intact, swapped = ears exchanged, off) and, if
a pass was cut, <condition>-resume1, -resume2 and so on. Files with ids stay local.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import evalfs1_read as ER  # noqa: E402
import heading_2m as H  # noqa: E402
import stope_lib as L  # noqa: E402
import teacher_turns as TT  # noqa: E402
import walk_cap as W  # noqa: E402
import ear_noise as EN  # noqa: E402

CONDITIONS = {"intact": "intact", "exchanged": "swapped", "off": "off"}
NOISE_SEED, ORDER_SEED = 1140, 20261226
PLACE_M, HEADING_DEG = 0.05, 0.1
ENDED_M = 0.5
ANGLES = {"60": (60,), "75 to 105": (75, 90, 105), "120 to 135": (120, 135), "150": (150,)}
PARTS = ("beside", "behind to one side")
CAUSES = {"predicted stop": ("chunk_low_translation", "action_near_zero", "empty_action_chunk"), "blocked path": ("distance_to_goal_unchanged",),
          "query cap": (W.QUERIED,)}
LARGER = 0.15
EXIT_NOT = 6


# ----------------------------------------------------------------------------- the starts for GN-Bench
def donor_row(table, donor: str) -> dict:
    scene, number = donor.rsplit("_", 1)
    import pyarrow.compute as pc
    got = table.filter(pc.and_(pc.equal(table["scene"], scene), pc.equal(table["trajectory_id"], int(number)))).to_pylist()
    if len(got) != 1:
        raise SystemExit(f"a donor route has {len(got)} rows in GN-Matrix")
    return got[0]


def bench_row(row: dict, start: dict, pose: dict) -> dict:
    """The donor's row with the start's own number, place and heading."""
    if str(row["label_ins_id"]) != str(start["target"]):
        raise SystemExit("a donor route leads to another object than the start's")
    yaw = math.radians(start["start_yaw_world_deg"])
    x, y = pose["world_xy"][0]
    return dict(row, trajectory_id=int(start["episode_id"].rsplit("_", 1)[1]), start_world_x=float(x), start_world_y=float(y),
                start_facing_unit_dx=math.cos(yaw), start_facing_unit_dy=math.sin(yaw), start_facing_heading_degrees=float(start["start_yaw_world_deg"]))


def cmd_starts(a) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from dagger_windows import round_the_scenes
    if a.out_dir.exists():
        raise SystemExit(f"{a.out_dir} exists; never overwritten")
    gain = float(json.loads((a.inputs / "inputs.json").read_text(encoding="utf-8"))["gain_db"])
    starts = {r["episode_id"]: r for r in ER.jsonl(a.inputs / "starts.jsonl") if r["set"] == a.set}
    first = {r["episode_id"]: r for r in ER.jsonl(a.windows) if r["k"] == 0 and r["episode_id"] in starts}
    if not starts or set(first) != set(starts):
        raise SystemExit(f"{len(starts)} starts in the set, {len(first)} of them rendered")
    order = round_the_scenes(list(starts), ORDER_SEED)
    kept = [e for e in order if EN.audible(first[e])]
    level = lambda e: min(first[e]["level_dbfs"], first[e]["newest_dbfs"]) + gain
    table = pq.read_table(a.gn_matrix)
    rows, out = [], []
    for e in kept:
        s, p = starts[e], json.loads((a.inputs / "poses" / "poses" / f"{e}.json").read_text(encoding="utf-8"))
        rows.append(bench_row(donor_row(table, s["donor"]), s, p))
        out.append({**{k: s[k] for k in ("episode_id", "set", "scene", "part", "side", "azimuth", "distance_m")}, "level_dbfs": level(e),
                    "eye": p["frames"][0]["gs_eye"], "forward": p["frames"][0]["gs_forward"]})
    a.out_dir.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), a.out_dir / "starts.parquet")
    (a.out_dir / "ids.txt").write_text("".join(f"{e}\n" for e in kept), encoding="utf-8")
    (a.out_dir / "starts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")
    counts = {"set": a.set, "starts": len(starts), "not_audible": len(starts) - len(kept), "driven": len(kept), "left_out": [{**{k: starts[e][k] for k in ("episode_id", "scene", "part", "side", "azimuth")}, "level_dbfs": level(e)} for e in order if e not in kept], "scenes": len({r["scene"] for r in out}),
              "parts": dict(collections.Counter(r["part"] for r in out)), "order_seed": ORDER_SEED, "audible_above_dbfs": round(EN.RAW_DBFS + gain, 1), "audible": "the clean sound of the first query's window and of its newest second is louder than the hiss"}
    (a.out_dir / "counts.json").write_text(json.dumps(counts, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(counts))
    return 0


def exp_config(base: dict, parquet: Path) -> dict:
    t = base["TASK_CONFIG"]
    t["DATASET"]["DATA_PATH"] = str(parquet)
    t["ENVIRONMENT"]["ITERATOR_OPTIONS"]["SHUFFLE"] = False
    return base


def cmd_exp_config(a) -> int:
    import yaml
    if not a.parquet.is_absolute() or not a.parquet.is_file():
        raise SystemExit("--parquet must be the absolute path of a file: GN0 runs from its own folder")
    a.out.write_text(yaml.safe_dump(exp_config(yaml.safe_load(a.base.read_text(encoding="utf-8")), a.parquet), sort_keys=False), encoding="utf-8")
    return 0


# ----------------------------------------------------------------------------- a condition's files
def rows(p: Path) -> list:
    """A log's lines; a last line that a crash left without its end is dropped."""
    text = p.read_text(encoding="utf-8") if p.exists() else ""
    return [json.loads(x) for x in text[:text.rfind("\n") + 1].splitlines() if x.strip()]


def load(root: Path, condition: str) -> dict:
    """Every finished episode of a condition, from the pass and its later tries, and what is wrong with the files. A try that died early has none."""
    eps, problems = {}, []
    for run in (root / condition, *root.glob(f"{condition}-resume*")):
        d = run / "runs" / "T"
        ends = rows(d / "rung1_episodes.jsonl")
        frames, render, asked = (collections.defaultdict(list) for _ in range(3))
        for name, to in (("stope_client_frames", frames), ("stope_render_frames", render), ("stope_client_queries", asked)):
            for r in rows(d / f"{name}.jsonl"):
                to[r["episode_id"]].append(r)
        served = rows(d / "stope_server_queries.jsonl")
        done = [r["id"] for r in ends]
        if len(set(done)) != len(done) or set(done) & set(eps):
            problems.append("an episode finished twice")
        join = L.join_queries([r for e in done for r in asked[e]], [r for r in served if r["session_id"] in set(done)], features=True)
        if done and not join["pass"]:
            problems.append(f"{join['n_problems']} queries whose audio is not shown to have reached the model")
        other = {r.get("noise_seed") for r in served} - {NOISE_SEED}
        if other:
            problems.append(f"queries with the noise seed {sorted(map(str, other))}, not {NOISE_SEED}")
        if {r["condition"] for q in asked.values() for r in q} - {condition}:
            problems.append("queries of another condition")
        for r in ends:
            e = r["id"]
            eps[e] = {"stop": r["stop"], "frames": sorted(frames[e], key=lambda x: x["frame"]), "render": sorted(render[e], key=lambda x: x["frame"]),
                      "queries": sorted(asked[e], key=lambda x: x["query_index"])}
    return {"episodes": eps, "problems": problems}


def backed(ep: dict) -> list:
    return [x["frame"] for x in ep["frames"] if x["recovery"]]


def heading_gap(a, b) -> float:
    return abs(ER.wrap180(math.degrees(math.atan2(a[1], a[0]) - math.atan2(b[1], b[0]))))


def episode_problems(ep: dict, start: dict) -> list:
    """What must hold for a walk to be read: it began where the start says, ended by the cap's rule, and was heard on the repaired mesh, with the hiss."""
    f, r, q, out = ep["frames"], ep["render"], ep["queries"], []
    if not f or [x["frame"] for x in f] != list(range(len(f))) or [x["frame"] for x in r] != [x["frame"] for x in f]:
        return ["frames missing"]
    if any("recovery" not in x for x in f):
        return ["stall recoveries not logged"]
    if not q or q[0]["frame_index"] != 0 or [x["query_index"] for x in q] != list(range(len(q))):
        return ["queries missing"]
    if math.dist(f[0]["eye"], start["eye"]) > PLACE_M or heading_gap(f[0]["forward"], start["forward"]) > HEADING_DEG:
        out.append("began at another place or heading")
    if r[0].get("mesh_rule") != "repair":
        out.append("not the repaired mesh")
    if r[0].get("ear_noise_dbfs") != EN.RAW_DBFS:
        out.append("without the hiss, or with another")
    if r[0]["true_side"] != start["side"] or abs(r[0]["lateral_deg"]) < ER.MIN_LAT:
        out.append("the source is not on the start's side")
    if len(q) > W.MAX_QUERIES:
        out.append("more queries than the cap")
    if (W.frame_at([x["eye"] for x in f], W.DISTANCE_M, backed(ep)) is not None) != (ep["stop"] == W.WALKED):
        out.append("the end is not the cap's")
    if ep["stop"] != W.WALKED and not any(ep["stop"] in v for v in CAUSES.values()):
        out.append(f"ended by {ep['stop']}")
    if ep["stop"] == W.QUERIED and len(q) != W.MAX_QUERIES:
        out.append("the query cap before the last query")
    return out


def check(root: Path, condition: str, starts: dict, ids: list) -> dict:
    d = load(root, condition)
    seen = collections.Counter(p for e, ep in d["episodes"].items() if e in starts for p in episode_problems(ep, starts[e]))
    foreign = set(d["episodes"]) - set(ids)
    problems = d["problems"] + [f"{p}: {n} episodes" for p, n in sorted(seen.items())] + ([f"{len(foreign)} episodes that were not asked for"] if foreign else [])
    return {"condition": condition, "asked": len(ids), "finished": len(d["episodes"]), "not_finished": len(set(ids) - set(d["episodes"])),
            "ends": dict(collections.Counter(ep["stop"] for ep in d["episodes"].values())), "problems": problems}


def between(d: dict, ids: list) -> list:
    """The conditions in d, intact among them, must begin alike, with the same place, heading and sound before the ears are exchanged or the audio is switched off,
    and must then differ: other tokens and features with exchanged ears, none with the audio off."""
    first = {c: {e: ep["episodes"][e] for e in ids} for c, ep in d.items()}
    out = []
    for c in (x for x in ("exchanged", "off") if x in d):
        moved = sum(first[c][e]["frames"][0][k] != first["intact"][e]["frames"][0][k] for e in ids for k in ("eye", "forward"))
        sound = sum(first[c][e]["queries"][0]["window_sha256"] != first["intact"][e]["queries"][0]["window_sha256"] for e in ids)
        out += [f"{c}: {moved} starts differ from intact"] if moved else []
        out += [f"{c}: {sound} starts with another sound than intact"] if sound else []
    same = sum(all(first["exchanged"][e]["queries"][0][k] == first["intact"][e]["queries"][0][k] for k in ("tokens_sha256", "feats_sha256")) for e in ids if "exchanged" in d)
    out += [f"exchanged: {same} starts where the model got the same as intact"] if same else []
    for c in d:
        wrong = sum(any(int(q["present"]) != int(c != "off") for q in first[c][e]["queries"]) for e in ids)
        out += [f"{c}: {wrong} starts with the audio " + ("on" if c == "off" else "off")] if wrong else []
    return out


# ----------------------------------------------------------------------------- the reading
def walk(ep: dict) -> dict:
    """One walk: its side after 2 m, its side where it ended if it ended before, and its turn in the first block."""
    f, lateral = ep["frames"], float(ep["render"][0]["lateral_deg"])
    eyes, ahead = [x["eye"] for x in f], f[0]["forward"]
    back = backed(ep)
    at = H.toward_after(eyes, ahead, lateral, recovery=back)
    end = H.toward_at(eyes, ahead, lateral, len(eyes) - 1) if at is None and W.walked(eyes, back)[-1] >= ENDED_M else None
    cause = None if at is not None else next(k for k, v in CAUSES.items() if ep["stop"] in v)
    yaw = [math.degrees(math.atan2(x["forward"][1], x["forward"][0])) for x in f]
    stop = ep["queries"][1]["frame_index"] if len(ep["queries"]) > 1 else len(f) - 1
    turn = ER.net_yaw(yaw, 0, stop) * math.copysign(1, lateral)
    return {"at": at, "all": H.toward_after(eyes, ahead, lateral), "end": end, "turn": turn, "block": int(turn > 0), "queries": len(ep["queries"]),
            "recovered": bool(back), "cause": "blocked path" if cause == "query cap" and back else cause}


def cause_counts(w: dict, ids: list) -> dict:
    """Why walks did not reach 2 m, and how many of the walks to either side did. A walk that used up its queries after a stall recovery was blocked:
    GN0 itself calls a walk blocked only at its third stall, which comes after the cap."""
    side = {e: w[e]["at"] if w[e]["at"] is not None else w[e]["end"] for e in ids}
    return {"reached_2_m": sum(w[e]["at"] is not None for e in ids), "not_reached": dict(collections.Counter(w[e]["cause"] for e in ids if w[e]["cause"])),
            "reached_by_the_side_walked": {name: [sum(w[e]["at"] is not None for e in ids if side[e] == v), sum(side[e] == v for e in ids)]
                                           for name, v in (("toward the source", 1), ("away from it", 0))},
            f"ended_before_{ENDED_M}_m": sum(side[e] is None for e in ids), "walks_with_a_stall_recovery": sum(w[e]["recovered"] for e in ids)}


def differences(v: dict, ids: list, scene: dict) -> dict:
    """Shares toward the source and the two paired differences, with intervals over whole scenes; no bar."""
    out = {"starts": len(ids)}
    if ids:
        out.update({c: TT.share_block([v[c][e] or 0 for e in ids], [scene[e] for e in ids]) for c in CONDITIONS})
        out.update({f"intact_minus_{c}": ER.scene_boot([(v["intact"][e] or 0) - (v[c][e] or 0) for e in ids], [scene[e] for e in ids]) for c in ("exchanged", "off")})
    return out


def where(parts: dict) -> str:
    above = [p for p in parts if parts[p]["starts"] and parts[p]["intact_minus_exchanged"]["lo"] > 0]
    if not above:
        return "over all starts together, in no part alone"
    return "beside or behind to one side" if len(above) == len(PARTS) else "; ".join(above + [f"{p}: not shown" for p in PARTS if p not in above])


def claim(main: dict, off: dict, place: str, n: int) -> str:
    """What may be claimed (item 7): the bar alone does not show a gain over silence, and a gain over silence does not show the ears."""
    gain = off["intact_minus_off"]["lo"] > 0 and off["on_pairs_that_reach"] is not None and off["on_pairs_that_reach"]["lo"] > 0
    few = f"; underpowered, {n} usable starts" if n < H.ENOUGH else ""
    if main["sentence"].startswith("passes"):
        return (f"two-ear sound makes the robot head toward the source ({place})" if gain
                else f"the side of the sound moves the heading ({place}); no gain over silence is shown") + few
    return ("no claim about the ears" if gain else "no claim") + few


def read(d: dict, starts: dict) -> dict:
    ids = [e for e in starts if all(e in d[c]["episodes"] for c in CONDITIONS)]
    w = {c: {e: walk(d[c]["episodes"][e]) for e in ids} for c in CONDITIONS}
    scene = {e: starts[e]["scene"] for e in ids}
    v = {k: {c: {e: w[c][e][k] for e in ids} for c in CONDITIONS} for k in ("at", "all", "block")}
    main = H.contrast(v["at"]["intact"], v["at"]["exchanged"], scene)
    off = H.contrast(v["at"]["intact"], v["at"]["off"], scene, H.sentence_off, "off")
    of = lambda keep: [e for e in ids if keep(starts[e])]   # noqa: E731
    parts = {p: differences(v["at"], of(lambda s: s["part"] == p), scene) for p in PARTS}
    late = {c: [e for e in ids if w[c][e]["end"] is not None] for c in CONDITIONS}
    return {
        "starts": len(starts), "read": len(ids), "left_out_because_a_condition_did_not_run": len(starts) - len(ids),
        "not_finished": {c: sum(e not in d[c]["episodes"] for e in starts) for c in CONDITIONS}, "scenes": len(set(scene.values())),
        "primary": main, f"primary_reaches_{LARGER}": main["intact_minus_exchanged"]["mean"] >= LARGER, "against_off": off, "claim": claim(main, off, where(parts), len(ids)),
        "beside_with_recovery_metres_counted": {"note": "the measure as first merged; no bar", **H.contrast(v["all"]["intact"], v["all"]["exchanged"], scene)},
        "toward_after_2_m": differences(v["at"], ids, scene), "by_part": parts,
        "by_angle": {k: differences(v["at"], of(lambda s: abs(s["azimuth"]) in g), scene) for k, g in ANGLES.items()},
        "secondary_side_after_the_first_block": {"note": "no bar, and no claim rests on it", **differences(v["block"], ids, scene)},
        "ends": {"note": "a difference between conditions that only walks ending short of 2 m carry is not a difference of heading", **{c: cause_counts(w[c], ids) for c in CONDITIONS}},
        "side_at_the_end_of_walks_that_ended_early": {c: TT.share_block([w[c][e]["end"] for e in late[c]], [scene[e] for e in late[c]]) for c in CONDITIONS},
        "median_turn_toward_the_source_in_the_first_block_deg": {
            c: {k: float(np.median([w[c][e]["turn"] for e in x])) if (x := of(lambda s: abs(s["azimuth"]) in g)) else None for k, g in ANGLES.items()} for c in CONDITIONS},
        "mean_queries": {c: float(np.mean([w[c][e]["queries"] for e in ids])) for c in CONDITIONS}}


# ----------------------------------------------------------------------------- the commands
def starts_of(path: Path) -> dict:
    rows = ER.jsonl(path)
    if len({r["set"] for r in rows}) != 1:
        raise SystemExit("the starts are of more than one set")
    return {r["episode_id"]: r for r in rows}


def written(out: Path, rep: dict) -> None:
    out.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")


def cmd_check(a) -> int:
    starts = starts_of(a.starts)
    ids = a.ids.read_text(encoding="utf-8").split() if a.ids else list(starts)
    rep = check(a.root, CONDITIONS[a.condition], starts, ids)
    if a.condition != "intact" and not rep["problems"]:
        d = {c: load(a.root, CONDITIONS[c]) for c in ("intact", a.condition)}
        rep["problems"] = between(d, [e for e in ids if all(e in x["episodes"] for x in d.values())])
    written(a.out, rep)
    if a.left:
        done = load(a.root, CONDITIONS[a.condition])["episodes"]
        aside = set(a.aside.read_text(encoding="utf-8").split()) if a.aside else set()
        a.left.write_text("".join(f"{e}\n" for e in ids if e not in done and e not in aside), encoding="utf-8")
    print(f"[{a.condition}] {rep['finished']} of {rep['asked']} walks finished")
    print("PASS CLEAN" if not rep["problems"] else "PASS NOT CLEAN: " + "; ".join(rep["problems"]))
    return EXIT_NOT if rep["problems"] else 0


def cmd_read(a) -> int:
    starts = starts_of(a.starts)
    name = next(iter(starts.values()))["set"]
    d = {c: load(a.root, x) for c, x in CONDITIONS.items()}
    problems = [f"{c}: {p}" for c, x in CONDITIONS.items() for p in check(a.root, x, starts, list(starts))["problems"]]
    if not problems:
        ids = [e for e in starts if all(e in d[c]["episodes"] for c in CONDITIONS)]
        problems = between(d, ids) if ids else ["no start finished in all three conditions"]
    rep = {"what": "heading after 2 m from our own starts, PLAN amendments 2026-12-25 and 2026-12-26", "set": name,
           "reading": "the confirming reading" if name == "test" else f"the {name} reading", "problems": problems}
    if problems:
        written(a.out, rep)
        print("NOT READ: " + "; ".join(problems))
        return EXIT_NOT
    rep.update(read(d, starts))
    written(a.out, rep)
    print(f"{rep['reading']}: {rep['read']} starts in {rep['scenes']} scenes, {rep['left_out_because_a_condition_did_not_run']} left out")
    print("reached 2 m: " + ", ".join(f"{c} {rep['ends'][c]['reached_2_m']}" for c in CONDITIONS) + f"; intact and exchanged both {rep['primary']['reached']['both']} of {rep['read']}")
    print("intact against exchanged: " + rep["primary"]["sentence"])
    print("intact against off: " + rep["against_off"]["sentence"])
    print("CLAIM: " + rep["claim"])
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("starts")
    for k in ("--inputs", "--windows", "--gn-matrix", "--out-dir"):
        p.add_argument(k, type=Path, required=True)
    p.add_argument("--set", choices=("development", "test", "heldout"), required=True)
    p = sub.add_parser("exp-config")
    for k in ("--base", "--parquet", "--out"):
        p.add_argument(k, type=Path, required=True)
    for name in ("check", "read"):
        p = sub.add_parser(name)
        for k in ("--root", "--starts", "--out"):
            p.add_argument(k, type=Path, required=True)
        if name == "check":
            p.add_argument("--condition", choices=tuple(CONDITIONS), required=True)
            p.add_argument("--ids", type=Path, default=None)
            p.add_argument("--left", type=Path, default=None)
            p.add_argument("--aside", type=Path, default=None)
    a = ap.parse_args(argv)
    return {"starts": cmd_starts, "exp-config": cmd_exp_config, "check": cmd_check, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
