#!/usr/bin/env python3
"""Still scenes of the encoder check (PLAN.md section 1, section 7 items 2 to 4, section 8 "Placement"): the room and
clip split, the still-scene designs R1 to R3, the listener placement (on the Mac, no RLR), the render from the saved
placement file (Linux x86-64, RLR) and the listening subset with its blind copies.

What comes from where:
- The scene generator (../2026-11-29-scene-generator/src), imported read-only and unchanged: the clip loader with its
  sha256 check, -14 dBFS rule and quiet-stretch measure (generate_scenes.load_clips, scenelib.longest_quiet_stretch_s),
  the mesh builder and its two skip cases (generate_scenes.place, mirrored in mesh_room below), the free-space and
  line-of-sight rejection sampling of a listener pose (scenelib.place_pair), the listener frame and azimuth sign
  (scenelib.relative = step2lib.source_direction), one RLR context per source position (rlr_tracks.render_track), the
  looped, gated, edge-ramped dry signal (scenelib.dry_signal), the mixing through a response (scenelib.render_source;
  a still source has one response for every step) and the generator's settings (KEMAR, 44.1 kHz, ear height 1.3 m,
  0.3 m clearance, 1.0 m minimum distance, line of sight, crossfade, edge ramp, RLR overrides) from its config.yaml.
  The seeded loop offset is the generator's rule: floor(u * clip length), u uniform in [0, 1).
- PLAN.md (the owner's E-S1, E-S2, E-S3, E-S4, E-S18, confirmed 2026-12-03) and config.yaml fix: the levels' azimuth
  and distance rules, the class pairs (uniform over the 10 unordered pairs), the R1 class (uniform over 5), the clip
  side of each set, the counts, the lengths, the room and clip split sizes.
- Ours (implementation choices PLAN.md does not fix; marked "ours" where they are made): the seeded streams
  (numpy default_rng([seed, level, length, set, index, tag]), so a design never depends on placement), the seeded
  coin for which position gets which class, the seeded cyclic room walk, s0 = the left source in R2 and the first
  azimuth in R3, the split draws (a seeded choice of rooms; per class a seeded permutation of clips, by speaker for
  speech), the per-scene record formats beyond CODE.md, and the listening copies' 16-bit PCM at -1 dBFS peak (as
  listen-v1's copies, scene generator LOG 2026-11-30).

Subcommands (run from this folder with /opt/homebrew/bin/python3.11 on the Mac, the run environment on Linux):
  split      rooms and clips -> split.json (committed: ids only) and split_report.json (local: reasons, measures)
  place      designs and listener poses -> scenes.jsonl (committed), placements.jsonl (local only), place_summary.json
  render     RLR responses and mixes from placements.jsonl -> audio/, ground_truth/, render.jsonl (Linux, RLR)
  listening  select: the listening subset (listening.json); copies: blind copies at one shared gain, key, answer sheet
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import platform
import sys
import time
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

import _paths
import common
import scenelib as sl          # noqa: E402  (path set by _paths)
import step2lib as s2          # noqa: E402  (path set by scenelib)

SCHEMA = "encoder-check-still-1"
LEVEL_INDEX = {"R1": 1, "R2": 2, "R3": 3}
SET_INDEX = {"train": 1, "test_a": 2, "test_b": 3, "test_30": 4}
# ours: tags of the independent seeded streams of one scene, and of the run-wide draws
TAG = {"design": 1, "classes": 2, "clips": 3, "offset": 4, "place": 5}
TAG_SPLIT_ROOMS, TAG_SPLIT_CLIPS, TAG_ROOM_WALK, TAG_LISTEN_PICK, TAG_LISTEN_SHUFFLE = 101, 102, 201, 301, 302


# ----------------------------------------------------------------------------- settings
def generator_config(cfg: dict) -> dict:
    import yaml
    return yaml.safe_load((_paths.EXP / cfg["generator"]["config"]).read_text(encoding="utf-8"))


def frozen_order(cfg: dict, gcfg: dict) -> List[str]:
    """The generator's frozen scene order, refused if its sha256 differs from the generator's config."""
    txt = (_paths.EXP / cfg["generator"]["scene_order"]).read_text(encoding="utf-8")
    if s2.sha256_text(txt) != gcfg["scenes"]["order_sha256"]:
        raise SystemExit("REFUSED: scene order sha256 differs from the generator's config")
    order = txt.split()
    if len(order) != int(gcfg["scenes"]["order_length"]):
        raise SystemExit(f"REFUSED: scene order has {len(order)} scenes, the generator's config says {gcfg['scenes']['order_length']}")
    return order


def material_config_path(gcfg: dict, rlr_root: Optional[Path], material_config: Optional[Path]) -> Path:
    if material_config is not None:
        return Path(material_config)
    if rlr_root is None:
        raise SystemExit("--rlr-root or --material-config is needed (the mesh builder reads the material config)")
    return Path(rlr_root) / gcfg["rlr"]["material_config"]


def load_clips(cfg: dict, gcfg: dict, clips_root: Path) -> tuple:
    """The scored run's clips through the generator's own loader (sha256 check, mono at 44.1 kHz, -14 dBFS), then the
    quiet-stretch rule of config generator.max_quiet_stretch_s (generate_scenes.main's rule: longest_quiet_s < limit).
    Stops unless the passing count per class equals config generator.expected_passing."""
    import generate_scenes as gen
    import yaml
    sr = int(gcfg["rlr"]["sample_rate_hz"])
    clip_list = _paths.EXP / cfg["generator"]["clip_list"]
    clips, info, problems = gen.load_clips(clip_list, Path(clips_root), sr,
                                           float(gcfg["sound"]["loudness"]["target_dbfs"]), "scored")
    if problems:
        raise SystemExit("REFUSED: " + "; ".join(problems))
    lim = float(cfg["generator"]["max_quiet_stretch_s"])
    passing = [c for c in clips if c.longest_quiet_s < lim]
    counts = Counter(c.cls for c in passing)
    want = {k: int(v) for k, v in cfg["generator"]["expected_passing"].items()}
    if dict(counts) != want:
        raise SystemExit(f"STOP: passing clips per class {dict(counts)} differ from config expected_passing {want}")
    entries = {e["id"]: e for e in yaml.safe_load(clip_list.read_text(encoding="utf-8"))["clips"]}
    excluded = [{"id": c.clip_id, "class": c.cls, "longest_quiet_stretch_s": c.longest_quiet_s}
                for c in clips if not c.longest_quiet_s < lim]
    return passing, entries, excluded, info


# ----------------------------------------------------------------------------- rooms
def mesh_room(scene_dir: Path, material_config: Path) -> dict:
    """The room's mesh, free space and files, or {"skip_reason"} for the two cases generate_scenes.place skips (walls
    with other than two end points; a room outline the mesh builder cannot triangulate). Any other error raises, as
    there. The checks are generate_scenes.place's, repeated here because place() also designs a generator scenario."""
    import geometry
    import generate_scenes as gen
    structure, labels = geometry.load_scene_files(scene_dir)
    multi = [(i, len(w["location"])) for i, w in enumerate(structure.get("walls", [])) if len(w["location"]) != 2]
    if multi:
        return {"skip_reason": "mesh: walls with other than two end points (the mesh builder takes two): "
                + ", ".join(f"wall {i} has {n}" for i, n in multi)}
    try:
        mesh = gen.build_mesh(Path(scene_dir), Path(material_config))
    except ValueError as exc:
        if "ear clipping failed" not in str(exc):
            raise
        return {"skip_reason": f"mesh: {exc}"}
    return {"mesh": mesh, "structure": structure, "labels": labels}


class RoomCache:
    """Meshes and free-space tests per room, built once (a few recent rooms kept)."""

    def __init__(self, scenes_root: Path, material_config: Path, clearance_m: float, keep: int = 8):
        self.root, self.mat, self.c, self.keep = Path(scenes_root), Path(material_config), float(clearance_m), int(keep)
        self._d: "OrderedDict[str, dict]" = OrderedDict()

    def get(self, room: str) -> dict:
        if room in self._d:
            self._d.move_to_end(room)
            return self._d[room]
        r = mesh_room(self.root / room, self.mat)
        if "mesh" in r:
            r["free"] = sl.FreeSpace(r["structure"], r["labels"], self.c)
        self._d[room] = r
        while len(self._d) > self.keep:
            self._d.popitem(last=False)
        return r


# ----------------------------------------------------------------------------- split
def split_rooms(order: Sequence[str], unmeshable: Dict[str, str], n_test: int, seed: int) -> dict:
    """Meshable rooms in the frozen order; a seeded choice (ours: default_rng([seed, 101]), without replacement) of
    n_test test rooms; both lists kept in the frozen order."""
    ok = [r for r in order if r not in unmeshable]
    if n_test >= len(ok):
        raise SystemExit(f"STOP: {n_test} test rooms asked of {len(ok)} meshable rooms")
    pick = np.random.default_rng([int(seed), TAG_SPLIT_ROOMS]).choice(len(ok), size=int(n_test), replace=False)
    test = {ok[int(i)] for i in pick}
    return {"train": [r for r in ok if r not in test], "test": [r for r in ok if r in test],
            "unmeshable": [r for r in order if r in unmeshable]}


def split_clips(clips: Sequence[dict], classes: Sequence[str], test_share: float, seed: int) -> dict:
    """Per class, round(test_share * n) test clips by a seeded permutation (ours: default_rng([seed, 102, class
    index])). Clips of one speech speaker are one unit (kept on one side); units are taken in permuted order until the
    class has at least its test count. clips: dicts with id, class and (speech) speaker, in the clip list's order."""
    out = {"train": {}, "test": {}, "multi_clip_speakers": {}, "test_counts": {}}
    for ci, cls in enumerate(classes):
        ids = [c for c in clips if c["class"] == cls]
        units: "OrderedDict[str, list]" = OrderedDict()
        for c in ids:
            key = f"speaker:{c['speaker']}" if c.get("speaker") not in (None, "") else f"clip:{c['id']}"
            units.setdefault(key, []).append(c["id"])
        multi = {k: v for k, v in units.items() if len(v) > 1}
        if multi:
            out["multi_clip_speakers"][cls] = multi
        n_test = int(round(float(test_share) * len(ids)))
        keys = list(units)
        perm = np.random.default_rng([int(seed), TAG_SPLIT_CLIPS, ci]).permutation(len(keys))
        test = []
        for i in perm:
            if len(test) >= n_test:
                break
            test += units[keys[int(i)]]
        tset = set(test)
        out["test"][cls] = [c["id"] for c in ids if c["id"] in tset]
        out["train"][cls] = [c["id"] for c in ids if c["id"] not in tset]
        out["test_counts"][cls] = {"wanted": n_test, "got": len(tset), "of": len(ids)}
    return out


def cmd_split(a, cfg: dict) -> int:
    gcfg = generator_config(cfg)
    order = frozen_order(cfg, gcfg)
    mat = material_config_path(gcfg, a.rlr_root, a.material_config)
    t0 = time.perf_counter()
    unmesh = {}
    for r in order:
        m = mesh_room(Path(a.scenes_root) / r, mat)
        if "skip_reason" in m:
            unmesh[r] = m["skip_reason"]
    rooms = split_rooms(order, unmesh, int(cfg["split"]["rooms"]["test_rooms"]), int(cfg["seed"]))
    passing, entries, excluded, _info = load_clips(cfg, gcfg, Path(a.clips_root))
    recs = [{"id": c.clip_id, "class": c.cls, "speaker": entries[c.clip_id].get("speaker")} for c in passing]
    cl = split_clips(recs, cfg["generator"]["classes"], float(cfg["split"]["clips"]["test_share"]), int(cfg["seed"]))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    split = {"schema": SCHEMA, "seed": int(cfg["seed"]), "rooms": rooms,
             "clips": {"train": cl["train"], "test": cl["test"]}}
    write_new(out / "split.json", json.dumps(split, indent=1) + "\n")
    report = {"unmeshable_reasons": unmesh, "n_order": len(order), "n_meshable": len(order) - len(unmesh),
              "clip_test_counts": cl["test_counts"], "multi_clip_speakers": cl["multi_clip_speakers"],
              "clips_excluded_by_quiet_rule": excluded,
              "clip_longest_quiet_s": {c.clip_id: c.longest_quiet_s for c in passing},
              "config_sha256": s2.sha256_file(_paths.EXP / "config.yaml"), "split_s": time.perf_counter() - t0}
    write_new(out / "split_report.json", json.dumps(report, indent=1, default=float) + "\n")
    print(f"[split] {report['n_meshable']} meshable of {len(order)} rooms ({len(unmesh)} unmeshable); "
          f"{len(rooms['train'])} train / {len(rooms['test'])} test rooms; clips test "
          + ", ".join(f"{k} {v['got']}/{v['of']}" for k, v in cl["test_counts"].items())
          + ("; SPEAKERS WITH SEVERAL CLIPS: " + json.dumps(cl["multi_clip_speakers"]) if cl["multi_clip_speakers"] else
             "; every speech speaker has one passing clip"))
    return 0


# ----------------------------------------------------------------------------- designs
def blocks(cfg: dict) -> List[tuple]:
    """(level, length_s, set, count) for every block of config counts, in a fixed order."""
    out = []
    for level in common.LEVELS:
        for length_key in sorted(cfg["counts"], key=float):
            for set_name, n in cfg["counts"][length_key].items():
                out.append((level, float(length_key), set_name, int(n)))
    return out


def set_sides(cfg: dict, level: str, set_name: str) -> tuple:
    """(room side, clip side) of a set; test_30 takes the set config sets.test_30 names for the level."""
    s = cfg["sets"][set_name]
    if set_name == "test_30":
        s = cfg["sets"][s[level]]
    return s["rooms"], s["clips"]


def scene_rng(seed: int, level: str, length_s: float, set_name: str, index: int, what: str) -> np.random.Generator:
    """Independent seeded stream per scene and purpose (ours), as the generator's pair_rng."""
    return np.random.default_rng([int(seed), LEVEL_INDEX[level], int(round(float(length_s))), SET_INDEX[set_name],
                                  int(index), TAG[what]])


def wrap_deg(a: float) -> float:
    """Into (-180, 180]."""
    w = (float(a) + 180.0) % 360.0 - 180.0
    return 180.0 if w == -180.0 else w


def draw_design(cfg: dict, level: str, length_s: float, set_name: str, index: int,
                clips_by_class: Dict[str, List[str]], clip_samples: Dict[str, int]) -> dict:
    """The listener-frame design of one still scene (PLAN section 1, config levels), from seeded streams that do not
    depend on placement. clips_by_class: the set's clip side, per class, in a fixed order."""
    lv = cfg["levels"][level]
    seed = int(cfg["seed"])
    rd = scene_rng(seed, level, length_s, set_name, index, "design")
    n = int(lv["n_sources"])
    if level == "R1":
        if lv["azimuth_deg"] != "uniform_circle":
            raise ValueError(lv["azimuth_deg"])
        az = [float(rd.uniform(-180.0, 180.0))]
    elif level == "R2":
        az = [float(rd.uniform(*lv["left_deg"])), float(rd.uniform(*lv["right_deg"]))]   # ours: s0 left, s1 right
    elif level == "R3":
        if lv["first_deg"] != "uniform_circle" or lv["separation_sign"] != "random":
            raise ValueError(lv)
        a0 = float(rd.uniform(-180.0, 180.0))
        sep = float(rd.uniform(*lv["separation_deg"]))
        sign = 1.0 if rd.random() < 0.5 else -1.0
        az = [a0, a0 + sign * sep]
    else:
        raise ValueError(level)
    az = [wrap_deg(x) for x in az]
    dist = [float(x) for x in rd.uniform(lv["distance_m"][0], lv["distance_m"][1], size=n)]
    # classes: R1 uniform over the classes; R2, R3 one of the unordered pairs of distinct classes uniformly, then a
    # seeded coin (ours) for which position gets which class
    classes = list(cfg["generator"]["classes"])
    rc = scene_rng(seed, level, length_s, set_name, index, "classes")
    if n == 1:
        if cfg["levels"]["R1_class"] != "uniform":
            raise ValueError(cfg["levels"]["R1_class"])
        cls = [classes[int(rc.integers(len(classes)))]]
    else:
        if cfg["levels"]["class_pairs"] != "uniform_unordered_distinct":
            raise ValueError(cfg["levels"]["class_pairs"])
        pairs = list(itertools.combinations(classes, 2))
        pair = pairs[int(rc.integers(len(pairs)))]
        cls = list(pair) if rc.random() < 0.5 else [pair[1], pair[0]]
    rk = scene_rng(seed, level, length_s, set_name, index, "clips")
    clip_ids = []
    for c in cls:
        pool = clips_by_class[c]
        if not pool:
            raise ValueError(f"no clip of class {c} on this side")
        clip_ids.append(pool[int(rk.integers(len(pool)))])
    ro = scene_rng(seed, level, length_s, set_name, index, "offset")
    u = ro.random(n)                                       # the generator's rule: floor(u * clip length)
    offsets = [int(math.floor(float(u[i]) * int(clip_samples[clip_ids[i]]))) for i in range(n)]
    return {"level": level, "length_s": float(length_s), "set": set_name, "index": int(index),
            "sources": [{"source_id": f"s{i}", "class": cls[i], "clip_id": clip_ids[i], "azimuth_deg_design": az[i],
                         "distance_m_design": dist[i], "start_offset_samples": offsets[i]} for i in range(n)]}


def pair_design(design: dict, step_s: float, source_u: float) -> sl.PairDesign:
    """The scenelib form of a still design: one static track per source (one position), sounding all the time."""
    L = float(design["length_s"])
    n = sl.n_steps(L, step_s)
    tracks, specs = {}, []
    for s in design["sources"]:
        d, a = float(s["distance_m_design"]), math.radians(float(s["azimuth_deg_design"]))
        h = math.sqrt(max(d * d - source_u * source_u, 0.0))
        flu = np.array([[h * math.cos(a), h * math.sin(a), float(source_u)]])
        tracks[s["source_id"]] = sl.Track(s["source_id"], flu, False)
        specs.append(sl.SourceSpec(s["source_id"], [s["source_id"]] * n, [(0.0, L)]))
    return sl.PairDesign("still", tracks, {"still": specs}, {"level": design["level"]})


# ----------------------------------------------------------------------------- placement
def placement_settings(gcfg: dict) -> dict:
    pl = gcfg["placement"]
    if pl["line_of_sight"] not in ("every_source_every_step", "not_required"):
        raise ValueError(pl["line_of_sight"])
    return {"ear_height_m": float(gcfg["listener"]["ear_height_m"]), "clearance_m": float(pl["clearance_m"]),
            "require_los": pl["line_of_sight"] == "every_source_every_step",
            "min_distance_m": float(pl["min_source_distance_m"]), "end_margin_m": float(pl["los_end_margin_m"]),
            "source_u": float(pl["source_height_above_ears_m"])}


def room_walk(seed: int, level: str, length_s: float, set_name: str, rooms: Sequence[str]) -> List[str]:
    """Ours (config placement.room_walk: seeded_cycle): the set's rooms in a seeded order, walked cyclically."""
    perm = np.random.default_rng([int(seed), TAG_ROOM_WALK, LEVEL_INDEX[level], int(round(float(length_s))),
                                  SET_INDEX[set_name]]).permutation(len(rooms))
    return [rooms[int(i)] for i in perm]


def place_block(cfg: dict, ps: dict, level: str, length_s: float, set_name: str, n: int, split: dict,
                clip_samples: Dict[str, int], rooms_of: Callable[[str], dict], step_s: float, say=print) -> dict:
    """Scenes 0..n-1 of one block. Scene i takes the next room of the seeded cycle; a room with no pose after
    max_tries_per_room is recorded and the scene moves on to the next room (its placement stream continues there).
    rooms_of(room) -> {"mesh", "free"} or {"skip_reason"}."""
    room_side, clip_side = set_sides(cfg, level, set_name)
    rooms = list(split["rooms"][room_side])
    clips_by_class = split["clips"][clip_side]
    cycle = room_walk(cfg["seed"], level, length_s, set_name, rooms)
    max_tries = int(cfg["placement"]["max_tries_per_room"])
    seed = int(cfg["seed"])
    cursor = 0
    scenes, placements, failures = [], [], []
    for i in range(int(n)):
        uid = common.scene_uid(level, length_s, set_name, i)
        design = draw_design(cfg, level, length_s, set_name, i, clips_by_class, clip_samples)
        pd = pair_design(design, step_s, ps["source_u"])
        rng = scene_rng(seed, level, length_s, set_name, i, "place")
        t0 = time.perf_counter()
        skipped, plc, room = [], None, None
        while plc is None:
            if len(skipped) >= len(cycle):
                raise SystemExit(f"STOP: {uid}: no listener pose in any of the {len(cycle)} rooms of the set")
            room = cycle[cursor % len(cycle)]
            cursor += 1
            r = rooms_of(room)
            if "skip_reason" in r:            # cannot happen for rooms from split.json; guarded
                raise SystemExit(f"STOP: {room} of split.json cannot be meshed: {r['skip_reason']}")
            plc = sl.place_pair(pd, r["free"], r["mesh"].vertices, r["mesh"].faces, ps["ear_height_m"],
                                ps["require_los"], ps["min_distance_m"], ps["end_margin_m"], max_tries, rng)
            if plc is None:
                skipped.append(room)
                failures.append({"uid": uid, "room": room})
                say(f"[place] {uid}: no pose in {room} after {max_tries} tries; next room")
        place_s = time.perf_counter() - t0
        srcs = []
        for s in design["sources"]:
            rel = sl.relative(plc.eye, plc.fwd, plc.positions[s["source_id"]][0])
            srcs.append({"source_id": s["source_id"], "class": s["class"], "clip_id": s["clip_id"],
                         "azimuth_deg": round(rel["azimuth_deg"], 4), "distance_m": round(rel["distance_m"], 4),
                         "elevation_deg": round(rel["elevation_deg"], 4),
                         "start_offset_samples": s["start_offset_samples"]})
        scenes.append({"uid": uid, "level": level, "length_s": float(length_s), "set": set_name, "index": i,
                       "room": room, "room_split": room_side, "clip_split": clip_side, "sources": srcs,
                       "place": {"tries": int(plc.tries), "rooms_skipped": skipped, "place_s": round(place_s, 4)}})
        placements.append({"uid": uid, "room": room, "eye": plc.eye.tolist(), "fwd": plc.fwd.tolist(),
                           "heading_deg": float(plc.heading_deg),
                           "positions": {k: v[0].tolist() for k, v in plc.positions.items()},
                           "tries": int(plc.tries), "rejects": {k: int(v) for k, v in plc.rejects.items()}})
    return {"scenes": scenes, "placements": placements, "failures": failures}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def jsonl_text(rows: Sequence[dict]) -> str:
    return "".join(json.dumps(r, sort_keys=False) + "\n" for r in rows)


def write_new(path: Path, text: str) -> None:
    """Results are never overwritten."""
    path = Path(path)
    if path.exists():
        raise SystemExit(f"{path} exists; results are never overwritten")
    path.write_text(text, encoding="utf-8")


def place_all(cfg: dict, gcfg: dict, split: dict, clip_samples: Dict[str, int], rooms_of, limit: Optional[int] = None,
              say=print) -> dict:
    ps = placement_settings(gcfg)
    step_s = float(cfg["step_s"])
    if abs(step_s - float(gcfg["timing"]["step_s"])) > 1e-12:
        raise SystemExit("config step_s differs from the generator's step")
    scenes, placements, failures, per_block = [], [], [], {}
    for level, L, set_name, n in blocks(cfg):
        m = n if limit is None else min(n, int(limit))
        t0 = time.perf_counter()
        r = place_block(cfg, ps, level, L, set_name, m, split, clip_samples, rooms_of, step_s, say)
        scenes += r["scenes"]
        placements += r["placements"]
        failures += r["failures"]
        per_block[f"{level}-{int(L)}-{set_name}"] = {"scenes": m, "of": n, "wall_s": time.perf_counter() - t0}
        say(f"[place] {level} {int(L)} s {set_name}: {m} scenes in {per_block[f'{level}-{int(L)}-{set_name}']['wall_s']:.1f} s")
    return {"scenes": scenes, "placements": placements, "failures": failures, "per_block": per_block}


def summarise_place(res: dict, split: dict) -> dict:
    rooms = defaultdict(lambda: {"poses_used": 0, "no_pose_failures": 0, "rejects": Counter()})
    for s, p in zip(res["scenes"], res["placements"]):
        rooms[s["room"]]["poses_used"] += 1
        rooms[s["room"]]["rejects"].update(p["rejects"])
    for f in res["failures"]:
        rooms[f["room"]]["no_pose_failures"] += 1
    t = np.array([s["place"]["place_s"] for s in res["scenes"]]) if res["scenes"] else np.zeros(0)
    counts = Counter((s["set"], s["level"], int(s["length_s"])) for s in res["scenes"])
    return {"per_room": {k: {"poses_used": v["poses_used"], "no_pose_failures": v["no_pose_failures"],
                             "rejects_before_success": dict(v["rejects"])} for k, v in sorted(rooms.items())},
            "rooms_unmeshable": split["rooms"]["unmeshable"],
            "note_rejects": "rejection counts are summed over successful placements only: scenelib.place_pair returns "
                            "no counts when a room gives no pose (those are no_pose_failures)",
            "place_s": {"n": int(len(t)), "mean": float(t.mean()) if len(t) else None,
                        "median": float(np.median(t)) if len(t) else None, "max": float(t.max()) if len(t) else None,
                        "per_uid": {s["uid"]: s["place"]["place_s"] for s in res["scenes"]}},
            "counts": {f"{k[0]} {k[1]} {k[2]}": v for k, v in sorted(counts.items())},
            "per_block": res["per_block"]}


def cmd_place(a, cfg: dict) -> int:
    gcfg = generator_config(cfg)
    split = json.loads(Path(a.split).read_text(encoding="utf-8"))
    passing, _entries, _exc, _info = load_clips(cfg, gcfg, Path(a.clips_root))
    clip_samples = {c.clip_id: int(len(c.signal)) for c in passing}
    for side in ("train", "test"):
        for cls, ids in split["clips"][side].items():
            missing = [i for i in ids if i not in clip_samples]
            if missing:
                raise SystemExit(f"STOP: split clips not among the passing clips: {missing}")
    mat = material_config_path(gcfg, a.rlr_root, a.material_config)
    cache = RoomCache(Path(a.scenes_root), mat, placement_settings(gcfg)["clearance_m"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    res = place_all(cfg, gcfg, split, clip_samples, cache.get, a.limit)
    stext = jsonl_text(res["scenes"])
    write_new(out / "scenes.jsonl", stext)
    h = sha256_bytes(stext.encode("utf-8"))
    write_new(out / "placements.jsonl", jsonl_text([dict(p, scenes_sha256=h) for p in res["placements"]]))
    summ = summarise_place(res, split)
    summ.update({"limit": a.limit, "wall_s": time.perf_counter() - t0, "scenes_sha256": h,
                 "split_sha256": s2.sha256_file(a.split), "config_sha256": s2.sha256_file(_paths.EXP / "config.yaml"),
                 "repo_commit": os.environ.get("REPO_COMMIT", "not set"), "platform": platform.platform(),
                 "python": sys.version})
    write_new(out / "place_summary.json", json.dumps(summ, indent=1, default=float) + "\n")
    print(f"[place] {len(res['scenes'])} scenes in {summ['wall_s']:.1f} s; mean {summ['place_s']['mean']:.3f} s per "
          f"scene placement; {len(res['failures'])} room failures")
    return 0


# ----------------------------------------------------------------------------- render
def read_jsonl(path: Path) -> List[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def check_placements(scenes_path: Path, placements_path: Path) -> tuple:
    """(scenes, placements by uid). Refuses a placement file whose scenes_sha256 is not the sha256 of scenes.jsonl, or
    whose uids differ from it."""
    h = s2.sha256_file(scenes_path)
    scenes = read_jsonl(scenes_path)
    pls = read_jsonl(placements_path)
    bad = sorted({p.get("scenes_sha256") for p in pls} - {h})
    if bad:
        raise SystemExit(f"REFUSED: placements.jsonl belongs to scenes.jsonl {bad}, this scenes.jsonl is {h}")
    by = {p["uid"]: p for p in pls}
    if set(by) != {s["uid"] for s in scenes} or len(by) != len(pls):
        raise SystemExit("REFUSED: placements.jsonl and scenes.jsonl list different scenes")
    return scenes, by


class RlrResponder:
    """The default response function: one RLR context per source position (rlr_tracks.render_track with a single
    position), the room's mesh built as the generator does. Picklable; meshes cached per process."""

    def __init__(self, rlr_root, overrides: dict, hrtf, scenes_root, material_config, end_margin_m: float):
        self.rlr_root, self.overrides, self.hrtf = str(rlr_root), dict(overrides), str(hrtf)
        self.scenes_root, self.material_config, self.end_margin_m = str(scenes_root), str(material_config), float(end_margin_m)

    def __call__(self, room: str, eye, fwd, position) -> dict:
        import rlr_tracks
        m = _mesh_cached(Path(self.scenes_root), Path(self.material_config), room)
        r = rlr_tracks.render_track(Path(self.rlr_root), self.overrides, Path(self.hrtf), m.vertices, m.faces,
                                    np.asarray(eye, float), np.asarray(fwd, float),
                                    np.asarray(position, float)[None, :], self.end_margin_m)
        return {"ir": r["irs"][0], "los_engine": bool(r["los_engine"][0]), "all_zero": bool(r["all_zero"][0]),
                "time_s": float(r["total_s"])}


_MESHES: "OrderedDict[str, object]" = OrderedDict()


def _mesh_cached(scenes_root: Path, material_config: Path, room: str):
    if room not in _MESHES:
        r = mesh_room(scenes_root / room, material_config)
        if "skip_reason" in r:
            raise RuntimeError(f"{room}: {r['skip_reason']}")
        _MESHES[room] = r["mesh"]
        while len(_MESHES) > 4:
            _MESHES.popitem(last=False)
    return _MESHES[room]


def mix_static(dry_sources: Sequence[np.ndarray], irs: Sequence[np.ndarray], n_steps: int, step_samples: int,
               crossfade_samples: int) -> np.ndarray:
    """Sum of the sources, each through one response for every step (scenelib.render_source with the same response
    object at every step, which is one full convolution)."""
    mix = np.zeros((2, int(n_steps) * int(step_samples)))
    for dry, ir in zip(dry_sources, irs):
        mix += sl.render_source(dry, [ir] * int(n_steps), int(step_samples), int(crossfade_samples))
    return mix


def render_scene(job: dict) -> dict:
    """One scene: responses, checks as generate_scenes.render_pair (all-zero response, engine line of sight), mix,
    audio/<uid>.wav (float32, two ears, channel 0 left), ground_truth/<uid>.json. Returns the render.jsonl record."""
    from scipy.io import wavfile
    t0 = time.perf_counter()
    sc, pl, st, out = job["scene"], job["placement"], job["settings"], Path(job["out"])
    respond = job["responder"]
    sr, step_s = int(st["sample_rate_hz"]), float(st["step_s"])
    N = sr * step_s
    if abs(N - round(N)) > 1e-9:
        raise RuntimeError("step is not a whole number of samples")
    N, C = int(round(N)), int(round(float(st["crossfade_s"]) * sr))
    nst = sl.n_steps(float(sc["length_s"]), step_s)
    n_samples = nst * N
    problems, irs, drys, src_recs, resp_s = [], [], [], [], 0.0
    eye, fwd = np.asarray(pl["eye"], float), np.asarray(pl["fwd"], float)
    for s in sc["sources"]:
        pos = np.asarray(pl["positions"][s["source_id"]], float)
        rel = sl.relative(eye, fwd, pos)
        if abs(((rel["azimuth_deg"] - s["azimuth_deg"] + 180.0) % 360.0) - 180.0) > 1e-3:
            problems.append(f"{s['source_id']}: placement azimuth {rel['azimuth_deg']:.4f} differs from scenes.jsonl")
        r = respond(pl["room"], eye, fwd, pos)
        resp_s += float(r.get("time_s", 0.0))
        if r["all_zero"]:
            problems.append(f"{s['source_id']}: all-zero response")
        if st["require_los"] and not r["los_engine"]:
            problems.append(f"{s['source_id']}: engine line of sight blocked (numpy test said clear)")
        clip = job["clips"][s["clip_id"]]
        if not 0 <= int(s["start_offset_samples"]) < len(clip):
            problems.append(f"{s['source_id']}: start offset outside the clip")
        irs.append(r["ir"])
        drys.append(sl.dry_signal(clip, [(0.0, float(sc["length_s"]))], n_samples, sr, int(s["start_offset_samples"]),
                                  float(st["edge_ramp_s"])))
        src_recs.append(dict(s, los_engine=bool(r["los_engine"]), ir_samples=int(np.asarray(r["ir"]).shape[-1])))
    rec = {"uid": sc["uid"], "problems": problems, "response_s": resp_s}
    if problems:
        return dict(rec, status="failed", render_s=time.perf_counter() - t0)
    mix = mix_static(drys, irs, nst, N, C)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    (out / "ground_truth").mkdir(parents=True, exist_ok=True)
    wavfile.write(str(out / "audio" / f"{sc['uid']}.wav"), sr, mix.T.astype(np.float32))
    gt = {"schema": SCHEMA, **{k: v for k, v in sc.items() if k not in ("sources", "place")}, "sample_rate_hz": sr,
          "step_s": step_s, "listener": {"stays_in_place": True, "frame": "azimuth +left of the listener's heading, 0 "
                                         "ahead; elevation +up; distance from the ears (step2lib.source_direction)"},
          "sounding": "whole_length", "sources": src_recs}
    (out / "ground_truth" / f"{sc['uid']}.json").write_text(json.dumps(gt, indent=1), encoding="utf-8")
    return dict(rec, status="rendered", peak_abs=float(np.abs(mix).max()), rms_dbfs=s2.rms_dbfs(mix),
                render_s=time.perf_counter() - t0)


def render_settings(gcfg: dict, cfg: dict) -> dict:
    return {"sample_rate_hz": int(gcfg["rlr"]["sample_rate_hz"]), "step_s": float(cfg["step_s"]),
            "crossfade_s": float(gcfg["timing"]["crossfade_s"]), "edge_ramp_s": float(gcfg["sound"]["edge_ramp_s"]),
            "require_los": gcfg["placement"]["line_of_sight"] == "every_source_every_step"}


def render_run(run: Path, scenes: Sequence[dict], placements: Dict[str, dict], clips: Dict[str, np.ndarray],
               responder, settings: dict, uids: Optional[Sequence[str]] = None, workers: int = 0, say=print) -> dict:
    """Render the scenes (all, or uids), resumable: a uid already rendered (render.jsonl says so and its wav exists)
    is skipped. workers 0: in this process; else that many spawned processes. Appends to render.jsonl."""
    run = Path(run)
    log = run / "render.jsonl"
    done = set()
    if log.exists():
        for r in read_jsonl(log):
            if r.get("status") == "rendered" and (run / "audio" / f"{r['uid']}.wav").exists():
                done.add(r["uid"])
    want = [s for s in scenes if (uids is None or s["uid"] in set(uids)) and s["uid"] not in done]
    if uids is not None:
        unknown = set(uids) - {s["uid"] for s in scenes}
        if unknown:
            raise SystemExit(f"unknown uids: {sorted(unknown)[:5]}")
    want.sort(key=lambda s: (s["room"], s["uid"]))        # consecutive scenes of a room reuse its mesh
    jobs = [{"scene": s, "placement": placements[s["uid"]], "settings": settings, "out": str(run),
             "responder": responder, "clips": {x["clip_id"]: clips[x["clip_id"]] for x in s["sources"]}} for s in want]
    counts = Counter()

    def emit(rec):
        counts[rec["status"]] += 1
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=float) + "\n")
        say(f"[render] {rec['uid']}: {rec['status']}" + (f" {rec['problems']}" if rec.get("problems") else ""))

    if workers == 0:
        for j in jobs:
            try:
                emit(render_scene(j))
            except Exception as exc:  # noqa: BLE001  recorded, the run goes on
                emit({"uid": j["scene"]["uid"], "status": "error", "problems": [repr(exc)]})
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        from multiprocessing import get_context
        with ProcessPoolExecutor(max_workers=min(workers, max(1, len(jobs))), mp_context=get_context("spawn")) as ex:
            futs = {ex.submit(render_scene, j): j["scene"]["uid"] for j in jobs}
            for f in as_completed(futs):
                try:
                    emit(f.result())
                except Exception as exc:  # noqa: BLE001
                    emit({"uid": futs[f], "status": "error", "problems": [repr(exc)]})
    return {"skipped_already_rendered": len(done), "attempted": len(jobs), **counts}


def cmd_render(a, cfg: dict) -> int:
    gcfg = generator_config(cfg)
    run = Path(a.run)
    scenes, placements = check_placements(run / "scenes.jsonl", Path(a.placements or run / "placements.jsonl"))
    uids = None
    if a.uids:
        uids = [u for u in a.uids.split(",") if u]
    if a.listening:
        lu = json.loads(Path(a.listening).read_text(encoding="utf-8"))["uids"]
        uids = sorted(set(uids or []) | set(lu))
    import rlr_binding as rlr
    import rlr_tracks
    hashes = {"library": sl.sha256_file(rlr_tracks.library_path(a.rlr_root)), "hrtf": sl.sha256_file(a.hrtf)}
    want = {"library": gcfg["pins"]["rlr_library_sha256"], "hrtf": gcfg["rlr"]["hrtf"]["sha256"]}
    mism = {k: (hashes[k], want[k]) for k in hashes if hashes[k] != want[k]}
    if mism:
        raise SystemExit(f"REFUSED: sha256 mismatch {mism}")
    if rlr.struct_sizes() != rlr.EXPECTED_SIZES:
        raise SystemExit(f"REFUSED: ctypes struct sizes {rlr.struct_sizes()}")
    if not (run / "preflight.json").exists():         # the generator's preflight: side sign and source moves, once
        pf = rlr_tracks.preflight(a.rlr_root, gcfg["rlr"]["overrides"], a.hrtf, gcfg["rlr"]["preflight"],
                                  gcfg["rlr"]["direction_check"], float(gcfg["rlr"]["sample_rate_hz"]))
        (run / "preflight.json").write_text(json.dumps(pf, indent=2, default=float), encoding="utf-8")
        if not pf["pass"]:
            print("[preflight] FAIL: nothing rendered", file=sys.stderr)
            return 3
    passing, _e, _x, _i = load_clips(cfg, gcfg, Path(a.clips_root))
    clips = {c.clip_id: c.signal for c in passing}
    resp = RlrResponder(a.rlr_root, gcfg["rlr"]["overrides"], a.hrtf, a.scenes_root,
                        material_config_path(gcfg, a.rlr_root, None), gcfg["placement"]["los_end_margin_m"])
    t0 = time.perf_counter()
    res = render_run(run, scenes, placements, clips, resp, render_settings(gcfg, cfg), uids, int(a.workers))
    res["wall_s"] = time.perf_counter() - t0
    with open(run / "render_runs.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({**res, "argv": sys.argv, "hashes": hashes, "workers": int(a.workers),
                             "repo_commit": os.environ.get("REPO_COMMIT", "not set"),
                             "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
    print(f"[render] {res}")
    return 0 if not (res.get("failed") or res.get("error")) else 1


# ----------------------------------------------------------------------------- listening
def select_listening(cfg: dict, scenes: Sequence[dict]) -> dict:
    """config listening.per_level_and_length scenes per level and length, from config listening.from_sets (the 30 s
    entry names the set for every level), by a seeded choice (ours: default_rng([seed, 301, level, length]))."""
    ls = cfg["listening"]
    k = int(ls["per_level_and_length"])
    out = {}
    for level in common.LEVELS:
        for L in sorted({float(x) for x in cfg["lengths_s"]}):
            set_name = ls["from_sets"]["30"] if int(round(L)) == 30 else ls["from_sets"][level]
            pool = sorted(s["uid"] for s in scenes if s["level"] == level and float(s["length_s"]) == L
                          and s["set"] == set_name)
            if len(pool) < k:
                raise SystemExit(f"STOP: {level} {L} s {set_name}: {len(pool)} scenes placed, {k} needed")
            rng = np.random.default_rng([int(cfg["seed"]), TAG_LISTEN_PICK, LEVEL_INDEX[level], int(round(L))])
            out[f"{level}-{int(round(L))}"] = sorted(pool[int(i)] for i in rng.choice(len(pool), size=k, replace=False))
    return {"by_level_and_length": out, "uids": sorted(u for v in out.values() for u in v)}


def side_of(az: float) -> str:
    return "ahead or behind" if az in (0.0, 180.0) else ("left" if 0.0 < az < 180.0 else "right")


def listening_copies(cfg: dict, run: Path, out: Path, uids: Sequence[str], scenes: Dict[str, dict]) -> dict:
    """Blind listening copies as listen-v1's (scene generator LOG 2026-11-30): one shared gain for every copy so the
    loudest peak of the batch sits at -1 dBFS, 16-bit PCM at the render's rate. Names L01.. in a seeded shuffle (ours),
    the key in a separate file, and an answer sheet CSV with empty answer cells."""
    from scipy.io import wavfile
    if cfg["listening"]["shared_gain"] != "as_listen_v1":
        raise ValueError(cfg["listening"]["shared_gain"])
    out = Path(out)
    if out.exists():
        raise SystemExit(f"{out} exists; results are never overwritten")
    audio = {}
    for u in uids:
        sr, x = wavfile.read(str(Path(run) / "audio" / f"{u}.wav"))
        audio[u] = (sr, np.asarray(x, dtype=np.float64))
    peak = max(float(np.abs(x).max()) for _sr, x in audio.values())
    gain = 10 ** (-1.0 / 20.0) / peak
    order = [uids[int(i)] for i in np.random.default_rng([int(cfg["seed"]), TAG_LISTEN_SHUFFLE]).permutation(len(uids))]
    (out / "copies").mkdir(parents=True)
    key, rows = [], []
    width = max(2, len(str(len(order))))
    max_n = max(len(scenes[u]["sources"]) for u in order)
    for i, u in enumerate(order):
        name = f"L{i + 1:0{width}d}.wav"
        sr, x = audio[u]
        y = np.round(x * gain * 32767.0)
        if np.abs(y).max() > 32767:
            raise RuntimeError("listening copy would clip")
        wavfile.write(str(out / "copies" / name), sr, y.astype(np.int16))
        sc = scenes[u]
        key.append({"file": name, "uid": u, "level": sc["level"], "length_s": sc["length_s"],
                    "n_sources": len(sc["sources"]),
                    "sources": [{"class": s["class"], "azimuth_deg": s["azimuth_deg"], "side": side_of(s["azimuth_deg"])}
                                for s in sc["sources"]]})
        rows.append([name, ""] + [""] * max_n)
    (out / "key.json").write_text(json.dumps({"gain": gain, "gain_db": 20 * math.log10(gain), "batch_peak": peak,
                                              "files": key}, indent=1), encoding="utf-8")
    with open(out / "copies" / "answer_sheet.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "how_many_sources"] + [f"side_of_source_{j + 1}" for j in range(max_n)])
        w.writerows(rows)
    (out / "GAIN.txt").write_text(f"one shared gain for all {len(order)} copies: x {gain:.6f} ({20 * math.log10(gain):.2f} dB); "
                                  f"the batch's loudest peak {peak:.6f} sits at -1 dBFS; 16-bit PCM\n", encoding="utf-8")
    return {"gain": gain, "batch_peak": peak, "n": len(order)}


def cmd_listening(a, cfg: dict) -> int:
    run = Path(a.run)
    scenes = read_jsonl(run / "scenes.jsonl")
    if a.action == "select":
        sel = select_listening(cfg, scenes)
        write_new(Path(a.out or run / "listening.json"), json.dumps(sel, indent=1) + "\n")
        print(f"[listening] {len(sel['uids'])} scenes chosen")
        return 0
    sel = json.loads(Path(a.listening or run / "listening.json").read_text(encoding="utf-8"))
    r = listening_copies(cfg, run, Path(a.out or run / "listening-copies"), sel["uids"], {s["uid"]: s for s in scenes})
    print(f"[listening] {r}")
    return 0


# ----------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("split")
    p.add_argument("--scenes-root", type=Path, required=True)
    p.add_argument("--clips-root", type=Path, required=True)
    p.add_argument("--rlr-root", type=Path, default=None)
    p.add_argument("--material-config", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("place")
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--scenes-root", type=Path, required=True)
    p.add_argument("--clips-root", type=Path, required=True)
    p.add_argument("--rlr-root", type=Path, default=None)
    p.add_argument("--material-config", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=None, help="at most N scenes per (level, length, set): smoke runs")
    p = sub.add_parser("render")
    p.add_argument("--run", type=Path, required=True, help="folder with scenes.jsonl (and placements.jsonl)")
    p.add_argument("--placements", type=Path, default=None)
    p.add_argument("--scenes-root", type=Path, required=True)
    p.add_argument("--clips-root", type=Path, required=True)
    p.add_argument("--rlr-root", type=Path, required=True)
    p.add_argument("--hrtf", type=Path, required=True)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--uids", default=None, help="comma-separated subset")
    p.add_argument("--listening", type=Path, default=None, help="listening.json: render its scenes")
    p = sub.add_parser("listening")
    p.add_argument("action", choices=["select", "copies"])
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--listening", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    cfg = common.load_config(a.config)
    return {"split": cmd_split, "place": cmd_place, "render": cmd_render, "listening": cmd_listening}[a.cmd](a, cfg)


if __name__ == "__main__":
    sys.exit(main())
