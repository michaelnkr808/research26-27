"""Pure-numpy core of the scene generator (item 3 of the baseline evaluation plan). No RLR library, no scene files
needed: everything that decides a position, an interval, a ground-truth value or a sample of audio lives here and is
unit-tested on the Mac (test_scenelib.py). The RLR side is in rlr_tracks.py; the command is generate_scenes.py.

Frames and signs (the same as Step 2, ../../2026-11-26-step2-audio-check/PLAN.md section 3, and taken from step2lib so
there is one convention, not two):
- Scene geometry is in the InteriorGS ("GS") frame: right-handed, z up, metres.
- The listener stays in place for the whole scene: ears at eye = (x, y, ear_height), facing the horizontal unit
  vector fwd. left = up x fwd (step2lib.listener_axes).
- Listener frame: a point is given as (f, l, u) = metres ahead, metres to the left, metres above the ears. Scene point
  = eye + f fwd + l left + u up (to_scene). The inverse is step2lib.source_direction, which gives azimuth =
  atan2(v . left, v . fwd) in degrees (0 ahead, +90 left, -90 right, +-180 behind), elevation and distance. The ground
  truth uses step2lib.source_direction itself, so its sign is Step 2's by construction (and tested).
- Time: step k covers [k dt, (k+1) dt). A moving source is at path(k dt) during step k; its impulse response for step
  k is fully in effect from k dt + crossfade to (k+1) dt and is faded in linearly over the first crossfade seconds
  (SoundSpaces 2.0 crossfade, as Step 2).
- Sounding intervals are the source's own emission times (the gate is open), in seconds from the start of the scene,
  half open [start, end). At the ears a sound starts d / c later (d the distance, c the speed of sound in the engine)
  and its reverberation continues after end. Before t = 0 every source is silent.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
STEP2_SRC = Path(os.environ.get("STEP2_SRC") or HERE.parents[1] / "2026-11-26-step2-audio-check" / "src")
SHARED = Path(os.environ.get("HEAR_LAB_SRC") or HERE.parents[2] / "src")
for _p in (str(STEP2_SRC), str(SHARED)):
    if _p not in sys.path:
        sys.path.append(_p)

import step2lib as s2  # noqa: E402

UP = np.array([0.0, 0.0, 1.0])
SCENARIOS = ("a_gap", "b_cross", "c_same_class")
VARIANTS = ("hard", "control")


# ----------------------------------------------------------------------------- frames
def heading_forward(heading_deg: float) -> np.ndarray:
    h = math.radians(float(heading_deg))
    return np.array([math.cos(h), math.sin(h), 0.0])


def to_scene(eye, fwd, flu) -> np.ndarray:
    """Listener-frame points (..., 3) as (ahead, left, up) metres -> GS-frame points."""
    f, left, _r, up = s2.listener_axes(fwd)
    p = np.asarray(flu, dtype=np.float64)
    return np.asarray(eye, dtype=np.float64) + p[..., 0:1] * f + p[..., 1:2] * left + p[..., 2:3] * up


def relative(eye, fwd, point) -> dict:
    """Listener-relative azimuth, elevation, distance (step2lib.source_direction; azimuth +left)."""
    d = s2.source_direction(eye, fwd, point)
    return {"azimuth_deg": d["azimuth_deg"], "elevation_deg": d["elevation_deg"], "distance_m": d["distance_m"]}


# ----------------------------------------------------------------------------- scenario geometry (listener frame)
@dataclass
class Track:
    """One geometric path of a sound source, sampled once per step (moving) or a single position (static)."""
    name: str
    flu: np.ndarray            # (n_positions, 3) listener frame; n_positions is n_steps or 1
    moving: bool

    def position_index(self, k: int) -> int:
        return k if self.moving else 0


@dataclass
class SourceSpec:
    """One sound source of one variant: which track's impulse response it uses at each step, and when it sounds."""
    source_id: str
    track_per_step: List[str]  # track name per step
    intervals: List[Tuple[float, float]]


@dataclass
class PairDesign:
    scenario: str
    tracks: Dict[str, Track]
    variants: Dict[str, List[SourceSpec]]
    params: dict = field(default_factory=dict)


def n_steps(length_s: float, step_s: float) -> int:
    n = float(length_s) / float(step_s)
    if abs(n - round(n)) > 1e-9:
        raise ValueError(f"length {length_s} s is not a whole number of {step_s} s steps")
    return int(round(n))


def step_times(length_s: float, step_s: float) -> np.ndarray:
    return np.arange(n_steps(length_s, step_s)) * float(step_s)


def lateral_line(depth_m: float, l0: float, l1: float, u: float, t: np.ndarray, length_s: float) -> np.ndarray:
    """Straight path at constant speed, depth_m ahead of the listener, lateral offset from l0 (at t = 0) to l1 (at
    t = length_s), height u above the ears."""
    s = np.asarray(t, dtype=np.float64) / float(length_s)
    return np.stack([np.full_like(s, float(depth_m)), l0 + (l1 - l0) * s, np.full_like(s, float(u))], axis=1)


def design_pair(scenario: str, scfg: dict, length_s: float, step_s: float, source_u: float,
                rng: np.random.Generator) -> PairDesign:
    """The hard variant and its control for one scenario, in the listener frame (PLAN.md, "Scenarios")."""
    t = step_times(length_s, step_s)
    n = len(t)
    whole = [(0.0, float(length_s))]
    if scenario == "a_gap":
        D, w = float(scfg["depth_m"]), float(scfg["half_width_m"])
        sgn = 1.0 if rng.random() < 0.5 else -1.0          # starts on the left (+1) or on the right (-1)
        tr = Track("path", lateral_line(D, sgn * w, -sgn * w, source_u, t, length_s), True)
        g0, g1 = (float(x) for x in scfg["gap_s"])
        if not (0.0 < g0 < g1 < length_s):
            raise ValueError("gap must lie inside the scene")
        hard = [SourceSpec("s0", ["path"] * n, [(0.0, g0), (g1, float(length_s))])]
        ctrl = [SourceSpec("s0", ["path"] * n, whole)]
        return PairDesign(scenario, {"path": tr}, {"hard": hard, "control": ctrl},
                          {"start_side": "left" if sgn > 0 else "right", "gap_s": [g0, g1]})
    if scenario == "b_cross":
        D, w = float(scfg["depth_m"]), float(scfg["half_width_m"])
        tl = Track("left_to_right", lateral_line(D, +w, -w, source_u, t, length_s), True)
        tr_ = Track("right_to_left", lateral_line(D, -w, +w, source_u, t, length_s), True)
        meet = float(length_s) / 2.0
        km = meet / float(step_s)
        if abs(km - round(km)) > 1e-9:
            raise ValueError("the meeting time must fall on a step boundary")
        km = int(round(km))
        # s0 starts on the left and s1 on the right in both variants; which clip each gets is the seeded clip
        # choice (choose_clips), so no separate side draw is needed
        hard = [SourceSpec("s0", ["left_to_right"] * n, whole),
                SourceSpec("s1", ["right_to_left"] * n, whole)]
        # control: the two meet in the middle at the same moment and each goes back to its own side. From the
        # meeting step on, s0 uses the right_to_left path (which runs from the middle back to the left) and s1 the
        # left_to_right path: the occupied positions are the same as in the hard variant at every step, only who is
        # where after the meeting differs.
        ctrl = [SourceSpec("s0", ["left_to_right"] * km + ["right_to_left"] * (n - km), whole),
                SourceSpec("s1", ["right_to_left"] * km + ["left_to_right"] * (n - km), whole)]
        return PairDesign(scenario, {"left_to_right": tl, "right_to_left": tr_}, {"hard": hard, "control": ctrl},
                          {"meeting_s": meet, "meeting_step": km})
    if scenario == "c_same_class":
        k = int(scfg["n_sources"])
        az = sample_azimuths(rng, k, float(scfg["min_separation_deg"]), float(scfg["azimuth_range_deg"]))
        dist = rng.uniform(float(scfg["distance_m"][0]), float(scfg["distance_m"][1]), size=k)
        ivs = [tuple(float(x) for x in iv) for iv in scfg["intervals_s"]]
        if len(ivs) != k:
            raise ValueError("one interval per source")
        order = rng.permutation(k)                         # which position gets which interval
        tracks, hard, ctrl = {}, [], []
        for i in range(k):
            h = math.sqrt(max(dist[i] ** 2 - source_u ** 2, 0.0))
            flu = np.array([[h * math.cos(math.radians(az[i])), h * math.sin(math.radians(az[i])), source_u]])
            tracks[f"pos{i}"] = Track(f"pos{i}", flu, False)
            hard.append(SourceSpec(f"s{i}", [f"pos{i}"] * n, [ivs[int(order[i])]]))
            ctrl.append(SourceSpec(f"s{i}", [f"pos{i}"] * n, [ivs[int(order[i])]]))
        return PairDesign(scenario, tracks, {"hard": hard, "control": ctrl},
                          {"azimuths_deg_design": [float(x) for x in az]})
    raise ValueError(scenario)


def sample_azimuths(rng, k: int, min_sep_deg: float, half_range_deg: float, tries: int = 10000) -> np.ndarray:
    """k azimuths uniform in [-half_range, +half_range], every pair at least min_sep apart (circular difference)."""
    for _ in range(tries):
        a = rng.uniform(-half_range_deg, half_range_deg, size=k)
        d = np.abs((a[:, None] - a[None, :] + 180.0) % 360.0 - 180.0)
        np.fill_diagonal(d, 360.0)
        if d.min() >= min_sep_deg:
            return a
    raise ValueError("cannot place azimuths with that separation")


# ----------------------------------------------------------------------------- free space and line of sight
def point_in_polygon(xy, poly) -> bool:
    x, y = float(xy[0]), float(xy[1])
    P = np.asarray(poly, dtype=np.float64)[:, :2]
    inside = False
    j = len(P) - 1
    for i in range(len(P)):
        xi, yi, xj, yj = P[i, 0], P[i, 1], P[j, 0], P[j, 1]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def seg_point_distance_2d(p, a, b) -> float:
    p, a, b = (np.asarray(v, dtype=np.float64)[:2] for v in (p, a, b))
    d = b - a
    L2 = float(d @ d)
    s = 0.0 if L2 == 0 else min(1.0, max(0.0, float((p - a) @ d) / L2))
    return float(np.linalg.norm(p - (a + s * d)))


class FreeSpace:
    """Free-space test on the InteriorGS floor plan and boxes (structure.json, labels.json):
    a point is free when it is inside a room profile, at least clearance from every wall slab (door and window
    holes are ignored, which only makes the test stricter), at least clearance from every furniture box (the same
    boxes the acoustic mesh holds: geometry.STRUCTURAL_LABELS are skipped), and between floor + clearance and
    ceiling - clearance."""

    def __init__(self, structure: dict, labels: list, clearance_m: float):
        import geometry
        self.c = float(clearance_m)
        self.rooms = [np.asarray(r["profile"], dtype=np.float64)[:, :2] for r in structure.get("rooms", [])]
        self.walls = [(np.asarray(w["location"][0], float), np.asarray(w["location"][1], float),
                       0.5 * float(w["thickness"])) for w in structure.get("walls", [])]
        self.ceiling_z = max((float(w["height"]) for w in structure.get("walls", [])), default=0.0)
        self.boxes = []
        for e in labels:
            if "bounding_box" not in e or str(e.get("label", "")).strip().lower() in geometry.STRUCTURAL_LABELS:
                continue
            c = geometry.box_corners(e)
            self.boxes.append(_box_test(c))
        areas = np.array([abs(_area(r)) for r in self.rooms])
        self.room_weights = areas / areas.sum() if len(areas) and areas.sum() > 0 else areas

    def is_free(self, p) -> bool:
        p = np.asarray(p, dtype=np.float64)
        if not (self.c <= p[2] <= self.ceiling_z - self.c):
            return False
        if not any(point_in_polygon(p, r) for r in self.rooms):
            return False
        for a, b, half in self.walls:
            if seg_point_distance_2d(p, a, b) < half + self.c:
                return False
        for inside in self.boxes:
            if inside(p, self.c):
                return False
        return True

    def sample_floor_point(self, rng, tries: int = 1000) -> Optional[np.ndarray]:
        """Uniform (x, y) inside the room profiles: a room by area, then rejection inside its bounding box."""
        if not len(self.rooms):
            return None
        r = self.rooms[int(rng.choice(len(self.rooms), p=self.room_weights))]
        lo, hi = r.min(axis=0), r.max(axis=0)
        for _ in range(tries):
            xy = rng.uniform(lo, hi)
            if point_in_polygon(xy, r):
                return xy
        return None


def _area(poly) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def _box_test(corners: np.ndarray):
    """inside(p, margin) for an oriented box given by its 8 corners (c3lib.box_frame); boxes whose corners do not form
    a box fall back to their axis-aligned bounds (as geometry does for the mesh)."""
    import c3lib
    try:
        o, edges = c3lib.box_frame(corners)
        lens = np.linalg.norm(edges, axis=1)
        units = [e / L if L > 0 else None for e, L in zip(edges, lens)]

        def inside(p, m):
            rel = np.asarray(p, dtype=np.float64) - o
            for u, L in zip(units, lens):
                if u is None:
                    continue
                t = float(rel @ u)
                if t < -m or t > L + m:
                    return False
            return True
        return inside
    except ValueError:
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        return lambda p, m: bool(np.all(np.asarray(p) >= lo - m) and np.all(np.asarray(p) <= hi + m))


def segments_blocked(a: np.ndarray, bs: np.ndarray, vertices: np.ndarray, faces: np.ndarray,
                     end_margin_m: float) -> np.ndarray:
    """For each segment a -> bs[i]: True if it crosses a triangle of the mesh (Moller-Trumbore), the first and last
    end_margin_m of the segment excluded (as Step 2's line-of-sight test through RLRA_TraceRayAnyHit)."""
    a = np.asarray(a, dtype=np.float64)
    bs = np.atleast_2d(np.asarray(bs, dtype=np.float64))
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    out = np.zeros(len(bs), dtype=bool)
    if len(F) == 0:
        return out
    lo = np.minimum(a, bs.min(axis=0)) - 1e-6
    hi = np.maximum(a, bs.max(axis=0)) + 1e-6
    T = V[F]                                            # (M, 3, 3)
    keep = np.all(T.max(axis=1) >= lo, axis=1) & np.all(T.min(axis=1) <= hi, axis=1)
    T = T[keep]
    if len(T) == 0:
        return out
    v0, e1, e2 = T[:, 0], T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    for i, b in enumerate(bs):
        d = b - a
        L = float(np.linalg.norm(d))
        if L <= 2 * end_margin_m:
            continue
        pvec = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, pvec)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tvec = a - v0
        u = np.einsum("ij,ij->i", tvec, pvec) * inv
        qvec = np.cross(tvec, e1)
        v = (qvec @ d) * inv
        t = np.einsum("ij,ij->i", e2, qvec) * inv
        tmin, tmax = end_margin_m / L, 1.0 - end_margin_m / L
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= tmin) & (t <= tmax)
        out[i] = bool(hit.any())
    return out


@dataclass
class Placement:
    eye: np.ndarray
    fwd: np.ndarray
    heading_deg: float
    tries: int
    positions: Dict[str, np.ndarray]   # track name -> (n_positions, 3) GS frame
    los: Dict[str, np.ndarray]         # track name -> (n_positions,) bool, numpy line of sight
    rejects: Dict[str, int]


def place_pair(design: PairDesign, free: FreeSpace, vertices, faces, ear_height_m: float, require_los: bool,
               min_distance_m: float, end_margin_m: float, max_tries: int, rng) -> Optional[Placement]:
    """Seeded rejection sampling of a listener pose (uniform floor point in the rooms, uniform heading) such that
    the listener and every position of every track are in free space, every position is at least min_distance_m
    from the ears, and (require_los) every position has line of sight to the ears. Returns None after max_tries."""
    rejects = {"no_floor_point": 0, "listener_not_free": 0, "source_not_free": 0, "too_close": 0, "no_los": 0}
    for k in range(1, max_tries + 1):
        xy = free.sample_floor_point(rng)
        h = float(rng.uniform(0.0, 360.0))
        if xy is None:
            rejects["no_floor_point"] += 1
            continue
        eye = np.array([xy[0], xy[1], float(ear_height_m)])
        if not free.is_free(eye):
            rejects["listener_not_free"] += 1
            continue
        fwd = heading_forward(h)
        pos = {n: to_scene(eye, fwd, tr.flu) for n, tr in design.tracks.items()}
        allp = np.concatenate(list(pos.values()))
        if np.linalg.norm(allp - eye, axis=1).min() < min_distance_m:
            rejects["too_close"] += 1
            continue
        if not all(free.is_free(p) for p in allp):
            rejects["source_not_free"] += 1
            continue
        los = {n: ~segments_blocked(eye, p, vertices, faces, end_margin_m) for n, p in pos.items()}
        if require_los and not all(v.all() for v in los.values()):
            rejects["no_los"] += 1
            continue
        return Placement(eye, fwd, h, k, pos, los, rejects)
    return None


# ----------------------------------------------------------------------------- clips
@dataclass
class Clip:
    clip_id: str
    cls: str
    licence: str
    use: str                     # "listening_only" or "scored"
    signal: Optional[np.ndarray] = None
    longest_quiet_s: Optional[float] = None   # longest_quiet_stretch_s of the loaded clip (clip_rules.max_quiet_stretch_s)


def quiet_frames(x: np.ndarray, sr: int) -> np.ndarray:
    """Per 10 ms frame (the remainder shorter than a frame dropped): True when the frame's RMS is more than 40 dB below
    the loudest frame. The frames of generate_scenes.quiet_share (its mean is that share; tested)."""
    fr = max(1, int(0.01 * sr))
    n = len(x) // fr
    if n == 0:
        return np.zeros(0, dtype=bool)
    e = np.sqrt(np.mean(np.asarray(x[: n * fr], dtype=np.float64).reshape(n, fr) ** 2, axis=1))
    return e < e.max() * 10 ** (-40 / 20)


def loudest_frame_rms(x: np.ndarray, sr: int) -> float:
    """RMS of the loudest 10 ms frame (the reference of quiet_frames)."""
    fr = max(1, int(0.01 * sr))
    n = len(x) // fr
    if n == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.asarray(x[: n * fr], dtype=np.float64).reshape(n, fr) ** 2, axis=1)).max())


def source_audibility(dry: np.ndarray, clip_signal: np.ndarray, intervals, sr: int, windows: dict) -> dict:
    """Audibility record of one source (added 2026-12-01 for the scored run): the emitted signal (dry, scene time,
    sample 0 = t 0) cut into 10 ms frames from t = 0; a frame is non-quiet when its RMS is not more than 40 dB below the
    clip's loudest frame (the quiet_frames rule, with the clip's own reference). Seconds of non-quiet frames lying
    wholly inside each sounding interval, and inside each named window [a, b) (seconds)."""
    fr = max(1, int(0.01 * sr))
    n = len(dry) // fr
    ref = loudest_frame_rms(clip_signal, sr)
    e = np.sqrt(np.mean(np.asarray(dry[: n * fr], dtype=np.float64).reshape(n, fr) ** 2, axis=1))
    loud = e >= ref * 10 ** (-40 / 20) if ref > 0 else np.zeros(n, dtype=bool)
    loud &= e > 0
    starts = np.arange(n) * fr

    def secs(a, b):
        i0, i1 = a * sr - 1e-6, b * sr + 1e-6
        inside = (starts >= i0) & (starts + fr <= i1)
        return round(float(np.sum(loud & inside)) * fr / sr, 6)
    return {"nonquiet_s_by_interval": [secs(float(a), float(b)) for a, b in intervals],
            "nonquiet_s_window": {k: secs(float(w[0]), float(w[1])) for k, w in windows.items()}}


def longest_quiet_stretch_s(x: np.ndarray, sr: int) -> float:
    """Longest run of quiet 10 ms frames (quiet_frames) over the looped clip, so a quiet end joins a quiet start
    (wrap-around), in seconds. A last partial frame (under 10 ms) counts with its own length and the same reference,
    so the loop covers the whole clip. Every frame quiet: inf. Added 2026-12-01 for the scored run's clip rule
    (clip_rules.max_quiet_stretch_s; PLAN amendment of that date)."""
    x = np.asarray(x, dtype=np.float64)
    q = quiet_frames(x, sr)
    if len(q) == 0 or not np.any(x):                         # an all-zero clip has no loudest frame: all quiet
        return math.inf
    fr = max(1, int(0.01 * sr))
    dur = np.full(len(q), fr, dtype=np.int64)               # frame lengths in samples
    rem = len(x) - len(q) * fr
    if rem > 0:                                             # the last partial frame keeps its own length (not dropped),
        tail = float(np.sqrt(np.mean(x[len(q) * fr:] ** 2)))   # so the loop is the whole clip; same reference
        q = np.append(q, tail < loudest_frame_rms(x, sr) * 10 ** (-40 / 20))
        dur = np.append(dur, rem)
    if q.all():
        return math.inf
    if not q.any():
        return 0.0
    k = int(np.argmin(q))                                  # start the circle at a sounding frame
    r, d = np.concatenate([q[k:], q[:k]]), np.concatenate([dur[k:], dur[:k]])
    best = run = 0
    for v, n in zip(r, d):
        run = run + int(n) if v else 0
        best = max(best, run)
    return best / float(sr)


def assign_clips(scenario: str, variant: str, n_slots: int, clips: Sequence[Clip], rules: dict, rng) -> dict:
    """Clips for the slots of one variant, or {"error": why} when the clip list cannot satisfy the rule.
    a_gap: any clip. c_same_class hard: rules["c_hard_class"] set (2026-12-01) fixes the class (no draw). b_cross: rules["b_cross"] ("distinct_classes" PROPOSED, or "distinct_clips", or "any").
    c_same_class hard: one class for every slot, distinct clips of it when there are enough, else (if
    rules["c_allow_repeated_clip"]) the same clip repeated. c_same_class control: n_slots distinct classes."""
    by_class: Dict[str, List[Clip]] = {}
    for c in clips:
        by_class.setdefault(c.cls, []).append(c)
    classes = sorted(by_class)
    if not clips:
        return {"error": "no clips"}

    def pick(seq):
        return seq[int(rng.integers(len(seq)))]

    if scenario == "a_gap":
        return {"clips": [pick(list(clips)) for _ in range(n_slots)]}
    if scenario == "b_cross":
        rule = rules["b_cross"]
        if rule == "distinct_classes":
            if len(classes) < n_slots:
                return {"error": f"needs {n_slots} clips of different classes; the clip list has {len(classes)} class(es)"}
            cs = [classes[int(i)] for i in rng.choice(len(classes), size=n_slots, replace=False)]
            return {"clips": [pick(by_class[c]) for c in cs]}
        if rule == "distinct_clips":
            if len(clips) < n_slots:
                return {"error": f"needs {n_slots} different clips; the clip list has {len(clips)}"}
            return {"clips": [clips[int(i)] for i in rng.choice(len(clips), size=n_slots, replace=False)]}
        if rule == "any":
            return {"clips": [pick(list(clips)) for _ in range(n_slots)]}
        raise ValueError(rule)
    if scenario == "c_same_class":
        if variant == "hard":
            want = rules.get("c_hard_class")                 # absent or null: as the listening batch
            if want is not None:
                if want not in by_class:
                    return {"error": f"c_hard_class {want!r}: the clip list has no clip of that class"}
                c = want
            else:
                # a class with enough distinct clips if there is one; otherwise any class (then the clip repeats)
                full = [c for c in classes if len(by_class[c]) >= n_slots]
                c = pick(full) if full else pick(classes)
            pool = by_class[c]
            if len(pool) >= n_slots:
                return {"clips": [pool[int(i)] for i in rng.choice(len(pool), size=n_slots, replace=False)]}
            if rules["c_allow_repeated_clip"]:
                return {"clips": [pool[i % len(pool)] for i in range(n_slots)], "repeated_clip": True}
            return {"error": f"needs {n_slots} clips of class {c!r}; has {len(pool)}"}
        if len(classes) < n_slots:
            return {"error": f"needs {n_slots} clips of different classes; the clip list has {len(classes)} class(es)"}
        cs = [classes[int(i)] for i in rng.choice(len(classes), size=n_slots, replace=False)]
        return {"clips": [pick(by_class[c]) for c in cs]}
    raise ValueError(scenario)


# ----------------------------------------------------------------------------- signals
def gate(intervals, n_samples: int, sr: int, ramp_s: float) -> np.ndarray:
    """1 inside the intervals, 0 outside, with a linear ramp of ramp_s at each edge, inside the interval (so the
    signal is exactly zero outside every interval). Sample n is at time n / sr; an interval [a, b) covers the samples
    with a <= n / sr < b."""
    g = np.zeros(int(n_samples))
    r = int(round(float(ramp_s) * sr))
    for a, b in intervals:
        i0, i1 = int(math.ceil(a * sr - 1e-9)), min(int(math.ceil(b * sr - 1e-9)), int(n_samples))
        if i1 <= i0:
            continue
        seg = np.ones(i1 - i0)
        rr = min(r, (i1 - i0) // 2)
        if rr > 0:
            ramp = np.arange(1, rr + 1) / (rr + 1)
            seg[:rr] = ramp
            seg[-rr:] = ramp[::-1]
        g[i0:i1] = np.maximum(g[i0:i1], seg)
    return g


def dry_signal(clip: np.ndarray, intervals, n_samples: int, sr: int, offset: int, ramp_s: float) -> np.ndarray:
    """The source's emitted signal: its clip looped from sample offset, multiplied by the gate."""
    return s2.looped(clip, int(offset), int(n_samples)) * gate(intervals, n_samples, sr, ramp_s)


def _block(dry: np.ndarray, origin: int, ir: np.ndarray, start: int, n: int) -> np.ndarray:
    """Output samples [start, start + n) (scene time, sample 0 = t 0) of dry through ir (ch, L). dry[origin] is the
    sample at t = 0; samples outside dry are zero."""
    ir = np.atleast_2d(np.asarray(ir, dtype=np.float64))
    L = ir.shape[1]
    a = origin + start - (L - 1)
    b = origin + start + n
    seg = np.zeros(b - a)
    lo, hi = max(a, 0), min(b, len(dry))
    if hi > lo:
        seg[lo - a: hi - a] = dry[lo:hi]
    return np.stack([s2._valid_conv(seg, ir[c], n) for c in range(ir.shape[0])])


def render_source(dry: np.ndarray, irs: Sequence[np.ndarray], step_samples: int, crossfade_samples: int,
                  origin: int = 0) -> np.ndarray:
    """One source through its per-step impulse responses (irs[k] for step k), with Step 2's crossfade: the first
    crossfade_samples + 1 samples of each step after the first are (1 - w) old + w new, w = i / C, i = 0..C
    (step2lib.synthesize). When every step uses the same response object, one full convolution is used (identical
    result, tested)."""
    N, C = int(step_samples), int(crossfade_samples)
    if C > N:
        raise ValueError("crossfade longer than a step")
    ns = len(irs)
    if ns and all(x is irs[0] for x in irs):
        from scipy.signal import fftconvolve
        ir = np.atleast_2d(np.asarray(irs[0], dtype=np.float64))
        L = ir.shape[1]
        a = origin - (L - 1)
        seg = np.zeros(ns * N + L - 1)
        lo, hi = max(a, 0), min(origin + ns * N, len(dry))
        if hi > lo:
            seg[lo - a: hi - a] = dry[lo:hi]
        return np.stack([fftconvolve(seg, ir[c])[L - 1: L - 1 + ns * N] for c in range(ir.shape[0])])
    blocks, prev = [], None
    for k, ir in enumerate(irs):
        cur = _block(dry, origin, ir, k * N, N)
        if prev is not None and C > 0 and prev is not ir:
            old = _block(dry, origin, prev, k * N, N)
            w = np.arange(C + 1, dtype=np.float64) / C
            cur[:, : C + 1] = old[:, : C + 1] * (1.0 - w) + cur[:, : C + 1] * w
        blocks.append(cur)
        prev = ir
    return np.concatenate(blocks, axis=1) if blocks else np.zeros((2, 0))


def complement(intervals, length_s: float) -> List[Tuple[float, float]]:
    """The silent stretches of [0, length_s) between the sounding intervals."""
    out, t = [], 0.0
    for a, b in sorted((float(a), float(b)) for a, b in intervals):
        if a > t:
            out.append((t, a))
        t = max(t, b)
    if t < length_s:
        out.append((t, float(length_s)))
    return out


def interval_check(dry: np.ndarray, out: np.ndarray, intervals, sr: int, length_s: float, tail_s: float = 0.5) -> dict:
    """Self-check of one source's audio against its ground truth: the emitted signal must be exactly zero outside the
    sounding intervals; reported (no bar): the source's level at the ears in each interval, and in each silent stretch
    split into its first tail_s (propagation delay and reverberation of what came before) and the rest, in dB
    relative to the mean sounding level."""
    n = len(dry)
    g = gate(intervals, n, sr, 0.0) > 0
    out = np.atleast_2d(out)

    def lvl(a, b):
        i0, i1 = int(round(a * sr)), int(round(b * sr))
        if i1 <= i0:
            return None
        r = float(np.sqrt(np.mean(out[:, i0:i1] ** 2)))
        return r
    snd = [lvl(a, b) for a, b in intervals]
    ref = float(np.mean([x for x in snd if x])) if any(snd) else 0.0

    def db(x):
        return None if x is None or ref == 0 else (20 * math.log10(x / ref) if x > 0 else -math.inf)
    silent = []
    for a, b in complement(intervals, length_s):
        silent.append({"interval_s": [a, b], "first_tail_db": db(lvl(a, min(b, a + tail_s))),
                       "rest_db": db(lvl(a + tail_s, b)) if b - a > tail_s else None})
    return {"dry_abs_max_outside_intervals": float(np.abs(dry[~g]).max()) if (~g).any() else 0.0,
            "sounding_db": [db(x) for x in snd], "silent": silent}


# ----------------------------------------------------------------------------- ground truth
GT_SCHEMA_VERSION = 1


def ground_truth(scene_uid: str, pair_uid: str, scenario: str, variant: str, scene_id: str, sources: Sequence[SourceSpec],
                 clips: Sequence[Clip], placement: Placement, design: PairDesign, length_s: float, step_s: float,
                 los_rlr: Optional[Dict[str, np.ndarray]] = None, offsets: Optional[Sequence[int]] = None,
                 per_source_extra: Optional[Sequence[dict]] = None) -> dict:
    """The committed ground-truth record of one scene (schema: PLAN.md, "Ground truth"). Listener-relative values
    only; nothing in scene coordinates."""
    n = n_steps(length_s, step_s)
    out_sources = []
    for si, (sp, clip) in enumerate(zip(sources, clips)):
        steps = []
        for k in range(n):
            tn = sp.track_per_step[k]
            j = design.tracks[tn].position_index(k)
            r = relative(placement.eye, placement.fwd, placement.positions[tn][j])
            rec = {"k": k, "t_s": round(k * step_s, 6), **{x: round(v, 4) for x, v in r.items()},
                   "los": bool(placement.los[tn][j])}
            if los_rlr is not None:
                rec["los_engine"] = bool(los_rlr[tn][j])
            steps.append(rec)
        same = [o.source_id for o, c in zip(sources, clips) if o.source_id != sp.source_id and c.clip_id == clip.clip_id]
        out_sources.append({
            "source_id": sp.source_id, "clip_id": clip.clip_id, "class": clip.cls, "licence": clip.licence,
            "clip_use": clip.use, "same_clip_as": same,
            "moving": any(design.tracks[t].moving for t in set(sp.track_per_step)),
            "sounding_intervals_s": [[float(a), float(b)] for a, b in sp.intervals],
            "start_offset_samples": None if offsets is None else int(offsets[si]),
            "steps": steps,
            **(per_source_extra[si] if per_source_extra is not None else {}),
        })
    return {"schema_version": GT_SCHEMA_VERSION, "scene_uid": scene_uid, "pair_uid": pair_uid, "scenario": scenario,
            "variant": variant, "scene_id": scene_id, "length_s": float(length_s), "step_s": float(step_s),
            "listener": {"stays_in_place": True, "frame": "azimuth +left of the listener's heading, 0 ahead; "
                         "elevation +up; distance from the ears (step2lib.source_direction)"},
            "design": {k: v for k, v in design.params.items()}, "sources": out_sources}


def sounding_at(gt_source: dict, t: float) -> bool:
    return any(a <= t < b for a, b in gt_source["sounding_intervals_s"])


# ----------------------------------------------------------------------------- scene order
def scene_order(scenes_jsonl_lines, split: str, seed: int) -> List[str]:
    """Eligible scenes (records of the split whose scene is not possibly mirrored by step2lib.mirrored_scenes over the
    whole file), in file order, permuted by numpy default_rng(seed)."""
    lines = [l for l in scenes_jsonl_lines if l.strip()]
    mirrored = s2.mirrored_scenes(lines)
    pool = []
    for l in lines:
        r = json.loads(l)
        if r["split"] == split and r["scene"] not in mirrored and r["scene"] not in pool:
            pool.append(r["scene"])
    perm = np.random.default_rng(int(seed)).permutation(len(pool))
    return [pool[int(i)] for i in perm]


def pair_rng(seed: int, scenario: str, pair_index: int, what: str) -> np.random.Generator:
    """Independent seeded streams per pair: 'place' (listener pose), 'design' (paths and layouts), 'clips' (clip
    choice), 'offset' (clip start offsets). Placements therefore do not change when the clip list changes."""
    tag = {"place": 1, "design": 2, "clips": 3, "offset": 4}[what]
    return np.random.default_rng([int(seed), SCENARIOS.index(scenario), int(pair_index), tag])


def sha256_file(path) -> str:
    return s2.sha256_file(path)


def angular_step_deg(speed_mps: float, distance_m: float, step_s: float) -> float:
    """Largest change of azimuth per step for a source moving at speed_mps perpendicular to the line of sight at
    distance_m (the closest point of a straight path): (speed * step / distance) in degrees."""
    return math.degrees(float(speed_mps) * float(step_s) / float(distance_m))
