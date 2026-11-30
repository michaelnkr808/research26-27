"""Pure-Python helpers for the MiDashengLM-Spatial bring-up (no torch, no RLR library, no scene files).

Everything that decides a number or a pass/fail in the bring-up lives here, so it is unit-tested on the Mac
(test_midasheng_lib.py). The scripts that need the rented machine (render_known_answer.py, run_model.py) call these.
Design and pass rules: ../PLAN.md. Every parameter: ../config.yaml.

Conventions (as Step 2, ../../2026-11-26-step2-audio-check/src/step2lib.py):
- InteriorGS frame, right-handed, z up, metres. Azimuth is measured from the listener's forward direction,
  positive to the LEFT (counter-clockwise seen from above), so a source at azimuth +60 is 60 degrees to the left.
- Two-ear audio is (2, T) with channel 0 the left ear, channel 1 the right ear (Step 2). The release never names the
  channels (its left/right swap test exchanges channel 0 and 1 and scores the same either way); the channel order rule in
  PLAN.md covers the case that the model's order is the opposite of ours.
"""
from __future__ import annotations

import json
import math
import re
import statistics
import string
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

UPPER = string.ascii_uppercase
LEFT, RIGHT, AHEAD = "left", "right", "ahead"


# ----------------------------------------------------------------------------- config gate
def pending_values(cfg) -> list:
    """Keys of the config whose value is the string "pending" (the run refuses while any is)."""
    out = []

    def walk(d, prefix=""):
        for k, v in d.items():
            if isinstance(v, dict):
                walk(v, f"{prefix}{k}.")
            elif v == "pending":
                out.append(prefix + k)
    walk(cfg)
    return out


DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def gate_problems(cfg) -> list:
    """What stops a run: any "pending" value, and proposals_confirmed_by_lead not being a YYYY-MM-DD date string (a blank,
    a null or a typo does not pass)."""
    out = pending_values(cfg)
    v = cfg.get("proposals_confirmed_by_lead")
    ok = isinstance(v, str) and bool(DATE_RE.match(v))
    if ok:
        import datetime
        try:
            datetime.date.fromisoformat(v)
        except ValueError:
            ok = False
    if not ok and "proposals_confirmed_by_lead" not in out:
        out.append("proposals_confirmed_by_lead")
    return out


# ----------------------------------------------------------------------------- prompts, in the release's form
def options_block(options: Sequence[str]) -> str:
    """eval/starbench/infer.py options_block: one line per option, '<A>: text', each ending in a newline."""
    return "".join(f"<{UPPER[i]}>: {opt}\n" for i, opt in enumerate(options))


def build_prompt(question: str, options: Sequence[str]) -> str:
    """eval/starbench/infer.py build_runs: the question, a newline, the options block (single clip, no prefix)."""
    return f"{question}\n{options_block(options)}"


def rotate_options(options: Sequence[str], answer: str, r: int) -> dict:
    """The release's cyclic rotation (infer.py build_runs): prepared = options[-r:] + options[:-r] for r > 0."""
    opts = list(options)
    prepared = opts[-r:] + opts[:-r] if r else list(opts)
    idx = prepared.index(answer)
    return {"options": prepared, "answer_letter": f"<{UPPER[idx]}>", "rotate_id": r}


def direction_of_option(text: str) -> Optional[str]:
    """'left' / 'right' / 'ahead' for an option text (word match, case-insensitive); None if none applies."""
    t = str(text).lower()
    has_l, has_r = bool(re.search(r"\bleft\b", t)), bool(re.search(r"\bright\b", t))
    if has_l and not has_r:
        return LEFT
    if has_r and not has_l:
        return RIGHT
    if re.search(r"\b(ahead|front)\b", t) and not (has_l or has_r):
        return AHEAD
    return None


def mirror_direction(d: str) -> str:
    return {LEFT: RIGHT, RIGHT: LEFT}.get(d, d)


# ----------------------------------------------------------------------------- answer parsing
# Vendored from the release: xiaomi-research/midashenglm-spatial, eval/starbench/eval.py at the pinned commit
# (config.yaml pins.authors_repo.commit), Apache-2.0; the release's own code follows the official STAR-Bench
# parse_multi_choice_response. Logic unchanged. run_model.py checks on the machine that this copy and the release's
# function return the same letter for every response it scores.
import re  # noqa: E402,F811  (the vendored function uses re)

def parse_multi_choice_response(response: str, options: list) -> str:
    """Extract predicted letter as '<A>'/'<B>'/... or 'Z' if no match.

    Vendored verbatim (logic) from the reference starbench.py.
    """
    response = str(response)
    letter2options = {UPPER[i]: options[i] for i in range(len(options))}
    all_choices = list(letter2options.keys())
    choices_str = "".join(all_choices)

    # Priority 1: choice mentioned after a keyword.
    keyword_matches = []
    keyword_pattern = re.compile(
        r"(?i)(?:answer|<answer>|solution|choice|option|correct option is|answer is|答案是|选项是)\s*[:：]*\s*"
        r"(?:"
        r"[\(\<\[\{{]\s*([{choices}])\s*[\)\]\>\}}]"
        r"|\b([{choices}])\b"
        r")".format(choices=choices_str)
    )
    for match in re.finditer(keyword_pattern, response):
        first, second = match.group(1), match.group(2)
        if second:
            keyword_matches.append((second, match.start(), 0))
        if first:
            keyword_matches.append((first, match.start(), 1))
    if keyword_matches:
        keyword_matches.sort(key=lambda x: (x[2], x[1]))
        return "<" + keyword_matches[-1][0] + ">"

    # Priority 2: any bracketed/standalone letter or full option-text match.
    standalone_matches = []
    standalone_pattern = re.compile(
        r"[\(\<\[\{{]\s*([{choices}])\s*[\)\]\>\}}]"
        r"|\b([{choices}])\b".format(choices=choices_str)
    )
    for match in re.finditer(standalone_pattern, response):
        first, second = match.group(1), match.group(2)
        if first:
            standalone_matches.append(("<" + first + ">", match.start(), 2))
        if second:
            standalone_matches.append(("<" + second + ">", match.start(), 0))
    if len(response.split()) > 2:
        for letter, text in letter2options.items():
            pattern = re.compile(rf"(?<![A-Za-z]){re.escape(text)}(?![A-Za-z])", re.IGNORECASE)
            for match in re.finditer(pattern, response):
                standalone_matches.append(("<" + letter + ">", match.start(), 1))
    if standalone_matches:
        standalone_matches.sort(key=lambda x: (x[2], x[1]))
        return standalone_matches[-1][0]

    return "Z"


def to_letter(parsed: str) -> Optional[str]:
    """'<B>' -> 'B'; 'Z' (no match) -> None."""
    m = re.fullmatch(r"<([A-Z])>", parsed or "")
    return m.group(1) if m and m.group(1) != "Z" else None


_LEAD = re.compile(r"^\s*[<(\[]?\s*([A-Z])\s*[>)\].:]")


def leading_letter(text: str) -> Optional[str]:
    """The option letter an answer starts with: 'A: left side', '<B>: right', 'A. text', '(C) text'."""
    m = _LEAD.match(str(text))
    return m.group(1) if m else None


_OPT = re.compile(r"^\s*(?:<([A-Z])>\s*:|\(([A-Z])\))\s*(.*?)\s*$")


def prompt_options(prompt: str) -> Dict[str, str]:
    """{letter: option text} from the option lines of a release prompt ('<A>: text' or '(A) text')."""
    out = {}
    for line in str(prompt).splitlines():
        m = _OPT.match(line)
        if m:
            out[m.group(1) or m.group(2)] = m.group(3)
    return out


def answer_letter(response: str, options: Sequence[str]) -> Optional[str]:
    """Letter of a model response: its leading letter if it has one, else the release's parser."""
    lead = leading_letter(response)
    if lead is not None and lead in UPPER[: len(options)]:
        return lead
    return to_letter(parse_multi_choice_response(response, list(options)))


# ----------------------------------------------------------------------------- Part 1A: the repo's worked examples
def is_closed_choice(prompt: str) -> bool:
    return len(prompt_options(prompt)) >= 2


def demo_row(item: dict, response: str) -> dict:
    """One demo item scored against the authors' recorded prediction and the ground truth. Closed-choice items
    (prompt has option lines) are compared by option letter; open-ended items are only reported."""
    prompt = item["prompt"]
    row = {"filename": item["filename"], "category": item["category"], "source": item["source"],
           "closed_choice": is_closed_choice(prompt), "response": response,
           "authors_prediction": item["prediction"], "ground_truth": item["ground-truth"],
           "exact_match_authors": response.strip() == item["prediction"].strip()}
    if row["closed_choice"]:
        opts = prompt_options(prompt)
        letters = sorted(opts)
        mine = answer_letter(response, [opts[k] for k in letters])
        theirs = leading_letter(item["prediction"])
        if theirs is None:
            theirs = next((k for k in letters if opts[k].strip().lower() == item["prediction"].strip().lower()), None)
        gt = leading_letter(item["ground-truth"])
        if gt is None:
            gt = next((k for k in letters if opts[k].strip().lower() == item["ground-truth"].strip().lower()), None)
        td = direction_of_option(opts.get(gt, "")) if gt else None
        row.update({"truth_direction": td, "letter_model": mine, "letter_authors": theirs, "letter_truth": gt,
                    "match_authors": mine is not None and mine == theirs,
                    "correct": mine is not None and mine == gt,
                    "authors_correct": theirs is not None and theirs == gt})
    return row


def demo_verdict(rows: Sequence[dict], min_share: float, expected_closed: int) -> dict:
    closed = [r for r in rows if r["closed_choice"]]
    n_match = sum(1 for r in closed if r["match_authors"])
    share = n_match / len(closed) if closed else None
    ok_n = len(closed) == int(expected_closed)
    if not ok_n:
        verdict = "INVALID"        # the manifest is not the one the rule was written for
    else:
        verdict = "PASS" if share >= min_share - 1e-12 else "FAIL"
    return {"verdict": verdict, "n_items": len(rows), "n_closed_choice": len(closed), "expected_closed_choice": int(expected_closed),
            "n_match_authors": n_match, "share_match_authors": share,
            "n_correct_vs_truth": sum(1 for r in closed if r["correct"]),
            "n_authors_correct_vs_truth": sum(1 for r in closed if r["authors_correct"]),
            "n_open_ended": len(rows) - len(closed),
            "n_open_ended_exact_match": sum(1 for r in rows if not r["closed_choice"] and r["exact_match_authors"]),
            "min_share": min_share}


# ----------------------------------------------------------------------------- Part 1B: STAR-Bench spatial rerun
def pct(s) -> float:
    """'70.12%' -> 70.12."""
    return float(str(s).strip().rstrip("%"))


def starbench_verdict(perf: dict, published: dict, tol_points: float) -> dict:
    """PASS if the rerun's AA and ACR (eval/starbench/eval.py performance.json, Total) are each within tol_points
    of the published Spatial Acc. and Option-Swap ACR (the release README table; the mapping of these table columns to
    eval.py's AA and ACR is our reading, PLAN.md)."""
    tot = perf["Total"]
    aa, acr = pct(tot["AA"]), pct(tot["ACR"])
    d_aa, d_acr = aa - float(published["spatial_acc"]), acr - float(published["option_swap_acr"])
    ok = abs(d_aa) <= tol_points + 1e-9 and abs(d_acr) <= tol_points + 1e-9
    return {"verdict": "PASS" if ok else "FAIL", "aa": aa, "acr": acr, "published_aa": float(published["spatial_acc"]),
            "published_acr": float(published["option_swap_acr"]), "diff_aa": d_aa, "diff_acr": d_acr,
            "tolerance_points": tol_points, "total_runs": tot.get("total_runs"), "unique_samples": tot.get("unique_samples")}


# ----------------------------------------------------------------------------- Part 2: geometry of the known-answer clips
def point_in_polygon(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Even-odd rule, vectorised. pts (n, 2), poly (m, 2)."""
    pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    poly = np.asarray(poly, dtype=np.float64)
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), dtype=bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi, xj, yj = poly[i, 0], poly[i, 1], poly[j, 0], poly[j, 1]
        cond = (yi > y) != (yj > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xcross = (xj - xi) * (y - yi) / (yj - yi) + xi
        inside ^= cond & (x < xcross)
        j = i
    return inside


def distance_to_polygon_edges(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    poly = np.asarray(poly, dtype=np.float64)
    best = np.full(len(pts), np.inf)
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        ab = b - a
        L2 = float(ab @ ab)
        t = np.clip(((pts - a) @ ab) / L2, 0.0, 1.0) if L2 > 0 else np.zeros(len(pts))
        d = np.linalg.norm(pts - (a + t[:, None] * ab), axis=1)
        best = np.minimum(best, d)
    return best


def grid_in_room(poly: np.ndarray, spacing: float, wall_clear: float) -> np.ndarray:
    """Grid points (spacing apart) inside the room polygon and at least wall_clear from every polygon edge."""
    poly = np.asarray(poly, dtype=np.float64)
    lo, hi = poly.min(axis=0), poly.max(axis=0)
    xs = np.arange(lo[0] + spacing / 2, hi[0], spacing)
    ys = np.arange(lo[1] + spacing / 2, hi[1], spacing)
    if len(xs) == 0 or len(ys) == 0:
        return np.zeros((0, 2))
    g = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
    keep = point_in_polygon(g, poly) & (distance_to_polygon_edges(g, poly) >= wall_clear)
    return g[keep]


def axis_offset_deg(angle_deg: float) -> float:
    """Smallest angular distance (degrees) from angle_deg to a multiple of 90 (a world axis direction)."""
    r = float(angle_deg) % 90.0
    return min(r, 90.0 - r)


def choose_heading(rng: np.random.Generator, azimuths_deg: Sequence[float], min_axis_offset_deg: float,
                   tries: int = 200) -> Optional[float]:
    """A listener heading (degrees, world frame) such that no source direction (heading + azimuth) lies within
    min_axis_offset_deg of a world axis (the library returned an all-zero response for a source exactly on an axis from the
    listener, Step 2 LOG 2026-11-29). None if no heading is found."""
    for _ in range(tries):
        h = float(rng.uniform(0.0, 360.0))
        if all(axis_offset_deg(h + a) >= min_axis_offset_deg for a in azimuths_deg):
            return h
    return None


def source_position(eye: Sequence[float], heading_deg: float, azimuth_deg: float, distance_m: float,
                    height_m: float) -> np.ndarray:
    """Source at distance_m (horizontal) from the listener at azimuth_deg (positive left of forward), height_m above the floor."""
    a = math.radians(float(heading_deg) + float(azimuth_deg))
    return np.array([eye[0] + distance_m * math.cos(a), eye[1] + distance_m * math.sin(a), float(height_m)])


def true_side(azimuth_deg: float) -> str:
    return LEFT if azimuth_deg > 0 else RIGHT


def azimuth_list(abs_azimuths_deg: Sequence[float]) -> List[float]:
    """[+a1, -a1, +a2, -a2, ...]: every magnitude on the left and on the right."""
    out = []
    for a in abs_azimuths_deg:
        out += [float(a), -float(a)]
    return out


def first_distinct_scenes(order_ids: Iterable[str], n: int) -> List[str]:
    """The first n distinct scene ids of the frozen episode order (ids are '<scene>_<trajectory_id>')."""
    seen: List[str] = []
    for eid in order_ids:
        s = eid.rsplit("_", 1)[0]
        if s not in seen:
            seen.append(s)
        if len(seen) == n:
            break
    return seen


def walk_scenes(scenes: Sequence[str], n_wanted: int, try_scene) -> dict:
    """PLAN amendment 2026-11-29 (scene walk): go down the frozen distinct-scene order; try_scene(scene, index) returns
    (ok, result, reason). A scene that cannot give its positions is skipped with its reason and the next one is tried,
    until n_wanted scenes are kept or the list (config part2.scene_walk_max long) runs out. The index passed is the
    scene's place in the frozen order, so a scene's seeded draw does not depend on which scenes before it were skipped."""
    kept, skipped, results = [], [], []
    for i, s in enumerate(scenes):
        if len(kept) == n_wanted:
            break
        ok, res, reason = try_scene(s, i)
        results.append(res)
        if ok:
            kept.append(s)
        else:
            skipped.append({"scene": s, "order_index": i, "reason": reason})
    return {"kept": kept, "skipped": skipped, "results": results, "complete": len(kept) == n_wanted}


def select_positions(candidates: np.ndarray, rng: np.random.Generator, n_wanted: int, min_separation_m: float,
                     accept, max_tests: int) -> tuple:
    """Pick n_wanted listener positions from candidates (shuffled by rng). accept(xy) -> dict or None is the caller's
    full test (heading, sources inside the room, clearances, line of sight); a position farther than
    min_separation_m from the ones already taken is tested, at most max_tests tests. Returns (picked, n_tested);
    picked is a list of (xy, accept(xy) result). Fewer than n_wanted is returned as it is: the caller stops the run."""
    order = rng.permutation(len(candidates))
    picked, tested = [], 0
    for i in order:
        xy = np.asarray(candidates[int(i)], dtype=np.float64)
        if any(np.linalg.norm(xy - p[0]) < min_separation_m for p in picked):
            continue
        if tested >= max_tests:
            break
        tested += 1
        res = accept(xy)
        if res is not None:
            picked.append((xy, res))
            if len(picked) == n_wanted:
                break
    return picked, tested


# ----------------------------------------------------------------------------- Part 2: the three conditions and their scoring
CONDITIONS = ("two_ear", "one_channel", "swapped")


def make_condition(two_ear_16k: np.ndarray, mono_16k: np.ndarray, condition: str) -> np.ndarray:
    """The model input of a condition, shape (2, T) or (1, T): two_ear as rendered; one_channel the mean of the two
    ears (the processor repeats a one-channel input to both channels); swapped the two ears exchanged."""
    if condition == "two_ear":
        return np.asarray(two_ear_16k)
    if condition == "one_channel":
        return np.asarray(mono_16k)[None, :] if np.asarray(mono_16k).ndim == 1 else np.asarray(mono_16k)
    if condition == "swapped":
        return np.flip(np.asarray(two_ear_16k), axis=0).copy()
    raise ValueError(condition)


def run_truth(true_dir: str, condition: str) -> Optional[str]:
    """The correct direction word for a run: the clip's side; mirrored for the swapped condition; for the
    one-channel condition the clip's side is kept (the model cannot know it: that is what the check measures)."""
    return mirror_direction(true_dir) if condition == "swapped" else true_dir


def ka_run_record(clip: dict, condition: str, rotation: dict, response: str) -> dict:
    """One scored run. rotation: output of rotate_options (options, answer_letter, rotate_id)."""
    opts = rotation["options"]
    letter = answer_letter(response, opts)
    pred = direction_of_option(opts[UPPER.index(letter)]) if letter else None
    truth = run_truth(clip["true_side"], condition)
    return {"clip_id": clip["clip_id"], "scene": clip["scene"], "position_index": clip["position_index"],
            "azimuth_deg": clip["azimuth_deg"], "condition": condition, "rotate_id": rotation["rotate_id"],
            "options": opts, "truth": truth, "letter": letter, "pred": pred, "unparsed": letter is None,
            "correct": pred == truth, "response": response}


def wilson(k: int, n: int, z: float = 1.959963984540054) -> Optional[list]:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def ka_tally(runs: Sequence[dict]) -> dict:
    """Per condition: runs, correct, share, Wilson interval (approximate: the runs of one clip are not independent),
    unparsed, share of answers per direction word, all-rotations-correct rate per clip, share per |azimuth|."""
    out = {}
    for cond in CONDITIONS:
        rs = [r for r in runs if r["condition"] == cond]
        if not rs:
            continue
        n, k = len(rs), sum(1 for r in rs if r["correct"])
        clips: Dict[str, List[bool]] = {}
        for r in rs:
            clips.setdefault(r["clip_id"], []).append(bool(r["correct"]))
        by_az: Dict[str, List[bool]] = {}
        for r in rs:
            by_az.setdefault(str(abs(float(r["azimuth_deg"]))), []).append(bool(r["correct"]))
        preds = {w: sum(1 for r in rs if r["pred"] == w) for w in (LEFT, RIGHT, AHEAD)}
        by_scene: Dict[str, List[bool]] = {}
        for r in rs:
            by_scene.setdefault(r["scene"], []).append(bool(r["correct"]))
        out[cond] = {"n_runs": n, "n_correct": k, "share_correct": k / n, "wilson95": wilson(k, n),
                     "share_correct_by_scene": {s: sum(v) / len(v) for s, v in sorted(by_scene.items())},
                     "n_unparsed": sum(1 for r in rs if r["unparsed"]),
                     "answers": preds, "n_clips": len(clips),
                     "acr_all_rotations": sum(1 for v in clips.values() if all(v)) / len(clips),
                     "share_correct_by_abs_azimuth": {a: sum(v) / len(v) for a, v in sorted(by_az.items(), key=lambda x: float(x[0]))}}
    return out


def ka_verdict(tally: dict, bar: dict) -> dict:
    """PASS needs: two-ear at least bar.two_ear_min, swapped at least bar.swapped_min, one-channel at most
    bar.one_channel_max (shares of runs). A missing condition is INCOMPLETE."""
    miss = [c for c in CONDITIONS if c not in tally]
    if miss:
        return {"verdict": "INCOMPLETE", "missing": miss}
    s = {c: tally[c]["share_correct"] for c in CONDITIONS}
    # PLAN.md "Channel order rule": a separate verdict, not a PASS
    if s["two_ear"] <= bar["reversed_max"] and s["swapped"] <= bar["reversed_max"] and \
            bar["reversed_one_channel_lo"] <= s["one_channel"] <= bar["reversed_one_channel_hi"]:
        return {"verdict": "CHANNEL_ORDER_REVERSED", "shares": s, "bar": bar}
    checks = {"two_ear": s["two_ear"] >= bar["two_ear_min"] - 1e-12,
              "swapped": s["swapped"] >= bar["swapped_min"] - 1e-12,
              "one_channel": s["one_channel"] <= bar["one_channel_max"] + 1e-12}
    return {"verdict": "PASS" if all(checks.values()) else "FAIL", "checks": checks, "shares": s, "bar": bar}


def channel_level_check(rows: Sequence[dict]) -> dict:
    """Reported, no bar: on demo items whose ground truth is left or right, which channel is louder (needs level_dbfs_ch0 and
    level_dbfs_ch1 on the rows). If channel 0 is the left ear, left-truth items tend to have the louder channel 0."""
    n = {"left": [0, 0], "right": [0, 0]}      # [channel 0 louder, channel 1 louder]
    for r in rows:
        d = r.get("truth_direction")
        if d in n and "level_dbfs_ch0" in r:
            n[d][0 if r["level_dbfs_ch0"] > r["level_dbfs_ch1"] else 1] += 1
    return {"left_truth_ch0_louder_ch1_louder": n["left"], "right_truth_ch0_louder_ch1_louder": n["right"],
            "note": "weak evidence on channel order, level only; no bar"}


def part1_verdict(v1a: Optional[dict], v1b: Optional[dict], part1b_enabled: bool) -> dict:
    """PLAN.md, "Rule for the whole of Part 1": reproduced when 1A passes and 1B passes, or when 1B is not enabled and
    1A passes. 1A not PASS: not reproduced. 1B enabled but missing: INCOMPLETE."""
    a = (v1a or {}).get("verdict", "NOT_RUN")
    b = (v1b or {}).get("verdict", "NOT_RUN")
    if a != "PASS":
        return {"verdict": "NOT_REPRODUCED" if a in ("FAIL", "INVALID") else "INCOMPLETE", "1A": a, "1B": b}
    if not part1b_enabled:
        return {"verdict": "REPRODUCED", "1A": a, "1B": "NOT_ENABLED"}
    if b == "PASS":
        return {"verdict": "REPRODUCED", "1A": a, "1B": b}
    return {"verdict": "NOT_REPRODUCED" if b == "FAIL" else "INCOMPLETE", "1A": a, "1B": b}


# ----------------------------------------------------------------------------- Part 3: inference cost
def tile_to_duration(x: np.ndarray, sr: int, seconds: float) -> np.ndarray:
    """x (channels, T) repeated end to end and cut to exactly seconds * sr samples (a timing input only)."""
    x = np.asarray(x)
    n = int(round(seconds * sr))
    reps = -(-n // x.shape[-1])
    return np.tile(x, (1, reps))[:, :n]


def n_audio_tokens(n_samples: int, n_fft: int = 512, hop: int = 160, dasheng_subsampling: int = 4,
                   model_subsampling: int = 5, center: bool = True) -> int:
    """processing_midashenglm_spatial.py calculate_mel_frames_dasheng (same arithmetic): audio tokens for a clip."""
    if center:
        n_samples = n_samples + n_fft
    return int(1 + ((n_samples - n_fft) / hop)) // dasheng_subsampling // model_subsampling


def timing_stats(seconds: Sequence[float]) -> dict:
    s = [float(x) for x in seconds]
    return {"n": len(s), "mean_s": statistics.fmean(s), "median_s": statistics.median(s), "min_s": min(s), "max_s": max(s),
            "stdev_s": statistics.stdev(s) if len(s) > 1 else 0.0}


def jsonl_read(path) -> list:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def jsonl_append(path, rec: dict) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False, default=float) + "\n")
