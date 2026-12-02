"""Questions and answer keys of the first scored run (PLAN.md section 4), computed from the scene generator's
ground-truth records only, and the runs they give (the release's cyclic option rotations, its prompt form).
Pure Python and numpy; unit-tested on the Mac (test_questions.py). The bring-up's rotate_options and build_prompt are
imported, not copied.

One question instance = one scene, one question (and for B1/B2 one source). One run = one instance, one input
(two_ear or one_channel), one rotation. Truth texts are option texts; the run's answer letter is where the truth sits
after the rotation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

import _paths  # noqa: F401
import midasheng_lib as ml  # noqa: E402  (bring-up: rotate_options, build_prompt, parser)

LEFT, RIGHT, AHEAD = "left", "right", "ahead"
FAMILIES = ("K", "A1", "A2", "B1", "B2", "B3", "C1", "C2")
IDENTITY = {"K": True, "A1": False, "A2": False, "B1": False, "B2": True, "B3": True, "C1": False, "C2": False}
SCENARIO_FAMILIES = {"a_gap": ("K", "A1", "A2"), "b_cross": ("K", "B1", "B2", "B3"), "c_same_class": ("K", "C1", "C2")}


class TruthError(ValueError):
    """A truth that cannot be computed from the ground truth: the run stops (PLAN: never decided by hand)."""


def side_bin(azimuth_deg: float, bins: dict) -> Optional[str]:
    """PLAN section 4: Left = +30 to +150, Right = -30 to -150, Directly ahead = within 10 degrees of straight ahead;
    a source between 10 and 30 degrees off centre is not asked about (None). Behind 150 has no bin (TruthError: no
    scenario of this run places a source there). Bounds inclusive: |az| <= 10 ahead, 30 <= |az| <= 150 a side."""
    a = abs(float(azimuth_deg))
    if a <= float(bins["ahead_max_deg"]):
        return AHEAD
    if float(bins["side_min_deg"]) <= a <= float(bins["side_max_deg"]) + 1e-3:
        return LEFT if azimuth_deg > 0 else RIGHT
    if a < float(bins["side_min_deg"]):
        return None
    raise TruthError(f"azimuth {azimuth_deg} is behind {bins['side_max_deg']} degrees: no side bin")


def side_bin_of_option(option_text: str, cfg: dict) -> Optional[str]:
    """'left' / 'right' / 'ahead' for a side option text of this run's options."""
    o = cfg["questions"]["options"]["side"]
    return {o[0]: LEFT, o[1]: RIGHT, o[2]: AHEAD}.get(option_text)


def pair_draw(seed: int, pair_uid: str) -> int:
    """A seeded draw per pair (the same for hard and control): 0 or 1. Used for B3's name order."""
    h = int.from_bytes(hashlib.sha256(pair_uid.encode()).digest()[:8], "big")
    return int(np.random.default_rng([int(seed), h]).integers(2))


def _step(src: dict, k: int) -> dict:
    st = src["steps"][k]
    if st["k"] != k:
        raise TruthError(f"{src['source_id']}: step {k} missing")
    return st


def _sounding_at(src: dict, t: float) -> bool:
    return any(a <= t < b for a, b in src["sounding_intervals_s"])


def longest_inner_silence_s(sources: Sequence[dict], length_s: float) -> float:
    """Longest stretch inside (0, length) where no source's gate is open, not counting stretches that touch the start
    or the end of the recording ("in the middle")."""
    ivs = sorted((float(a), float(b)) for s in sources for a, b in s["sounding_intervals_s"])
    best, t = 0.0, None
    for a, b in ivs:
        if t is not None and a > t:
            best = max(best, a - t)
        t = b if t is None else max(t, b)
    return best


def check_scene(gt: dict, qcfg: dict, require_scored: bool = True, require_audibility: bool = True) -> None:
    """The ground-truth conditions this run's questions rest on (PLAN section 2); TruthError if one fails."""
    srcs = gt["sources"]
    if len({s["clip_id"] for s in srcs}) != len(srcs) or any(s["same_clip_as"] for s in srcs):
        raise TruthError(f"{gt['scene_uid']}: a clip plays twice (the run needs one clip per source)")
    if require_scored and any(s["clip_use"] != "scored" for s in srcs):
        raise TruthError(f"{gt['scene_uid']}: a listening_only clip in a scored scene")
    if require_audibility:
        for s in srcs:
            au = s.get("audibility")
            if au is None:
                raise TruthError(f"{gt['scene_uid']} {s['source_id']}: no audibility record")
            if min(au["nonquiet_s_by_interval"]) < float(qcfg["interval_min_nonquiet_s"]) - 1e-9:
                raise TruthError(f"{gt['scene_uid']} {s['source_id']}: under the audibility rule")


def window_ok(src: dict, which: str, qcfg: dict, require_audibility: bool) -> Optional[bool]:
    """Start/end window rule ((a) and (b) side questions): at least side_window_min_nonquiet_s of non-quiet frames in
    the window. None when the record has no audibility (the dry pass on listen-v1, which predates it)."""
    au = src.get("audibility")
    if au is None:
        if require_audibility:
            raise TruthError(f"{src['source_id']}: no audibility record")
        return None
    return float(au["nonquiet_s_window"][which]) >= float(qcfg["side_window_min_nonquiet_s"]) - 1e-9


def scene_questions(gt: dict, cfg: dict, require_scored: bool = True, require_audibility: bool = True,
                    class_names: Optional[Dict[str, str]] = None) -> List[dict]:
    """Every question instance of one scene, asked or not (with the reason), each with its truth option."""
    q = cfg["questions"]
    names = dict(cfg["class_names"], **(class_names or {}))
    bins, texts, opts = q["bins"], q["texts"], q["options"]
    k0, k1 = int(q["start_step"]), int(q["end_step"])
    if abs(k1 * float(gt["step_s"]) - 9.9) > 1e-9 or k0 != 0:
        raise TruthError("start and end must be steps 0 and 99 (t 0.0 and 9.9 s)")
    check_scene(gt, q, require_scored, require_audibility)
    srcs, sc = gt["sources"], gt["scenario"]
    base = {"scene_uid": gt["scene_uid"], "pair_uid": gt["pair_uid"], "scenario": sc, "variant": gt["variant"]}
    out = []

    def add(family, text, options, truth, source=None, asked=True, reason=None, **extra):
        if truth is not None and truth not in options:
            raise TruthError(f"{gt['scene_uid']} {family}: truth {truth!r} not an option")
        out.append({**base, "qid": family + (f"_{source}" if source else ""), "family": family, "source_id": source,
                    "text": text, "options": list(options), "truth": truth, "identity": IDENTITY[family],
                    "asked": bool(asked), "not_asked_reason": reason,
                    "clips": sorted(s["clip_id"] for s in srcs), "classes": sorted(s["class"] for s in srcs), **extra})

    side_text = {LEFT: opts["side"][0], RIGHT: opts["side"][1], AHEAD: opts["side"][2]}
    n = len(srcs)
    if not 1 <= n <= len(opts["count"]):
        raise TruthError(f"{gt['scene_uid']}: {n} sources")
    add("K", texts["K"], opts["count"], opts["count"][n - 1], n_sources=n)

    def side_q(family, src, k, window, text):
        if not _sounding_at(src, k * float(gt["step_s"])):
            raise TruthError(f"{gt['scene_uid']} {family}: {src['source_id']} not sounding at step {k}")
        st = _step(src, k)
        b = side_bin(st["azimuth_deg"], bins)
        start_b = side_bin(_step(src, k0)["azimuth_deg"], bins)
        reason = None
        if b is None:
            reason = "between 10 and 30 degrees off centre"
        elif window is not None and window_ok(src, window, q, require_audibility) is False:
            reason = f"under {q['side_window_min_nonquiet_s']} s non-quiet in the {window} window"
        add(family, text, opts["side"], side_text[b] if b else None, src["source_id"] if family in ("B1", "B2") else None,
            asked=reason is None, reason=reason, azimuth_deg=st["azimuth_deg"], truth_side=b, start_side=start_b,
            clip_id=src["clip_id"], cls=src["class"])

    if sc == "a_gap":
        if n != 1:
            raise TruthError("(a) has one source")
        s0 = srcs[0]
        side_q("A1", s0, k1, "end" if sc in q["window_scenarios"] else None, texts["A1"])
        gap = longest_inner_silence_s(srcs, float(gt["length_s"]))
        add("A2", texts["A2"], opts["yes_no"], opts["yes_no"][0] if gap > 2.0 else opts["yes_no"][1],
            inner_silence_s=gap)
    elif sc == "b_cross":
        if n != 2 or srcs[0]["class"] == srcs[1]["class"]:
            raise TruthError("(b) has two sources of different classes")
        for s in srcs:
            if s["class"] not in names:
                raise TruthError(f"no name for class {s['class']!r} in class_names")
            x = names[s["class"]]
            side_q("B1", s, k0, "start", texts["B1"].format(X=x))
            side_q("B2", s, k1, "end", texts["B2"].format(X=x))
        start = [side_bin(_step(s, k0)["azimuth_deg"], bins) for s in srcs]
        end = [side_bin(_step(s, k1)["azimuth_deg"], bins) for s in srcs]
        if None in start + end or AHEAD in start + end or start[0] == start[1]:
            raise TruthError(f"{gt['scene_uid']}: B3 needs both sources on opposite sides at start and end")
        if end == start[::-1]:
            swap = True
        elif end == start:
            swap = False
        else:
            raise TruthError(f"{gt['scene_uid']}: sides at the end are neither swapped nor kept")
        order = [0, 1] if pair_draw(cfg["seed"], gt["pair_uid"]) == 0 else [1, 0]
        x, y = (names[srcs[i]["class"]] for i in order)
        add("B3", texts["B3"].format(X=x, Y=y), opts["yes_no"], opts["yes_no"][0] if swap else opts["yes_no"][1],
            name_order=[srcs[i]["source_id"] for i in order])
    elif sc == "c_same_class":
        if n != 3:
            raise TruthError("(c) has three sources")
        first = [s["sounding_intervals_s"][0][0] for s in srcs]
        if len(set(first)) != 3:
            raise TruthError("(c) sources must start one after another")
        for family, s in (("C1", srcs[int(np.argmin(first))]), ("C2", srcs[int(np.argmax(first))])):
            k = int(round(float(s["sounding_intervals_s"][0][0]) / float(gt["step_s"])))
            side_q(family, s, k, None, texts[family])
    else:
        raise TruthError(sc)
    for r in out:
        r["has_voice"] = any(s["class"] == q["voice_class"] for s in srcs)
    return out


def runs_of(instance: dict, inputs: Sequence[str]) -> List[dict]:
    """The runs of one asked instance: every input, every cyclic rotation (so the truth sits at every letter once)."""
    if not instance["asked"]:
        return []
    out = []
    for inp in inputs:
        for r in range(len(instance["options"])):
            rot = ml.rotate_options(instance["options"], instance["truth"], r)
            out.append({"run_id": f"{instance['scene_uid']}|{inp}|{instance['qid']}|r{r}", "input": inp,
                        "scene_uid": instance["scene_uid"], "pair_uid": instance["pair_uid"],
                        "scenario": instance["scenario"], "variant": instance["variant"], "qid": instance["qid"],
                        "family": instance["family"], "source_id": instance["source_id"], "rotate_id": r,
                        "options": rot["options"], "truth": instance["truth"], "answer_letter": rot["answer_letter"],
                        "prompt": ml.build_prompt(instance["text"], rot["options"])})
    return out


def load_scenes(gen_dir: Path) -> List[dict]:
    """Ground-truth records of the rendered scenes of complete pairs (both variants rendered, latest attempt), by
    scenes.jsonl."""
    gen_dir = Path(gen_dir)
    latest: Dict[str, dict] = {}
    for line in (gen_dir / "scenes.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r["scene_uid"] not in latest or r.get("attempt", 0) >= latest[r["scene_uid"]].get("attempt", 0):
                latest[r["scene_uid"]] = r
    ok = {u for u, r in latest.items() if r["status"] == "rendered"}
    pairs = {r["pair_uid"] for r in latest.values()}
    keep = [p for p in sorted(pairs) if f"{p}-hard" in ok and f"{p}-control" in ok]
    return [json.loads((gen_dir / "ground_truth" / f"{p}-{v}.json").read_text(encoding="utf-8"))
            for p in keep for v in ("hard", "control")]


def build_all(gts: Sequence[dict], cfg: dict, **kw) -> dict:
    """Instances and runs of every scene, the not-asked tallies (how many questions each exclusion drops), and a check
    that hard and control ask the same questions of a pair (PLAN: same decision for both)."""
    inst = [i for gt in gts for i in scene_questions(gt, cfg, **kw)]
    runs = [r for i in inst for r in runs_of(i, cfg["model"]["inputs"])]
    dropped: Dict[str, Dict[str, int]] = {}
    for i in inst:
        if not i["asked"]:
            dropped.setdefault(i["family"], {}).setdefault(i["not_asked_reason"], 0)
            dropped[i["family"]][i["not_asked_reason"]] += 1
    asked = {}
    for i in inst:
        if i["scenario"] in cfg["questions"]["window_scenarios"]:     # same clip, offset and paths in both variants
            asked.setdefault((i["pair_uid"], i["qid"]), {})[i["variant"]] = i["asked"]
    mismatch = sorted(k for k, v in asked.items() if len(set(v.values())) > 1)
    if mismatch:
        raise TruthError(f"hard and control ask different questions: {mismatch[:5]}")
    return {"instances": inst, "runs": runs, "not_asked": dropped, "asked_differs_hard_control": mismatch,
            "n_instances_asked": sum(1 for i in inst if i["asked"]), "n_runs": len(runs)}
