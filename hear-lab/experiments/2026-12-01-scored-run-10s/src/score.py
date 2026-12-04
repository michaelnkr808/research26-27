"""Scoring of the first scored run (PLAN.md sections 5 and 6), from the run records of run_scored.py and the question
instances of questions.py. Pure Python and numpy; unit-tested on the Mac (test_score.py) and exercised end to end by
dry_pass.py. Prints nothing it was not asked for; writes one summary JSON.

Definitions (PLAN section 5): a run is correct when its parsed letter is the correct option; no letter = wrong and
unparsed. Scene value = mean over the runs of one question family in one scene and input (all rotations; in (b) both
sources for B1 and B2). Pair value = control minus hard (split rate: hard minus control). Headline = mean of pair values,
two-ear input, 95% percentile bootstrap over pairs. Gates and verdicts: section 6.

Parser (PLAN section 6, INVALID): the scoring letter is the vendored copy of the release's parser
(midasheng_lib.parse_multi_choice_response). If it and the release's own parser disagree on any scored response the
whole run is INVALID; the only way back is --parser release, which scores every run with the release's parser alone and
reports the number of disagreements.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

import _paths  # noqa: F401
import midasheng_lib as ml  # noqa: E402
import questions as qs  # noqa: E402

HEADLINE = {"a_gap": ("K", "split"), "b_cross": ("B2", "acc"), "c_same_class": ("K", "acc")}
SIDE_FAMILIES = ("A1", "B1", "B2", "C1", "C2")


# ----------------------------------------------------------------------------- statistics
def boot_ci(groups: Sequence[np.ndarray], weights: Sequence[float], seed: int, resamples: int, level: float) -> Optional[dict]:
    """Percentile bootstrap of sum_i w_i * mean(group_i), each group resampled with replacement on its own (one group:
    the plain mean over pairs). None if a group is empty."""
    groups = [np.asarray(g, dtype=np.float64) for g in groups]
    if any(len(g) == 0 for g in groups):
        return None
    rng = np.random.default_rng(int(seed))
    stat = np.zeros(int(resamples))
    for g, w in zip(groups, weights):
        idx = rng.integers(0, len(g), size=(int(resamples), len(g)))
        stat += float(w) * g[idx].mean(axis=1)
    a = (1.0 - float(level)) / 2.0
    lo, hi = np.percentile(stat, [100 * a, 100 * (1 - a)])
    est = float(sum(float(w) * float(g.mean()) for g, w in zip(groups, weights)))
    return {"estimate": est, "lo": float(lo), "hi": float(hi), "n": [int(len(g)) for g in groups]}


def interval_verdict(ci: Optional[dict]) -> str:
    if ci is None:
        return "NO_PAIRS"
    if ci["lo"] > 0:
        return "ABOVE_ZERO"
    if ci["hi"] < 0:
        return "BELOW_ZERO"
    return "INCLUDES_ZERO"


# ----------------------------------------------------------------------------- runs
def letter_of(rec: dict, parser: str) -> Optional[str]:
    return ml.to_letter(rec["release_parse"] if parser == "release" else rec["vendored_parse"])


def scored_runs(records: Sequence[dict], parser: str) -> List[dict]:
    out = []
    for r in records:
        letter = letter_of(r, parser)
        idx = ml.UPPER.index(letter) if letter is not None else None
        pred = r["options"][idx] if idx is not None and idx < len(r["options"]) else None
        out.append(dict(r, letter=letter, pred=pred, unparsed=pred is None, correct=pred == r["truth"]))
    return out


class Scorer:
    def __init__(self, records: Sequence[dict], instances: Sequence[dict], cfg: dict, parser: str = "vendored",
                 min_pairs: Optional[int] = None, two_ear_peaks: Optional[Dict[str, float]] = None):
        self.two_ear_peaks = two_ear_peaks          # "<scene_uid>_two_ear" -> peak before the shared gain (level readout)
        if parser not in ("vendored", "release"):
            raise ValueError(parser)
        self.cfg, self.sc = cfg, cfg["scoring"]
        self.parser = parser
        self.min_pairs = int(cfg["min_pairs"] if min_pairs is None else min_pairs)
        self.n_disagree = sum(1 for r in records if r["vendored_parse"] != r["release_parse"])
        self.runs = scored_runs(records, parser)
        self.inst = {(i["scene_uid"], i["qid"]): i for i in instances}
        self.count_opts = list(cfg["questions"]["options"]["count"])
        self.by = defaultdict(list)                 # (family, scene_uid, input) -> runs
        for r in self.runs:
            self.by[(r["family"], r["scene_uid"], r["input"])].append(r)
        self.ran = None                             # set below: scenarios with at least min_pairs pairs
        scenes = {}
        for i in instances:
            scenes.setdefault(i["pair_uid"], {})[i["variant"]] = i
        self.pairs = {}                             # scenario -> [pair_uid] with both variants
        self.pair_clips, self.pair_classes, self.pair_voice = {}, {}, {}
        for p, v in sorted(scenes.items()):
            if "hard" in v and "control" in v:
                self.pairs.setdefault(v["hard"]["scenario"], []).append(p)
                self.pair_clips[p] = set(v["hard"]["clips"]) | set(v["control"]["clips"])
                self.pair_classes[p] = set(v["hard"]["classes"]) | set(v["control"]["classes"])
                self.pair_voice[p] = bool(v["control"]["has_voice"])
        # PLAN amendment 2026-12-01 (gates when a scenario is TOO_FEW): a scenario under min_pairs is not rendered or
        # run; gates are taken over the scenarios that were run, i.e. those with at least min_pairs pairs
        self.ran = [sc for sc in qs.SCENARIO_FAMILIES if len(self.pairs.get(sc, [])) >= self.min_pairs]

    # --- values
    def scene_value(self, family: str, scene_uid: str, inp: str, kind: str = "acc", fn=None) -> Optional[float]:
        rs = self.by.get((family, scene_uid, inp), [])
        if not rs:
            return None
        if fn is not None:
            return float(np.mean([fn(r) for r in rs]))
        if kind == "split":
            return float(np.mean([r["pred"] in self.count_opts[1:] for r in rs]))
        return float(np.mean([r["correct"] for r in rs]))

    def pair_values(self, scenario: str, family: str, kind: str, inp: str = "two_ear", pairs=None) -> Dict[str, float]:
        out = {}
        for p in (self.pairs.get(scenario, []) if pairs is None else pairs):
            h = self.scene_value(family, f"{p}-hard", inp, kind)
            c = self.scene_value(family, f"{p}-control", inp, kind)
            if h is None or c is None:
                continue
            out[p] = (h - c) if kind == "split" else (c - h)
        return out

    def boot(self, groups, weights=None):
        weights = weights or [1.0] * len(groups)
        return boot_ci(groups, weights, self.sc["bootstrap_seed"], self.sc["resamples"], self.sc["level"])

    def control_values(self, scenario: str, family: str, inp: str = "two_ear", fn=None) -> Dict[str, float]:
        out = {}
        for p in self.pairs.get(scenario, []):
            v = self.scene_value(family, f"{p}-control", inp, fn=fn)
            if v is not None:
                out[p] = v
        return out

    # --- gates (PLAN section 6)
    def side_bar(self, scenario: str, family: str, inp: str = "two_ear", variant: str = "control") -> Optional[float]:
        """The best score any constant answer gets on this question's actual truths in these scenes: for each option,
        the mean over pairs of the share of the scene's runs whose truth is that option; the largest."""
        opts = self.cfg["questions"]["options"]["side"]
        best = None
        for o in opts:
            vals = [self.scene_value(family, f"{p}-{variant}", inp, fn=lambda r, o=o: r["truth"] == o)
                    for p in self.pairs.get(scenario, [])]
            vals = [v for v in vals if v is not None]
            if vals:
                best = max(best or 0.0, float(np.mean(vals)))
        return best

    def pooled_k_bar(self) -> Optional[float]:
        """The best score one constant answer gets on K across the scenarios that were run, equal weight per scenario:
        for each count option, the mean over those scenarios of the mean over their control scenes of the share of
        runs whose truth is that option; the largest (1/3 for three scenarios, 1/2 for two)."""
        best = None
        for o in self.count_opts:
            per = []
            for sc in self.ran:
                vals = [v for p in self.pairs[sc] if (v := self.scene_value("K", f"{p}-control", "two_ear",
                                                                             fn=lambda r, o=o: r["truth"] == o)) is not None]
                per.append(float(np.mean(vals)) if vals else 0.0)
            if per:
                best = max(best or 0.0, float(np.mean(per)))
        return best

    def gates(self) -> dict:
        """PLAN section 6 and its amendment of 2026-12-01: gates over the scenarios that were run only. K gates per run
        scenario; the pooled K gate needs at least two; A1 needs (a)."""
        g = {}
        kb = float(self.sc["k_bar"])
        if len(self.ran) >= 2:                      # with one scenario run, K cannot be gated at all
            for sc in self.ran:
                ci = self.boot([list(self.control_values(sc, "K").values())])
                g[f"K_{sc}"] = {"bar": kb, "ci": ci, "pass": ci is not None and ci["lo"] > kb}
            groups = [list(self.control_values(sc, "K").values()) for sc in self.ran]
            bar = self.pooled_k_bar()
            ci = self.boot(groups, [1.0 / len(self.ran)] * len(self.ran))
            g["K_pooled"] = {"bar": bar, "scenarios": list(self.ran), "ci": ci,
                             "pass": ci is not None and ci["lo"] > bar}
        for sc, fam in (("a_gap", "A1"), ("b_cross", "B1"), ("b_cross", "B2")):
            if sc not in self.ran:
                continue
            bar = self.side_bar(sc, fam)
            ci = self.boot([list(self.control_values(sc, fam).values())])
            g[f"{fam}_{sc}"] = {"bar": bar, "ci": ci, "pass": ci is not None and bar is not None and ci["lo"] > bar}
        return g

    # --- the (b) floor
    def excess(self) -> dict:
        """Share of hard-scene B2 runs answering the starting side minus share of (a) control A1 runs answering the
        starting side; the (b) pairs and the (a) pairs bootstrapped independently. Not computed when (a) or (b) was
        not run (PLAN amendment 2026-12-01)."""
        if "a_gap" not in self.ran or "b_cross" not in self.ran:
            return {"b_hard_B2_start_side_share": None, "a_control_A1_start_side_share": None, "excess": None,
                    "identity_switch_wording": False,
                    "note": "not computed: " + ("(a) was not run, so the single-moving-source gate was not available"
                                                if "a_gap" not in self.ran else "(b) was not run")}
        def start_side(r):
            i = self.inst[(r["scene_uid"], r["qid"])]
            return r["pred"] is not None and qs.side_bin_of_option(r["pred"], self.cfg) == i["start_side"]
        b = [v for p in self.pairs.get("b_cross", []) if (v := self.scene_value("B2", f"{p}-hard", "two_ear", fn=start_side)) is not None]
        a = [v for p in self.pairs.get("a_gap", []) if (v := self.scene_value("A1", f"{p}-control", "two_ear", fn=start_side)) is not None]
        ci = self.boot([b, a], [1.0, -1.0])
        return {"b_hard_B2_start_side_share": float(np.mean(b)) if b else None,
                "a_control_A1_start_side_share": float(np.mean(a)) if a else None, "excess": ci,
                "identity_switch_wording": ci is not None and ci["lo"] > 0}

    # --- headlines and verdicts
    def headline(self, scenario: str, pairs=None) -> dict:
        fam, kind = HEADLINE[scenario]
        pv = self.pair_values(scenario, fam, kind, "two_ear", pairs)
        return {"family": fam, "kind": kind, "n_pairs": len(pv), "ci": self.boot([list(pv.values())])}

    def leave_one_out(self, scenario: str, attr: str) -> dict:
        members = getattr(self, attr)
        pairs = self.pairs.get(scenario, [])
        out = {}
        for x in sorted(set().union(*[members[p] for p in pairs]) if pairs else []):
            keep = [p for p in pairs if x not in members[p]]
            h = self.headline(scenario, keep)
            out[x] = {"n_pairs": h["n_pairs"], "ci": h["ci"]}
        return out

    def verdicts(self) -> dict:
        gates = self.gates()
        kg = [k for k in gates if k.startswith("K_")]
        k_gated = len(self.ran) >= 2                # with one scenario run, K's truth is the same everywhere
        need = {"a_gap": kg + ["A1_a_gap"],
                "b_cross": ["B1_b_cross", "B2_b_cross"] + (["A1_a_gap"] if "a_gap" in self.ran else []),
                "c_same_class": kg}
        out = {}
        for sc in qs.SCENARIO_FAMILIES:
            n_pairs = len(self.pairs.get(sc, []))
            h = self.headline(sc)
            loco = self.leave_one_out(sc, "pair_clips")
            iv = interval_verdict(h["ci"])
            failed = [k for k in need[sc] if not gates.get(k, {}).get("pass", False)]   # absent only when sc was not run
            if HEADLINE[sc][0] == "K" and not k_gated:
                failed.append("K not gated: only one scenario was run")
            if sc not in self.ran:
                failed = []                         # TOO_FEW: not run, no gate read
            notes = []
            if sc not in self.ran and n_pairs:
                notes.append(self.TOO_FEW_LABEL + f": {n_pairs} pairs were run")
            if sc == "b_cross" and "a_gap" not in self.ran:
                notes.append("(a) was not run: (b) is read on its B1 and B2 gates alone; the single-moving-source gate "
                             "was not available, the excess is not computed and 'identity switch' is not used")
            if self.n_disagree and self.parser == "vendored":
                v = "INVALID"
            elif n_pairs < self.min_pairs:
                v = "TOO_FEW"
            elif failed:
                v = "NOT_READABLE"
            elif iv == "ABOVE_ZERO":
                v = "GAP" if all(x["ci"] is not None and x["ci"]["lo"] > 0 for x in loco.values()) else "GAP_NOT_ROBUST"
            elif iv == "BELOW_ZERO":
                v = "REVERSED"
            elif iv == "INCLUDES_ZERO":
                v = "NO_GAP_SEEN"
            else:
                v = "TOO_FEW"
            out[sc] = {"verdict": v, "n_pairs": n_pairs, "min_pairs": self.min_pairs, "headline": h, "notes": notes,
                       "failed_gates": failed, "leave_one_clip_out": loco,
                       "leave_one_class_out": self.leave_one_out(sc, "pair_classes"),
                       "loco_not_above_zero": sorted(k for k, x in loco.items() if x["ci"] is None or x["ci"]["lo"] <= 0)}
        return {"gates": gates, "scenarios_run": list(self.ran), "scenarios": out}

    # --- secondaries (reported, no verdict)
    def secondaries(self) -> dict:
        q = self.cfg["questions"]
        groups = defaultdict(list)
        for r in self.runs:
            groups[(r["scenario"], r["family"], r["variant"], r["input"])].append(r)
        by_q = {}
        for (sc, fam, var, inp), rs in sorted(groups.items()):
            inst_ok = defaultdict(list)
            for r in rs:
                inst_ok[(r["scene_uid"], r["qid"])].append(r["correct"])
            k, n = sum(r["correct"] for r in rs), len(rs)
            by_q[f"{sc}|{fam}|{var}|{inp}"] = {
                "n_runs": n, "n_correct": k, "accuracy": k / n, "chance": 1.0 / len(rs[0]["options"]),
                "wilson95": ml.wilson(k, n), "n_unparsed": sum(r["unparsed"] for r in rs),
                "all_rotations_share": float(np.mean([all(v) for v in inst_ok.values()])),
                "answers": dict(Counter(r["pred"] or "unparsed" for r in rs)),
                "best_constant_bar": self.side_bar(sc, fam, inp, var) if fam in SIDE_FAMILIES else None,
                **({"status": self.label(sc)} if self.label(sc) else {})}
        # error types
        err = {}
        for sc, fam in (("b_cross", "B2"), ("a_gap", "A1")):
            for var in ("hard", "control"):
                for inp in self.cfg["model"]["inputs"]:
                    rs = groups.get((sc, fam, var, inp), [])
                    if rs:
                        ss = [r["pred"] is not None and qs.side_bin_of_option(r["pred"], self.cfg) ==
                              self.inst[(r["scene_uid"], r["qid"])]["start_side"] for r in rs]
                        err[f"{fam}_start_side_share|{var}|{inp}"] = float(np.mean(ss))
                        if self.label(sc):
                            err[f"{fam}_start_side_share|{var}|{inp}|status"] = self.label(sc)
        for sc in qs.SCENARIO_FAMILIES:
            for var in ("hard", "control"):
                for inp in self.cfg["model"]["inputs"]:
                    rs = groups.get((sc, "K", var, inp), [])
                    if rs:
                        err[f"K_merge_one_or_two|{sc}|{var}|{inp}"] = float(np.mean([r["pred"] in self.count_opts[:2] for r in rs]))
                        err[f"K_split_two_or_more|{sc}|{var}|{inp}"] = float(np.mean([r["pred"] in self.count_opts[1:] for r in rs]))
                        err[f"K_unparsed|{sc}|{var}|{inp}"] = float(np.mean([r["unparsed"] for r in rs]))
                        if self.label(sc):
                            err[f"K|{sc}|{var}|{inp}|status"] = self.label(sc)
        # tallies per clip, class, correct side, start side, azimuth band
        tallies = {k: defaultdict(lambda: [0, 0]) for k in ("clip", "class", "truth_side", "start_side", "azimuth_band", "side_answers")}
        bands = self.sc["azimuth_bands_deg"]
        for r in self.runs:
            i = self.inst[(r["scene_uid"], r["qid"])]
            base = f"{r['scenario']}|{r['family']}|{r['variant']}|{r['input']}"
            clips = [i["clip_id"]] if i.get("clip_id") else i["clips"]
            classes = [i["cls"]] if i.get("cls") else sorted(set(i["classes"]))
            for c in clips:
                t = tallies["clip"][f"{base}|{c}"]; t[0] += 1; t[1] += int(r["correct"])
            for c in classes:
                t = tallies["class"][f"{base}|{c}"]; t[0] += 1; t[1] += int(r["correct"])
            if r["family"] in SIDE_FAMILIES:
                for key, val in (("truth_side", i["truth_side"]), ("start_side", i["start_side"])):
                    t = tallies[key][f"{base}|{val}"]; t[0] += 1; t[1] += int(r["correct"])
                ans = qs.side_bin_of_option(r["pred"], self.cfg) if r["pred"] else "unparsed"
                tallies["side_answers"][f"{base}|{ans}"][0] += 1
                if r["family"] in ("C1", "C2"):
                    a = abs(float(i["azimuth_deg"]))
                    band = next((f"{lo}-{hi}" for lo, hi in bands if lo <= a <= hi), "other")
                    t = tallies["azimuth_band"][f"{base}|{band}"]; t[0] += 1; t[1] += int(r["correct"])
        tallies = {k: {kk: {"n": v[0], "correct": v[1], **({"status": self.label(kk.split("|")[0])}
                                                            if kk.split("|")[0] in qs.SCENARIO_FAMILIES and self.label(kk.split("|")[0]) else {})}
                       for kk, v in sorted(d.items())} for k, d in tallies.items()}
        # re-weighting to equal sides ((a) and (c), PLAN section 5)
        rew = {}
        for (sc, fam, var, inp), rs in sorted(groups.items()):
            if fam not in ("A1", "C1", "C2"):
                continue
            sides = Counter(self.inst[(r["scene_uid"], r["qid"])]["truth_side"] for r in rs)
            share = max(sides.values()) / len(rs)
            entry = {"truth_side_counts": dict(sides), "largest_share": share}
            if share > float(self.sc["reweight_side_share"]):
                per = [np.mean([r["correct"] for r in rs if self.inst[(r["scene_uid"], r["qid"])]["truth_side"] == s]) for s in sides]
                entry["reweighted_accuracy"] = float(np.mean(per))
            if self.label(sc):
                entry["status"] = self.label(sc)
            rew[f"{sc}|{fam}|{var}|{inp}"] = entry
        # one-channel headlines (reported), (c) split by the control's voice, K answer distributions
        one = {sc: dict(self.headline_input(sc, "one_channel"), **({"status": self.label(sc)} if self.label(sc) else {}))
               for sc in qs.SCENARIO_FAMILIES}
        cv = {}
        for has in (True, False):
            ps = [p for p in self.pairs.get("c_same_class", []) if self.pair_voice[p] == has]
            cv["control_has_voice" if has else "control_no_voice"] = dict(
                self.headline("c_same_class", ps), **({"status": self.label("c_same_class")} if self.label("c_same_class") else {}))
        return {"by_question": by_q, "error_types": err, "tallies": tallies, "reweighted": rew,
                "headline_one_channel": one, "c_split_by_control_voice": cv,
                "uses_direction_one_channel": {k: v for k, v in by_q.items() if k.endswith("|one_channel") and
                                               k.split("|")[1] in SIDE_FAMILIES}}

    def headline_input(self, scenario: str, inp: str) -> dict:
        fam, kind = HEADLINE[scenario]
        pv = self.pair_values(scenario, fam, kind, inp)
        return {"family": fam, "kind": kind, "n_pairs": len(pv), "ci": self.boot([list(pv.values())])}

    def level_readout(self) -> dict:
        """PLAN amendment 2026-12-02, part 3 (descriptive, outside every gate and verdict): scenes split by their two-ear
        file's peak before the shared gain, above the bring-up's largest two-ear peak or at or below it; per scenario,
        variant, question family and input, the mean scene value in each group with the number of scenes (for K also
        the mean split rate, the (a) headline's kind). No interval, no test, no verdict."""
        note = "descriptive only (PLAN amendment 2026-12-02, part 3): no interval, no test, no verdict"
        if self.two_ear_peaks is None:
            return {"note": "not computed: no peaks.json in the run folder"}
        thr = float(self.cfg["peak_check"]["bringup_max_two_ear_peak"])
        groups = ("above_bringup_max", "at_or_below_bringup_max")
        meta, cells = {}, defaultdict(lambda: {g: {"acc": [], "split": []} for g in groups})
        for r in self.runs:
            meta[r["scene_uid"]] = (r["scenario"], r["variant"])
        for (fam, uid, inp) in sorted(self.by):
            key = f"{uid}_two_ear"
            if key not in self.two_ear_peaks:       # descriptive only: never blocks the verdicts
                return {"note": f"not computed: peaks.json has no peak for {key} (another generator output?)"}
            g = groups[0] if self.two_ear_peaks[key] > thr else groups[1]
            sc, var = meta[uid]
            c = cells[f"{sc}|{var}|{fam}|{inp}"][g]
            c["acc"].append(self.scene_value(fam, uid, inp))
            if fam == "K":
                c["split"].append(self.scene_value(fam, uid, inp, "split"))
        out = {}
        for k, d in sorted(cells.items()):
            out[k] = {g: {"n_scenes": len(v["acc"]), "mean_scene_value": float(np.mean(v["acc"])) if v["acc"] else None,
                          **({"mean_split_rate": float(np.mean(v["split"])) if v["split"] else None}
                             if k.split("|")[2] == "K" else {})} for g, v in d.items()}
            if self.label(k.split("|")[0]):
                out[k]["status"] = self.label(k.split("|")[0])
        scenes = {u for (_f, u, _i) in self.by}
        n_above = sum(self.two_ear_peaks[f"{u}_two_ear"] > thr for u in scenes)
        return {"note": note, "threshold_two_ear_peak_before_gain": thr, "n_scenes_above": n_above,
                "n_scenes_at_or_below": len(scenes) - n_above, "cells": out}

    TOO_FEW_LABEL = "TOO_FEW: reported without a verdict (under min_pairs pairs; not in the gates)"

    def label(self, scenario: str) -> Optional[str]:
        """PLAN amendment 2026-12-01 (planning's ruling): a scenario rendered but left under min_pairs pairs keeps its
        runs, reported without a verdict; every figure of it carries this label."""
        return None if scenario in self.ran else self.TOO_FEW_LABEL

    def summary(self) -> dict:
        v = self.verdicts()
        return {"parser": self.parser, "parser_check": {"n_runs": len(self.runs), "n_disagree": self.n_disagree,
                                                       "run_invalid": bool(self.n_disagree) and self.parser == "vendored"},
                "n_unparsed": sum(r["unparsed"] for r in self.runs), **v, "excess_b_over_a_floor": self.excess(),
                "secondary": self.secondaries(), "level_readout": self.level_readout(), "min_pairs": self.min_pairs}


def two_ear_peaks_before_gain(run_dir: Path) -> Optional[Dict[str, float]]:
    """peaks.json of the run folder (peak_check.py): every two-ear file's peak before the shared gain; None without it."""
    p = Path(run_dir) / "peaks.json"
    if not p.is_file():
        return None
    pk = json.loads(p.read_text(encoding="utf-8"))
    raw = pk["peaks"] if pk.get("shared_gain_db") is None else pk["peaks_before_gain"]
    return {k: float(v) for k, v in raw.items() if k.endswith("_two_ear")}


def identity_switch_line(s: dict) -> str:
    """The console line on the (b) excess over the (a) floor. The words "identity switch" are allowed only when the
    excess interval is above zero AND (b) has a verdict that is read (PLAN section 6 puts NOT_READABLE first; a TOO_FEW
    scenario is reported without a verdict). The planning lead's reading of 2026-12-02 for run scored-v1-gain."""
    ex = s["excess_b_over_a_floor"]
    if ex["excess"] is None:
        return f"excess over the (a) floor: {ex['note']}"
    e = ex["excess"]
    head = f"excess over the (a) floor: {e['estimate']:+.3f} [{e['lo']:+.3f}, {e['hi']:+.3f}]; "
    vb = s["scenarios"].get("b_cross", {}).get("verdict")
    if vb in ("NOT_READABLE", "TOO_FEW"):
        return head + f"'identity switch' is not used for (b): (b) is {vb}"
    return head + f"'identity switch' {'may' if ex['identity_switch_wording'] else 'may not'} be used for (b)"


def main(argv=None) -> int:
    import yaml
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=_paths.EXP / "config.yaml")
    ap.add_argument("--run-dir", type=Path, required=True, help="run_scored.py output (runs.jsonl, questions.json)")
    ap.add_argument("--parser", choices=("vendored", "release"), default="vendored")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    recs = ml.jsonl_read(a.run_dir / "runs.jsonl")
    inst = json.loads((a.run_dir / "questions.json").read_text(encoding="utf-8"))["instances"]
    s = Scorer(recs, inst, cfg, a.parser, two_ear_peaks=two_ear_peaks_before_gain(a.run_dir)).summary()
    name = "score_summary.json" if a.parser == "vendored" else "score_summary_release_parser.json"
    (a.run_dir / name).write_text(json.dumps(s, indent=1, default=float), encoding="utf-8")
    for sc, r in s["scenarios"].items():
        ci = r["headline"]["ci"]
        iv = "none" if ci is None else f"{ci['estimate']:+.3f} [{ci['lo']:+.3f}, {ci['hi']:+.3f}]"
        print(f"{sc:14s} {r['verdict']:15s} pairs {r['n_pairs']:3d}  {r['headline']['family']} {iv}  failed gates {r['failed_gates']}")
        for note in r["notes"]:
            print(f"{'':14s} note: {note}")
    print(identity_switch_line(s))
    print(f"parser disagreements: {s['parser_check']['n_disagree']} of {s['parser_check']['n_runs']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
