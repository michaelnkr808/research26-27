"""Unit tests of questions.py on the Mac. Run from this folder:
  /opt/homebrew/bin/python3.11 -m unittest -v test_questions test_score test_run_scored
The listen-v1 records are the scene generator's committed ground truth; the edited copies made here are test inputs.
"""
from __future__ import annotations

import copy
import json
import re
import unittest

import yaml

import _paths
import midasheng_lib as ml
import questions as qs

CFG = yaml.safe_load((_paths.EXP / "config.yaml").read_text(encoding="utf-8"))
LV1 = _paths.GENERATOR / "results" / "listen-v1" / "gen"
DRY = {"require_scored": False, "require_audibility": False, "class_names": {"telephone": "the telephone"}}


def gt(uid):
    return json.loads((LV1 / "ground_truth" / f"{uid}.json").read_text())


def by_qid(insts):
    return {i["qid"]: i for i in insts}


class Bins(unittest.TestCase):
    def test_edges(self):
        b = CFG["questions"]["bins"]
        for az, want in ((0, qs.AHEAD), (10, qs.AHEAD), (-10, qs.AHEAD), (10.01, None), (29.99, None), (-20, None),
                         (30, qs.LEFT), (-30, qs.RIGHT), (90, qs.LEFT), (150, qs.LEFT), (-150, qs.RIGHT), (150.0005, qs.LEFT)):
            self.assertEqual(qs.side_bin(az, b), want, az)
        for az in (151, -170, 180):
            with self.assertRaises(qs.TruthError):
                qs.side_bin(az, b)


class Wording(unittest.TestCase):
    def test_texts_and_options_are_the_plans(self):
        plan = (_paths.EXP / "PLAN.md").read_text(encoding="utf-8")
        rows = {m.group(1): (m.group(2), m.group(3)) for m in
                re.finditer(r'^\| (K|A1|A2|B1|B2|B3|C1|C2) \| [^|]+\| "?(.*?)"? \| (.*?) \| (?:yes|no) \|$', plan, re.M)}
        self.assertEqual(sorted(rows), sorted(qs.FAMILIES))
        t = CFG["questions"]["texts"]
        for f in qs.FAMILIES:
            if f != "C2":
                self.assertEqual(t[f], rows[f][0], f)
        self.assertEqual(t["C2"], t["C1"].replace("the first one", "the last one"))
        o = CFG["questions"]["options"]
        self.assertEqual(" / ".join(o["count"]), rows["K"][1])
        self.assertEqual(" / ".join(o["side"]), rows["A1"][1])
        self.assertEqual(" / ".join(o["yes_no"]), rows["A2"][1])
        idt = {m.group(1): m.group(2) == "yes" for m in
               re.finditer(r'^\| (K|A1|A2|B1|B2|B3|C1|C2) \|.*\| (yes|no) \|$', plan, re.M)}
        self.assertEqual(idt, qs.IDENTITY)
        self.assertEqual(set(CFG["class_names"]), {"speech", "vacuum_cleaner", "washing_machine", "clock_alarm", "dog"})


class ListenV1Truths(unittest.TestCase):
    def test_a(self):
        h, c = (by_qid(qs.scene_questions(gt(f"a_gap-00-{v}"), CFG, **DRY)) for v in ("hard", "control"))
        self.assertEqual((h["K"]["truth"], c["K"]["truth"]), ("One", "One"))
        self.assertEqual((h["A2"]["truth"], c["A2"]["truth"]), ("Yes", "No"))
        self.assertAlmostEqual(h["A2"]["inner_silence_s"], 3.0)
        self.assertEqual((h["A1"]["truth"], h["A1"]["start_side"]), ("Right side", qs.LEFT))   # starts left (pairs.jsonl)
        self.assertEqual(h["A1"]["truth"], c["A1"]["truth"])

    def test_b(self):
        h, c = (by_qid(qs.scene_questions(gt(f"b_cross-01-{v}"), CFG, **DRY)) for v in ("hard", "control"))
        self.assertEqual(h["K"]["truth"], "Two")
        self.assertEqual((h["B1_s0"]["truth"], h["B2_s0"]["truth"], c["B2_s0"]["truth"]), ("Left side", "Right side", "Left side"))
        self.assertEqual((h["B1_s1"]["truth"], h["B2_s1"]["truth"], c["B2_s1"]["truth"]), ("Right side", "Left side", "Right side"))
        self.assertEqual((h["B3"]["truth"], c["B3"]["truth"]), ("Yes", "No"))
        self.assertEqual(h["B3"]["text"], c["B3"]["text"])                    # the name order is the pair's
        self.assertIn("the vacuum cleaner", h["B1_s0"]["text"])
        self.assertIn("the person speaking", h["B1_s1"]["text"])
        orders = {qs.pair_draw(CFG["seed"], f"b_cross-{i:02d}") for i in range(40)}
        self.assertEqual(orders, {0, 1})

    def test_c_first_last_and_the_10_to_30_exclusion(self):
        h = by_qid(qs.scene_questions(gt("c_same_class-01-hard"), CFG, **DRY))
        self.assertEqual(h["K"]["truth"], "Three")
        self.assertFalse(h["C1"]["asked"])                                    # 22.9 degrees: between 10 and 30
        self.assertEqual(h["C1"]["not_asked_reason"], "between 10 and 30 degrees off centre")
        self.assertEqual(h["C2"]["truth"], "Left side")
        g = gt("c_same_class-00-hard")
        first = min(g["sources"], key=lambda s: s["sounding_intervals_s"][0][0])
        self.assertEqual(by_qid(qs.scene_questions(g, CFG, **DRY))["C1"]["azimuth_deg"], first["steps"][0]["azimuth_deg"])

    def test_runs_rotate_truth_through_every_letter(self):
        insts = qs.scene_questions(gt("b_cross-00-hard"), CFG, **DRY)
        runs = qs.runs_of(by_qid(insts)["B2_s0"], ["two_ear", "one_channel"])
        self.assertEqual(len(runs), 6)
        two = [r for r in runs if r["input"] == "two_ear"]
        self.assertEqual(sorted(r["answer_letter"] for r in two), ["<A>", "<B>", "<C>"])
        for r in two:
            self.assertEqual(r["prompt"], ml.build_prompt(by_qid(insts)["B2_s0"]["text"], r["options"]))
            self.assertEqual(r["options"][ml.UPPER.index(r["answer_letter"][1])], r["truth"])
        b = qs.build_all(qs.load_scenes(LV1), CFG, **DRY)
        self.assertEqual(b["n_runs"], sum(len(i["options"]) * 2 for i in b["instances"] if i["asked"]))


class Conditions(unittest.TestCase):
    def test_refusals(self):
        g = gt("c_same_class-00-control")
        with self.assertRaises(qs.TruthError):                       # telephone is listening_only
            qs.scene_questions(g, CFG, require_audibility=False)
        with self.assertRaises(qs.TruthError):                       # no audibility record
            qs.scene_questions(gt("c_same_class-00-hard"), CFG)
        rep = copy.deepcopy(gt("c_same_class-00-hard"))
        rep["sources"][1]["clip_id"] = rep["sources"][0]["clip_id"]
        with self.assertRaises(qs.TruthError):
            qs.scene_questions(rep, CFG, **DRY)
        behind = copy.deepcopy(gt("c_same_class-00-hard"))
        first = min(behind["sources"], key=lambda s: s["sounding_intervals_s"][0][0])
        for st in first["steps"]:
            st["azimuth_deg"] = 170.0
        with self.assertRaises(qs.TruthError):
            qs.scene_questions(behind, CFG, **DRY)

    def with_audibility(self, g, end=1.0, start=1.0, interval=2.0):
        g = copy.deepcopy(g)
        for s in g["sources"]:
            s["clip_use"] = "scored"
            s["audibility"] = {"nonquiet_s_by_interval": [interval] * len(s["sounding_intervals_s"]),
                               "nonquiet_s_window": {"start": start, "end": end}}
        return g

    def test_window_and_interval_rules(self):
        h = self.with_audibility(gt("a_gap-01-hard"), end=0.29)
        c = self.with_audibility(gt("a_gap-01-control"), end=0.29)
        for g in (h, c):
            q = by_qid(qs.scene_questions(g, CFG))
            self.assertFalse(q["A1"]["asked"])
            self.assertIn("end window", q["A1"]["not_asked_reason"])
        q = by_qid(qs.scene_questions(self.with_audibility(gt("a_gap-01-hard"), end=0.3), CFG))
        self.assertTrue(q["A1"]["asked"])
        with self.assertRaises(qs.TruthError):                      # hard and control would ask differently
            qs.build_all([h, self.with_audibility(gt("a_gap-01-control"), end=0.3)], CFG)
        with self.assertRaises(qs.TruthError):
            qs.scene_questions(self.with_audibility(gt("a_gap-01-hard"), interval=0.99), CFG)
        cc = self.with_audibility(gt("c_same_class-01-hard"), start=0.0, end=0.0)      # (c) has no window rule
        self.assertTrue(by_qid(qs.scene_questions(cc, CFG))["C2"]["asked"])
        bb = self.with_audibility(gt("b_cross-01-hard"), start=0.1)
        q = by_qid(qs.scene_questions(bb, CFG))
        self.assertFalse(q["B1_s0"]["asked"])
        self.assertTrue(q["B2_s0"]["asked"])


if __name__ == "__main__":
    unittest.main()
