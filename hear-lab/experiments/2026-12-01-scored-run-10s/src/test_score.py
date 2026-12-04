"""Unit tests of score.py on the Mac (statistics, gates, verdict order, the (b) floor) and the dry pass end to end."""
from __future__ import annotations

import json
import unittest

import numpy as np
import yaml

import _paths
import dry_pass
import questions as qs
import score

CFG = yaml.safe_load((_paths.EXP / "config.yaml").read_text(encoding="utf-8"))


class Bootstrap(unittest.TestCase):
    def test_constant_and_seeded(self):
        ci = score.boot_ci([np.full(7, 0.5)], [1.0], 1, 1000, 0.95)
        self.assertEqual((ci["estimate"], ci["lo"], ci["hi"]), (0.5, 0.5, 0.5))
        x = np.random.default_rng(3).random(50)
        a = score.boot_ci([x], [1.0], 9, 2000, 0.95)
        self.assertEqual(a, score.boot_ci([x], [1.0], 9, 2000, 0.95))
        self.assertLess(a["lo"], x.mean())
        self.assertGreater(a["hi"], x.mean())
        rng = np.random.default_rng(9)                                  # the percentile interval, by hand
        means = x[rng.integers(0, 50, size=(2000, 50))].mean(axis=1)
        self.assertAlmostEqual(a["lo"], float(np.percentile(means, 2.5)))
        two = score.boot_ci([np.ones(5), np.zeros(8)], [1.0, -1.0], 1, 500, 0.95)
        self.assertEqual((two["estimate"], two["lo"], two["hi"], two["n"]), (1.0, 1.0, 1.0, [5, 8]))
        self.assertIsNone(score.boot_ci([[]], [1.0], 1, 10, 0.95))
        self.assertEqual([score.interval_verdict(d) for d in ({"lo": 0.1, "hi": 1}, {"lo": -1, "hi": -0.1},
                                                              {"lo": -0.1, "hi": 0.1}, None)],
                         ["ABOVE_ZERO", "BELOW_ZERO", "INCLUDES_ZERO", "NO_PAIRS"])


def setup(policy, mirror=True):
    gts = qs.load_scenes(dry_pass.LISTEN_V1)
    if mirror:
        gts += [dry_pass.mirrored(g) for g in gts if g["scenario"] == "a_gap"]
    b = qs.build_all(gts, CFG, **dry_pass.DRY)
    inst = {(i["scene_uid"], i["qid"]): i for i in b["instances"]}
    return dry_pass.records(b["runs"], inst, CFG, dry_pass.policy(policy)), b["instances"]


class Scoring(unittest.TestCase):
    def test_unparsed_K_stays_in_the_denominator(self):
        recs, inst = setup("oracle")
        for r in recs:
            if r["family"] == "K" and r["scene_uid"] == "a_gap-00-hard" and r["rotate_id"] < 2:
                r["vendored_parse"] = r["release_parse"] = "Z"           # no letter
        s = score.Scorer(recs, inst, CFG, min_pairs=2)
        self.assertEqual(s.scene_value("K", "a_gap-00-hard", "two_ear", "split"), 0.0)   # unparsed is not split
        self.assertEqual(s.scene_value("K", "a_gap-00-hard", "two_ear"), 0.5)           # and is wrong
        self.assertEqual(sum(r["unparsed"] for r in s.runs), 4)                          # both inputs

    def test_bars(self):
        recs, inst = setup("oracle")
        s = score.Scorer(recs, inst, CFG, min_pairs=2)
        self.assertEqual(s.side_bar("b_cross", "B2"), 0.5)               # one source on each side in every scene
        self.assertEqual(s.side_bar("a_gap", "A1"), 0.5)                 # with the mirrored copies
        recs, inst = setup("oracle", mirror=False)
        self.assertEqual(score.Scorer(recs, inst, CFG, min_pairs=2).side_bar("a_gap", "A1"), 1.0)
        g = score.Scorer(recs, inst, CFG, min_pairs=2).gates()
        self.assertFalse(g["A1_a_gap"]["pass"])                         # a constant answer would be right: no gate
        self.assertTrue(g["K_pooled"]["pass"])

    def test_pooled_K_gate_catches_random_counts(self):
        recs, inst = setup("oracle")
        for r in recs:                     # answers One, Two, Three by rotation: right once in three on the controls
            if r["family"] == "K":
                ans = ["One", "Two", "Three", "One"][r["rotate_id"]]
                letter = "ABCD"[r["options"].index(ans)]
                r["vendored_parse"] = r["release_parse"] = f"<{letter}>"
        g = score.Scorer(recs, inst, CFG, min_pairs=2).gates()
        self.assertTrue(g["K_a_gap"]["pass"])                       # 0.5 against 0.25
        self.assertFalse(g["K_c_same_class"]["pass"])               # 0.25: not above 0.25
        self.assertFalse(g["K_pooled"]["pass"])
        self.assertAlmostEqual(g["K_pooled"]["ci"]["estimate"], (0.5 + 0.25 + 0.25) / 3)

    def test_level_readout(self):
        """PLAN amendment 2026-12-02, part 3: scenes split by the two-ear peak before the gain; means and counts only."""
        recs, inst = setup("hard_wrong")
        self.assertEqual(score.Scorer(recs, inst, CFG, min_pairs=2).level_readout()["note"],
                         "not computed: no peaks.json in the run folder")
        uids = sorted({r["scene_uid"] for r in recs})
        thr = CFG["peak_check"]["bringup_max_two_ear_peak"]
        pk = {f"{u}_two_ear": (thr + 1 if u.endswith("-hard") else thr) for u in uids}   # equal to the bar: not above
        s = score.Scorer(recs, inst, CFG, min_pairs=2, two_ear_peaks=pk)
        lr = s.level_readout()
        self.assertEqual((lr["n_scenes_above"], lr["n_scenes_at_or_below"]),
                         (sum(u.endswith("-hard") for u in uids), sum(u.endswith("-control") for u in uids)))
        hard = [u for u in uids if u.startswith("b_cross") and u.endswith("-hard")]
        cell = lr["cells"]["b_cross|hard|B2|two_ear"]
        self.assertEqual(cell["above_bringup_max"]["n_scenes"], len(hard))
        self.assertEqual(cell["at_or_below_bringup_max"], {"n_scenes": 0, "mean_scene_value": None})
        self.assertAlmostEqual(cell["above_bringup_max"]["mean_scene_value"],
                               float(np.mean([s.scene_value("B2", u, "two_ear") for u in hard])))
        k = lr["cells"]["a_gap|control|K|one_channel"]["at_or_below_bringup_max"]
        self.assertIn("mean_split_rate", k)
        keys = {k for c in lr["cells"].values() for g in c.values() if isinstance(g, dict) for k in g}
        self.assertEqual(keys, {"n_scenes", "mean_scene_value", "mean_split_rate"})          # no interval, no verdict
        self.assertNotIn("status", lr["cells"]["c_same_class|hard|K|two_ear"])          # (c) was run here: no TOO_FEW label
        self.assertIn("level_readout", s.summary())
        bad = score.Scorer(recs, inst, CFG, min_pairs=2, two_ear_peaks=dict(list(pk.items())[1:]))
        self.assertTrue(bad.level_readout()["note"].startswith("not computed: peaks.json has no peak"))
        self.assertIn("scenarios", bad.summary())                                      # the verdicts are still written

    def test_excess_and_leave_one_out(self):
        recs, inst = setup("hard_wrong")
        s = score.Scorer(recs, inst, CFG, min_pairs=2)
        e = s.excess()
        self.assertEqual((e["b_hard_B2_start_side_share"], e["a_control_A1_start_side_share"]), (1.0, 0.0))
        self.assertTrue(e["identity_switch_wording"])
        v = s.verdicts()["scenarios"]
        self.assertIn("esc_vacuum_181999", v["b_cross"]["loco_not_above_zero"])   # in both (b) pairs: none left
        self.assertEqual(v["b_cross"]["verdict"], "GAP_NOT_ROBUST")
        self.assertEqual(v["a_gap"]["leave_one_clip_out"]["ss_telephone"]["n_pairs"], 2)
        self.assertIn("speech", v["c_same_class"]["leave_one_class_out"])

    def test_verdict_order(self):
        recs, inst = setup("control_wrong")
        recs[0]["release_parse"] = "Z"
        s = score.Scorer(recs, inst, CFG, min_pairs=40).summary()
        self.assertEqual({r["verdict"] for r in s["scenarios"].values()}, {"INVALID"})      # INVALID first
        s = score.Scorer(recs, inst, CFG, min_pairs=40, parser="release").summary()
        self.assertEqual({r["verdict"] for r in s["scenarios"].values()}, {"TOO_FEW"})      # then TOO_FEW
        s = score.Scorer(recs, inst, CFG, min_pairs=2, parser="release").summary()
        self.assertEqual({r["verdict"] for r in s["scenarios"].values()}, {"NOT_READABLE"})  # then the gates
        self.assertEqual(s["parser_check"]["n_disagree"], 1)
        self.assertIn("by_question", s["secondary"])
        self.assertIn("a_gap|A1|hard|two_ear", s["secondary"]["reweighted"])

    def test_gates_over_the_scenarios_run(self):
        """PLAN amendment 2026-12-01: a TOO_FEW scenario is not run; gates over the others."""
        def run(drop, policy="oracle"):
            gts = [g for g in qs.load_scenes(dry_pass.LISTEN_V1) if g["scenario"] not in drop]
            gts += [dry_pass.mirrored(g) for g in gts if g["scenario"] == "a_gap"]
            b = qs.build_all(gts, CFG, **dry_pass.DRY)
            inst = {(i["scene_uid"], i["qid"]): i for i in b["instances"]}
            return score.Scorer(dry_pass.records(b["runs"], inst, CFG, dry_pass.policy(policy)), b["instances"], CFG,
                                min_pairs=2).summary()
        s = run(())
        self.assertAlmostEqual(s["gates"]["K_pooled"]["bar"], 1 / 3)
        s = run(("a_gap",))                                       # (a) TOO_FEW
        self.assertEqual(s["scenarios_run"], ["b_cross", "c_same_class"])
        self.assertAlmostEqual(s["gates"]["K_pooled"]["bar"], 0.5)
        self.assertNotIn("A1_a_gap", s["gates"])
        self.assertNotIn("K_a_gap", s["gates"])
        self.assertIsNone(s["excess_b_over_a_floor"]["excess"])
        self.assertFalse(s["excess_b_over_a_floor"]["identity_switch_wording"])
        self.assertIn("single-moving-source gate was not available", s["scenarios"]["b_cross"]["notes"][0])
        self.assertEqual([s["scenarios"][x]["verdict"] for x in qs.SCENARIO_FAMILIES], ["TOO_FEW", "NO_GAP_SEEN", "NO_GAP_SEEN"])
        s = run(("c_same_class",), "hard_wrong")                  # (c) TOO_FEW
        self.assertAlmostEqual(s["gates"]["K_pooled"]["bar"], 0.5)
        self.assertEqual([s["scenarios"][x]["verdict"] for x in qs.SCENARIO_FAMILIES], ["GAP", "GAP_NOT_ROBUST", "TOO_FEW"])
        self.assertTrue(s["excess_b_over_a_floor"]["identity_switch_wording"])
        s = run(("b_cross", "c_same_class"))                      # two TOO_FEW: K cannot be gated
        self.assertNotIn("K_pooled", s["gates"])
        self.assertEqual(s["scenarios"]["a_gap"]["verdict"], "NOT_READABLE")
        self.assertIn("K not gated: only one scenario was run", s["scenarios"]["a_gap"]["failed_gates"])
        s = run(("a_gap", "c_same_class"))                        # (b) alone: read on B1 and B2
        self.assertEqual(s["scenarios"]["b_cross"]["verdict"], "NO_GAP_SEEN")
        self.assertEqual(s["scenarios"]["b_cross"]["failed_gates"], [])
        self.assertEqual(s["scenarios"]["c_same_class"]["failed_gates"], [])

    def test_rendered_but_under_min_pairs_is_labelled_and_K_not_gated(self):
        """Planning's ruling: a scenario rendered but under min_pairs keeps its runs, reported without a verdict; with
        one scenario left, no K gate exists at all."""
        recs, inst = setup("oracle")                              # (a) 4 pairs with the mirrored copies, (b) and (c) 2
        s = score.Scorer(recs, inst, CFG, min_pairs=3).summary()
        self.assertEqual(s["scenarios_run"], ["a_gap"])
        self.assertFalse(any(k.startswith("K_") for k in s["gates"]))
        self.assertEqual(s["scenarios"]["a_gap"]["verdict"], "NOT_READABLE")
        for sc in ("b_cross", "c_same_class"):
            self.assertEqual(s["scenarios"][sc]["verdict"], "TOO_FEW")
            self.assertIn("reported without a verdict", s["scenarios"][sc]["notes"][0])
            self.assertEqual(s["secondary"]["headline_one_channel"][sc]["status"], score.Scorer.TOO_FEW_LABEL)
        bq = s["secondary"]["by_question"]
        self.assertEqual(bq["b_cross|B2|hard|two_ear"]["status"], score.Scorer.TOO_FEW_LABEL)
        self.assertNotIn("status", bq["a_gap|A1|hard|two_ear"])
        self.assertTrue(all(v.get("status") for k, v in s["secondary"]["tallies"]["clip"].items() if k.startswith("c_same_class|")))

    def test_console_prints_notes(self):
        import contextlib
        import io
        import json
        import tempfile
        from pathlib import Path
        gts = [g for g in qs.load_scenes(dry_pass.LISTEN_V1) if g["scenario"] != "a_gap"]
        b = qs.build_all(gts, CFG, **dry_pass.DRY)
        inst = {(i["scene_uid"], i["qid"]): i for i in b["instances"]}
        recs = dry_pass.records(b["runs"], inst, CFG, dry_pass.policy("oracle"))
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            with open(td / "runs.jsonl", "w") as fh:
                for r in recs:
                    fh.write(json.dumps(r) + "\n")
            (td / "questions.json").write_text(json.dumps({"instances": b["instances"]}))
            cfg = dict(CFG, min_pairs=2)
            (td / "c.yaml").write_text(yaml.safe_dump(cfg))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                score.main(["--config", str(td / "c.yaml"), "--run-dir", str(td)])
            out = buf.getvalue()
        self.assertIn("single-moving-source gate was not available", out)
        self.assertIn("excess over the (a) floor: not computed", out)

    def test_identity_switch_line_follows_the_b_verdict(self):
        """'identity switch' is printed as allowed only when the excess interval is above zero and (b) has a read
        verdict; under NOT_READABLE or TOO_FEW it is not used (planning's reading of 2026-12-02)."""
        def s(verdict, lo, allowed):
            return {"scenarios": {"b_cross": {"verdict": verdict}},
                    "excess_b_over_a_floor": {"excess": {"estimate": lo + 0.1, "lo": lo, "hi": lo + 0.2},
                                              "identity_switch_wording": allowed}}
        self.assertIn("is not used for (b): (b) is NOT_READABLE", score.identity_switch_line(s("NOT_READABLE", 0.3, True)))
        self.assertIn("is not used for (b): (b) is TOO_FEW", score.identity_switch_line(s("TOO_FEW", 0.3, True)))
        self.assertIn("'identity switch' may be used for (b)", score.identity_switch_line(s("GAP", 0.3, True)))
        self.assertIn("'identity switch' may not be used for (b)", score.identity_switch_line(s("NO_GAP_SEEN", -0.1, False)))
        none = {"scenarios": {}, "excess_b_over_a_floor": {"excess": None, "note": "not computed: x"}}
        self.assertEqual(score.identity_switch_line(none), "excess over the (a) floor: not computed: x")

    def test_dry_pass(self):
        self.assertEqual(dry_pass.main(), 0)


if __name__ == "__main__":
    unittest.main()
