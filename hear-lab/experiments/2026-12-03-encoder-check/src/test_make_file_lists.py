"""Tests of make_file_lists.py: the uids match what the read-out's label builders expect, and the counts match PLAN section 8."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import _paths  # noqa: F401
import common
import make_file_lists as M
import readout as ro

CFG = common.load_config()


def fake_scenes():
    out = []
    for lvl in common.LEVELS:
        for length, sets in CFG["counts"].items():
            for st, n in sets.items():
                out += [{"uid": common.scene_uid(lvl, float(length), st, i), "level": lvl, "length_s": float(length), "set": st, "index": i}
                        for i in range(n)]
    return out


def write_ka(path):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["clip_id", "scene", "azimuth_deg", "true_side"])
        for i in range(48):
            az = (30, 60, 90)[i % 3] * (1 if i % 2 == 0 else -1)
            w.writerow([f"0168_840093_p{i}_az{az:+d}", "0168_840093", az, "left" if az > 0 else "right"])


def write_gt(d):
    d.mkdir(parents=True)
    for kind in CFG["r4"]["scenes"]:
        scen, var = kind.split("-")
        for i in range(60):
            uid = f"{scen}-{i:02d}-{var}"
            nsrc = 1 if scen == "a_gap" else 2
            (d / f"{scen}-{i:02d}-{var}.json").write_text(json.dumps({
                "scenario": scen, "variant": var, "scene_uid": uid, "scene_id": "0168_840093", "step_s": 0.1,
                "design": {"meeting_s": 5.0},
                "sources": [{"source_id": f"s{k}", "class": "dog", "steps": [{"azimuth_deg": 10.0}] * 100} for k in range(nsrc)]}))


def st(u):
    p = u.split("-")
    return p[2] if len(p) == 4 and p[0] in common.LEVELS else None


class TestFileLists(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        write_ka(d / "clips.csv")
        write_gt(d / "gt")
        cls.scenes = fake_scenes()
        cls.ka = ro.build_known_answer(d / "clips.csv")
        cls.r4 = ro.build_r4(d / "gt", CFG["r4"]["scenes"])
        cls.recs = M.build_records(cls.scenes, cls.ka, cls.r4, CFG, d / "run" / "audio", d / "ka" / "clips", d / "run" / "r4" / "gen" / "clips")
        cls.by = {r["uid"]: r for r in cls.recs}
        cls.d = d

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def triples(self, pred):
        return [(r["uid"], i, o) for r in self.recs if pred(r["uid"]) for i, offs in r["inputs"].items() for o in offs]

    def test_uids_are_the_ones_the_readout_looks_up(self):
        have = set(self.by)
        self.assertEqual({s["uid"] for s in self.scenes} | {k["uid"] for k in self.ka} | set(self.r4), have)
        self.assertEqual(len(have), len(self.recs))
        self.assertTrue(all(k["uid"].startswith("KA-") for k in self.ka))
        for u, r in ((u, self.by[u]) for u in self.r4):          # R4's wav is named by the ground truth's scene_uid
            self.assertEqual(r["wav"].name, f"{u}_two_ear.wav")
            self.assertEqual(r["wav"].parent.parts[-3:], ("r4", "gen", "clips"))
        for k in self.ka:
            self.assertEqual(self.by[k["uid"]]["wav"].name, k["uid"][3:] + "_two_ear.wav")
        s0 = self.scenes[0]["uid"]
        self.assertEqual(self.by[s0]["wav"].name, s0 + ".wav")
        self.assertEqual(self.by[s0]["wav"].parent.name, "audio")

    def test_counts_match_plan_section_8(self):
        two_ear_0 = lambda sets: [t for t in self.triples(lambda u: st(u) in sets) if t[1] == "two_ear" and t[2] == 0.0]
        # 3,900 two-ear files at 10 s (training and test set A), 1,800 files of set A on the other two inputs
        self.assertEqual(len(two_ear_0({"train", "test_a"})), 3900)
        other = [t for t in self.triples(lambda u: st(u) == "test_a") if t[2] == 0.0]
        self.assertEqual(Counter(t[1] for t in other), {"two_ear": 900, "swapped": 900, "one_channel": 900})
        # set B: two inputs, 900 files each; 30 s: 900 files x 3 inputs
        b = self.triples(lambda u: st(u) == "test_b")
        self.assertEqual(Counter(t[1] for t in b if t[2] == 0.0), {"two_ear": 900, "one_channel": 900})
        self.assertFalse(any(t[1] == "swapped" for t in b))
        t30 = self.triples(lambda u: st(u) == "test_30")
        self.assertEqual(Counter(t[1] for t in t30), {"two_ear": 900, "swapped": 900, "one_channel": 900})
        # training: two-ear only
        tr = self.triples(lambda u: st(u) == "train")
        self.assertEqual(len(tr), 3000)
        self.assertEqual({t[1] for t in tr}, {"two_ear"})
        # known answer 48 clips x 3 inputs; R4 180 scenes x 3 inputs
        self.assertEqual(len(self.triples(lambda u: u.startswith("KA-"))), 144)
        self.assertEqual(len(self.triples(lambda u: u in self.r4)), 540)
        # level readout: 100 R1 (set A) and 100 R2 (set B) scenes at the two offsets, two_ear only: 400
        ro_t = [t for t in self.triples(lambda u: True) if t[2] != 0.0]
        self.assertEqual(len(ro_t), 400)
        self.assertEqual({t[1] for t in ro_t}, {"two_ear"})
        self.assertEqual(Counter(t[0].split("-")[0] + t[0].split("-")[2] for t in ro_t), {"R1test_a": 200, "R2test_b": 200})
        self.assertEqual(sorted({t[2] for t in ro_t}), [-10.0, 10.0])
        self.assertEqual(M.counts(self.recs), {"files": 5928, "file_input_offsets": 3000 + 2700 + 1800 + 2700 + 400 + 144 + 540})

    def test_frames(self):
        fr = {u for u, r in self.by.items() if r["frames"]}
        self.assertEqual(fr, {s["uid"] for s in self.scenes} | set(self.r4))      # R1 to R3 and R4, not the known-answer clips
        for u in fr:
            self.assertIn(0.0, self.by[u]["inputs"]["two_ear"])

    def test_list_file_and_refusal(self):
        out = self.d / "out" / "file_list.jsonl"
        M.make_list(self.recs, out)
        rows = [json.loads(l) for l in out.read_text().splitlines()]
        self.assertEqual(len(rows), len(self.recs))
        self.assertTrue(all(not Path(r["wav"]).is_absolute() for r in rows))
        r0 = rows[0]
        self.assertEqual((out.parent / r0["wav"]).resolve(), self.by[r0["uid"]]["wav"].resolve())
        with self.assertRaises(SystemExit):
            M.make_list(self.recs, out)                           # never overwritten
        with self.assertRaises(SystemExit):
            M.make_list(self.recs[:1], self.d / "out2.jsonl", check_files=True)   # wav not there

    def test_bad_input_refused(self):
        bad = [dict(self.scenes[0], uid=common.scene_uid("R2", 10, "train", 0))]      # level says R1, uid says R2
        with self.assertRaises(ValueError):
            M.build_records(bad, [], {}, CFG, "a", "b", "c")
        with self.assertRaises(ValueError):                       # a uid twice (a scene named like a known-answer clip)
            M.build_records(self.scenes[:2] + self.scenes[:1], [], {}, CFG, "a", "b", "c")


if __name__ == "__main__":
    unittest.main()
