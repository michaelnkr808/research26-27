"""Tests of cue_table.py on made-up two-ear signals with a known level and time difference."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import _paths  # noqa: F401
import cue_table as C

SR = 44100


def noise(n, seed):
    return np.random.default_rng(seed).standard_normal(n)


def two_ear(d_samples: int, gain_db: float, n=SR * 2, seed=0):
    """Left ear earlier by d_samples (d < 0: later) and louder by gain_db: right = left delayed and scaled."""
    s = noise(n + 200, seed)
    L = s[100:100 + n]
    R = s[100 - d_samples:100 - d_samples + n] * 10 ** (-gain_db / 20)
    return np.stack([L, R], axis=1)


class Cues(unittest.TestCase):
    def test_left_leads_and_louder(self):
        c = C.cues(two_ear(20, 6.0), SR)
        for k in C.ILD_BANDS:
            self.assertAlmostEqual(c[f"ild_db_{k}"], 6.0, delta=0.3, msg=k)
        for k in ("itd_ms_low", "itd_ms_low_phat", "itd_ms_high_phat"):
            self.assertAlmostEqual(c[k], 20 / SR * 1e3, delta=1.01 / SR * 1e3, msg=k)

    def test_right_leads_and_louder(self):
        c = C.cues(two_ear(-15, -4.0), SR)
        self.assertAlmostEqual(c["ild_db_all"], -4.0, delta=0.3)
        for k in ("itd_ms_low", "itd_ms_low_phat", "itd_ms_high_phat"):
            self.assertAlmostEqual(c[k], -15 / SR * 1e3, delta=1.01 / SR * 1e3, msg=k)

    def test_same_sound_both_ears(self):
        s = noise(SR, 1)
        c = C.cues(np.stack([s, s], axis=1), SR)
        self.assertAlmostEqual(c["ild_db_all"], 0.0, places=6)
        self.assertEqual(c["itd_ms_low"], 0.0)
        for k in C.R0_BANDS:
            self.assertAlmostEqual(c[f"r0_{k}"], 1.0, places=6)

    def test_independent_ears(self):
        c = C.cues(np.stack([noise(SR * 2, 2), noise(SR * 2, 3)], axis=1), SR)
        for k in C.R0_BANDS:
            self.assertLess(abs(c[f"r0_{k}"]), 0.1, msg=k)

    def test_lag_limit(self):
        """A delay past +-1.2 ms is not found: the peak stays inside the window."""
        c = C.cues(two_ear(80, 0.0), SR)
        for k in ("itd_ms_low", "itd_ms_low_phat", "itd_ms_high_phat"):
            self.assertLessEqual(abs(c[k]), round(C.MAX_LAG_S * SR) / SR * 1e3 + 1e-9, msg=k)
            self.assertNotAlmostEqual(c[k], 80 / SR * 1e3, delta=0.05, msg=k)

    def test_refuses_one_channel(self):
        with self.assertRaises(ValueError):
            C.cues(noise(SR, 4)[:, None], SR)


class Cli(unittest.TestCase):
    def make_run(self, td: Path):
        from scipy.io import wavfile
        (td / "audio").mkdir()
        (td / "ground_truth").mkdir()
        scenes = []
        for uid, az, d, g in (("R1-10-test_a-0000", 60.0, 20, 6.0), ("R1-30-train-0001", -90.0, -25, -8.0),
                              ("R2-10-train-0000", 0.0, 0, 0.0)):
            lvl, length, st, _ = uid.split("-")
            scenes.append({"uid": uid, "level": lvl, "length_s": float(length), "set": st})
            nsrc = 1 if lvl == "R1" else 2
            gt = {"uid": uid, "length_s": float(length), "set": st, "room": "ROOM",
                  "sources": [{"class": "dog", "azimuth_deg": az, "distance_m": 2.0}] * nsrc}
            (td / "ground_truth" / f"{uid}.json").write_text(json.dumps(gt))
            wavfile.write(str(td / "audio" / f"{uid}.wav"), SR, two_ear(d, g, n=SR).astype(np.float32))
        (td / "scenes.jsonl").write_text("".join(json.dumps(s) + "\n" for s in scenes))

    def test_table_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as t:
            td = Path(t)
            self.make_run(td)
            self.assertEqual(C.main(["--run", str(td)]), 0)
            with open(td / "cues" / "r1_cues.csv", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual([r["uid"] for r in rows], ["R1-10-test_a-0000", "R1-30-train-0001"])
            self.assertEqual(list(rows[0].keys()), C.COLUMNS)
            self.assertGreater(float(rows[0]["ild_db_all"]), 5.0)
            self.assertGreater(float(rows[0]["itd_ms_low"]), 0.0)
            self.assertLess(float(rows[1]["ild_db_all"]), -7.0)
            self.assertLess(float(rows[1]["itd_ms_low_phat"]), 0.0)
            self.assertEqual(float(rows[1]["azimuth_deg"]), -90.0)
            with self.assertRaises(SystemExit):
                C.main(["--run", str(td)])

    def test_missing_render_stops(self):
        with tempfile.TemporaryDirectory() as t:
            td = Path(t)
            self.make_run(td)
            (td / "audio" / "R1-30-train-0001.wav").unlink()
            with self.assertRaises(SystemExit):
                C.main(["--run", str(td)])
            self.assertFalse((td / "cues" / "r1_cues.csv").exists())


if __name__ == "__main__":
    unittest.main()
