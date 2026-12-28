import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

import side_gate_beside as B
import stopa_common as C


def walk(e, azimuths):
    return [{"episode_id": e, "k": k, "azimuth_deg": a} for k, a in enumerate(azimuths)]


class BesideTheGate(unittest.TestCase):
    def test_behind_counts_only_after_the_source_was_in_view(self):
        self.assertEqual(B.past([120, 91, 43, 60, -90, -91, 10]), [False, False, False, False, False, True, False])

    def test_a_step_is_dropped_when_its_label_reaches_past_the_source(self):
        windows = walk("a_1_1", [100] + [0] * 33 + [100]) + walk("b_1_1", [100] * 5)
        steps = [{"episode": e, "scene": e[:3], "step": k, "part": "beside"} for e, ks in (("a_1_1", (0, 1, 2)), ("b_1_1", (0, 4))) for k in ks]
        self.assertEqual([(s["episode"], s["step"]) for s in B.not_past(steps, windows)], [("a_1_1", 0), ("a_1_1", 1), ("b_1_1", 0), ("b_1_1", 4)])

    def test_missing_windows_are_refused(self):
        with self.assertRaises(SystemExit):
            B.not_past([{"episode": "a_1_1", "step": 0}], walk("a_1_1", [0, 0])[1:])

    def test_the_reading_takes_only_the_fixed_list(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        listed = [{"set": "development", "episode": f"s_{i}_1", "scene": f"s_{i}", "step": 0, "part": "beside"} for i in range(6)]
        rows = [{"set": "development", "episode": e, "index": i, "step": 0, "condition": c, "action_loss": 1.0 + v * (c == "swapped"), "dynamics_loss": 1.0}
                for i, (e, v) in enumerate([(s["episode"], 0.5) for s in listed] + [("s_9_1", 100.0)]) for c in ("intact", "swapped")]
        cfg = {"plan_confirmed": "2026-12-26", "targeted": {"bootstrap": {"resamples": 100, "seed": 1, "level": 0.95}}}
        put = lambda name, r: (d / name).write_text("".join(json.dumps(x) + "\n" for x in r), encoding="utf-8")
        put("listed.jsonl", listed)
        put("losses.jsonl", rows)
        cfg["beside_the_gate"] = {"steps_sha256": C.sha256_file(d / "listed.jsonl")}
        (d / "c.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        go = lambda losses, name: B.main(["read", "--losses", str(d / losses), "--listed", str(d / "listed.jsonl"), "--config", str(d / "c.yaml"), "--out", str(d / name)])
        with contextlib.redirect_stdout(io.StringIO()):
            go("losses.jsonl", "o.json")
        got = json.loads((d / "o.json").read_text(encoding="utf-8"))["intact_minus_swapped"]
        self.assertTrue(np.isclose(got["mean"], -0.5))
        self.assertEqual((got["n_samples"], got["n_scenes"]), (6, 6))
        put("few.jsonl", rows[2:])
        with self.assertRaises(SystemExit):
            go("few.jsonl", "p.json")
        put("listed.jsonl", listed[1:])
        with self.assertRaises(SystemExit):
            go("losses.jsonl", "q.json")


if __name__ == "__main__":
    unittest.main()
