import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

import evalfs1_read as R


def _write(p: Path, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _fake_run(root: Path, plan: dict):
    ids = list(plan)
    root.mkdir(parents=True, exist_ok=True)
    (root / "ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    for c in R.CONDS:
        T = root / c / "runs" / "T"
        eps, frames, render, queries = [], [], [], []
        for e, spec in plan.items():
            lat, succ, turn = spec["lat"], spec["success"][c], spec["turn"][c]
            eps.append({"id": e, "success": float(succ), "spl": 0.5 * succ, "oracle_success": float(succ),
                        "distance_to_goal": 1.0, "path_length": 2.0})
            for f in range(10):
                a = math.radians(turn * min(f, 8) / 8.0)
                frames.append({"episode_id": e, "frame": f, "forward": [math.cos(a), math.sin(a), 0.0]})
            render.append({"episode_id": e, "frame": 0, "lateral_deg": lat, "los": False})
            queries.append({"episode_id": e, "query_index": 0, "frame_index": 0, "condition": c})
            queries.append({"episode_id": e, "query_index": 1, "frame_index": 8, "condition": c})
        _write(T / "rung1_episodes.jsonl", eps)
        _write(T / "stope_client_frames.jsonl", frames)
        _write(T / "stope_render_frames.jsonl", render)
        _write(T / "stope_client_queries.jsonl", queries)


class TestParts(unittest.TestCase):
    def test_mcnemar_matches_plan(self):
        self.assertAlmostEqual(R.mcnemar_exact(34, 19), 0.0534, places=3)
        self.assertEqual(R.mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(R.mcnemar_exact(5, 5), 1.0)

    def test_wilson_half_width_at_279(self):
        w = R.wilson(140, 279)
        self.assertAlmostEqual((w["hi"] - w["lo"]) / 2 * 100, 5.83, places=2)

    def test_net_yaw_wraps(self):
        self.assertAlmostEqual(R.net_yaw([170.0, -170.0], 0, 1), 20.0)
        self.assertAlmostEqual(R.net_yaw([-170.0, 170.0], 0, 1), -20.0)

    def test_scene_boot_matches_a_loop(self):
        d = [1, 0, -1, 1, 0, 0, 1]
        sc = ["a", "a", "b", "c", "c", "d", "e"]
        got = R.scene_boot(d, sc)
        uniq = sorted(set(sc))
        counts = np.random.default_rng(R.SEED).multinomial(len(uniq), [1 / len(uniq)] * len(uniq), size=R.RESAMPLES)
        vals = []
        for row in counts:
            num = sum(k * sum(x for x, s in zip(d, sc) if s == u) for k, u in zip(row, uniq))
            den = sum(k * sum(1 for s in sc if s == u) for k, u in zip(row, uniq))
            if den:
                vals.append(num / den)
        lo, hi = np.quantile(vals, [0.025, 0.975])
        self.assertAlmostEqual(got["lo"], lo)
        self.assertAlmostEqual(got["hi"], hi)
        self.assertAlmostEqual(got["mean"], sum(d) / len(d))


class TestEndToEnd(unittest.TestCase):
    def test_toward_and_eligibility(self):
        plan = {
            "0001_000001_1": {"lat": 40.0, "turn": {"intact": 30.0, "swapped": -30.0, "off": 10.0},
                              "success": {"intact": 1, "swapped": 0, "off": 0}},
            "0001_000001_2": {"lat": -40.0, "turn": {"intact": -20.0, "swapped": -20.0, "off": 20.0},
                              "success": {"intact": 1, "swapped": 1, "off": 0}},
            "0002_000002_1": {"lat": 10.0, "turn": {"intact": 30.0, "swapped": -30.0, "off": 0.0},
                              "success": {"intact": 0, "swapped": 1, "off": 0}},
        }
        with tempfile.TemporaryDirectory() as t:
            root = Path(t) / "run"
            _fake_run(root, plan)
            R.main([str(root), str(Path(t) / "out.json")])
            res = json.loads((Path(t) / "out.json").read_text())
        m1 = res["m1"]
        self.assertEqual(m1["n"], 2)
        self.assertEqual(m1["intact"]["toward"], 2)
        self.assertEqual(m1["swapped"]["toward"], 1)
        self.assertEqual(m1["off"]["toward"], 1)
        sw = res["m2"]["intact_vs_swapped"]
        self.assertEqual((sw["intact_only"], sw["other_only"], sw["net"]), (1, 1, 0))
        off = res["m2"]["intact_vs_off"]
        self.assertEqual((off["intact_only"], off["other_only"]), (2, 0))
        self.assertEqual(res["first_block_end_frames"]["intact"], {"8": 3})
        self.assertEqual(res["dropped_rule_b"], [])


if __name__ == "__main__":
    unittest.main()
