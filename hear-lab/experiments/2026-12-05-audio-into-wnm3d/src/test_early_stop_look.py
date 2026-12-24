import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import early_stop_look as E
import teacher_turns as TT


class Look(unittest.TestCase):
    def test_straight_route_ends_are_counted(self):
        path = np.column_stack([np.arange(20) * 0.2, np.zeros(20)])
        r = E.teacher({"a": TT.build_extrinsics(path, 0.0)})
        self.assertEqual((r["starts"], r["first_block_short"], r["first_block_runs_past_the_end"]), (20, 1, 8))
        self.assertAlmostEqual(r["route_m"]["median"], 3.8, places=3)

    def test_bins_cover_every_step_once(self):
        b = E.by_bin(range(100), [t % 10 == 0 for t in range(100)])
        self.assertEqual(sum(v["n"] for v in b.values()), 100)
        self.assertEqual(sum(v["count"] for v in b.values()), 10)

    def test_spearman(self):
        self.assertEqual(E.spearman([1, 2, 3, 4], [10, 20, 30, 45]), 1.0)
        self.assertEqual(E.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
        self.assertAlmostEqual(E.spearman([1, 1, 2, 3], [1, 2, 3, 4]), 0.949, places=3)
        self.assertIsNone(E.spearman([1, 1, 1], [1, 2, 3]))

    def test_rollouts(self):
        log = ("Reset Complete for Episode\n"
               "[RemoteNav] step=0 request_frames=1 action_type=nav_delta chunk_translation=1.100000m chunk_stop=False\n"
               "[RemoteNav] step=8 request_frames=8 action_type=nav_delta chunk_translation=0.010000m chunk_stop=True\n"
               "Reset Complete for Episode\n"
               "[RemoteNav] step=0 request_frames=1 action_type=nav_delta chunk_translation=1.200000m chunk_stop=False\n")
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            (run / "launch_1").mkdir()
            (run / "launch_1" / "client.log").write_text(log)
            eps = [{"id": "a", "stop": "chunk_low_translation", "success": 0.0, "path_length": 1.1, "distance_to_goal": 5.0},
                   {"id": "b", "stop": "environment_done", "success": 1.0, "path_length": 4.0, "distance_to_goal": 0.5}]
            fr = [{"episode_id": e, "frame": f, "distance_m": m, "los": f == 1}
                  for e, f, m in (("a", 1, 4.0), ("a", 0, 5.0), ("b", 0, 4.0))]
            (run / "rung1_episodes.jsonl").write_text("".join(json.dumps(x) + "\n" for x in eps))
            eye = {"a": [0.0, 0.2, 0.2], "b": [0.0, 1.2]}
            (run / "stope_client_frames.jsonl").write_text("".join(
                json.dumps({"episode_id": e, "frame": i, "step_idx": 4 * i, "eye": [x, 0.0, 1.3]}) + "\n"
                for e, v in eye.items() for i, x in enumerate(v)))
            (run / "stope_render_frames.jsonl").write_text("".join(json.dumps(x) + "\n" for x in fr))
            rep, per = E.rollouts(run, {"a": 5.5, "b": 4.0})
        self.assertEqual((rep["own_stops"], rep["successes"], rep["own_stop_source_in_sight"]), (1, 1, 1))
        self.assertEqual((rep["executed_blocks"], rep["executed_blocks_moved_less_than_half"]), (2, 1))
        self.assertEqual((rep["own_stops_with_such_a_block_before"], rep["own_stops_with_such_a_block_last"]), (1, 1))
        self.assertEqual(rep["own_stop_asked_m"]["median"], 1.1)
        self.assertEqual(rep["own_stop_route_share"]["median"], 0.2)
        self.assertEqual(rep["chunks_by_query"]["1"]["short"], 1)
        self.assertNotIn('"a"', json.dumps(rep))
        self.assertEqual(per["a"]["end_straight"], 4.0)


if __name__ == "__main__":
    unittest.main()
