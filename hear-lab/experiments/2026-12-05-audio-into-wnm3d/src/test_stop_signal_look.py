import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import stop_signal_look as S


class Look(unittest.TestCase):
    def test_auc(self):
        self.assertEqual(S.auc([0, 0, 1, 1], [1, 2, 3, 4]), 1.0)
        self.assertEqual(S.auc([1, 1, 0, 0], [1, 2, 3, 4]), 0.0)
        self.assertEqual(S.auc([0, 1, 0, 1], [1, 1, 1, 1]), 0.5)
        self.assertIsNone(S.auc([1, 1], [1, 2]))

    def test_folds_keep_a_scene_together(self):
        sc = np.array(["a", "b", "c", "d", "e", "f", "g"] * 3)
        f = S.fold_of(sc)
        self.assertEqual(set(f), set(range(S.FOLDS)))
        for s in set(sc):
            self.assertEqual(len(set(f[sc == s])), 1)

    def test_first_stop_drops_what_follows(self):
        r = [{"ep": e, "ends": s} for e, s in (("a", False), ("a", True), ("a", True), ("b", False), ("b", False))]
        self.assertEqual([x["ends"] for x in S.first_stop(r)], [False, True, False, False])

    def test_would_end(self):
        go = np.tile([0.14, 0.0, 0.0], (8, 1))
        self.assertFalse(S.would_end(go))
        self.assertTrue(S.would_end(go * 0.1))
        go[5] = 0.0005
        self.assertTrue(S.would_end(go))

    def test_zero_block(self):
        same = {"q01": [-1.0, -1.0, -1.0], "q99": [1.0, 1.0, 1.0]}
        wide = {"q01": [-1.0, -1.0, -1.0], "q99": [3.0, 1.0, 1.0]}
        self.assertAlmostEqual(S.zero_block(same, same), 0.0)
        self.assertAlmostEqual(S.zero_block(same, wide), 8 * 1.0 / 4)

    def test_off_route_follows_the_start_heading(self):
        row = {"path_raster_world_x": [5.0, 5.0, 5.0], "path_raster_world_y": [0.0, 1.0, 2.0], "start_facing_heading_degrees": 90.0}
        start = {"eye": [0.0, 0.0, 1.3], "forward": [1.0, 0.0, 0.0]}
        self.assertAlmostEqual(S.off_route([2.0, 0.0, 1.3], start, row), 0.0)
        self.assertAlmostEqual(S.off_route([1.0, 0.7, 1.3], start, row), 0.7)

    def test_one_pass(self):
        log = ("Reset Complete for Episode\n"
               "[RemoteNav] step=0 request_frames=1 action_type=nav_delta chunk_translation=1.000000m chunk_stop=False\n"
               "[RemoteNav] step=2 request_frames=2 action_type=nav_delta chunk_translation=0.010000m chunk_stop=True\n")
        row = {"path_raster_world_x": [0.0, 1.0], "path_raster_world_y": [0.0, 0.0], "start_facing_heading_degrees": 0.0}
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            (run / "launch_1").mkdir()
            (run / "launch_1" / "client.log").write_text(log)
            (run / "rung1_episodes.jsonl").write_text(json.dumps({"id": "a", "stop": "chunk_low_translation"}) + "\n")
            (run / "stope_client_frames.jsonl").write_text("".join(json.dumps(
                {"episode_id": "a", "frame": i, "step_idx": i, "eye": [0.2 * i, 0.0, 1.3], "forward": [1.0, 0.0, 0.0]}) + "\n" for i in range(3)))
            (run / "stope_render_frames.jsonl").write_text("".join(json.dumps(
                {"episode_id": "a", "frame": i, "distance_m": 5.0 - i, "los": False}) + "\n" for i in range(3)))
            r = S.one_pass(run, {"a": row})
        self.assertEqual([x["held_before"] for x in r], [None, True])
        self.assertAlmostEqual(r[1]["driven"], 0.4)
        self.assertEqual((r[1]["dist"], r[1]["last"]), (3.0, True))

    def test_premature_and_padding(self):
        self.assertTrue(S.premature(True, 0.3, 4.0))
        self.assertFalse(S.premature(False, 0.3, 4.0) or S.premature(True, 0.6, 4.0) or S.premature(True, 0.3, 2.0))
        self.assertAlmostEqual(S.padded_share([1]), 1.0)
        self.assertAlmostEqual(S.padded_share([33]), sum(range(1, 33)) / (32 * 33))


if __name__ == "__main__":
    unittest.main()
