import unittest

import numpy as np

import near_silent_read as N


class TestNearSilent(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        z = np.zeros((10, 4), np.float32)
        self.tokens = {"a": np.stack([z, z, rng.normal(size=(10, 4)).astype(np.float32)]),
                       "b": np.stack([rng.normal(size=(10, 4)).astype(np.float32), z])}
        self.dead = N.constant_windows(self.tokens)

    def test_the_repeated_array_is_the_constant_one(self):
        self.assertEqual([k for k, v in self.dead.items() if v], [("a", 0), ("a", 1), ("b", 1)])
        with self.assertRaises(ValueError):
            N.constant_windows({"a": self.tokens["b"]})

    def test_shares_and_level_table(self):
        los = {("a", 0): False, ("a", 1): False, ("a", 2): True, ("b", 0): False, ("b", 1): False}
        s = N.share(self.dead, self.dead, los)
        self.assertEqual((s["windows"], s["constant"], s["out_of_sight"], s["share_out_of_sight"]), (5, 3, 4, 0.75))
        rows = [{"episode_id": e, "k": k, "los": los[e, k], "level_dbfs": -125.0 if self.dead[e, k] else -30.0,
                 "true_side": 1, "cue_side": 1 if self.dead[e, k] else -1} for e, k in self.dead]
        t = {r["from_dbfs"]: r for r in N.level_table(rows, -13.0, self.dead)}
        self.assertEqual((t[-200]["windows"], t[-200]["constant"], t[-200]["cue_right"]), (3, 3, 1.0))
        self.assertEqual((t[-50]["windows"], t[-50]["constant"], t[-50]["cue_wrong"]), (2, 0, 1.0))

    def test_split_accuracy_and_difference(self):
        keys = [(str(i), 0) for i in range(64)]
        dead = {k: i < 32 for i, k in enumerate(keys)}
        level = {k: -140.0 if dead[k] else -30.0 for k in keys}
        scene = {k: str(i % 8) for i, k in enumerate(keys)}
        az = np.array([30.0 if (i // 8) % 2 else -30.0 for i in range(64)])
        good = np.stack([np.where([dead[k] for k in keys], az, 30.0)] * 3)
        flat = np.full((3, 64), 30.0)
        s = N.split_accuracy(keys, az, good, scene, dead, level)
        self.assertEqual((s["constant"]["balanced"]["mean"], s["live"]["balanced"]["mean"], s["all"]["balanced"]["mean"]), (1.0, 0.5, 0.75))
        d = N.split_difference(keys, az, good, flat, scene, dead, level)
        self.assertEqual((d["constant"]["mean"], d["live"]["mean"], d["live"]["hi"]), (0.5, 0.0, 0.0))

    def test_gate_is_split_by_the_step(self):
        rows = []
        for i in range(12):
            for c, v in (("intact", 0.0), ("swapped", 0.1 if i < 6 else 0.0), ("off", 0.0), ("feats_zeroed", 0.0), ("t1_zeroed", 0.0)):
                rows.append({"episode": f"000{i % 6}_1_{i}", "index": i, "step": 3, "set": "decision", "condition": c,
                             "loss": v, "action_loss": v, "dynamics_loss": 0.0})
        g = N.split_gate(rows, {(r["episode"], 3): int(r["index"]) < 6 for r in rows})
        self.assertEqual((g["constant"]["step"], g["live"]["step"], g["constant"]["n"]), (5, 1, 6))

    def test_a_near_silent_window_is_all_floor_and_a_loud_one_is_not(self):
        t = np.arange(int(N.WINDOW_S * N.SR)) / N.SR
        x = np.stack([np.sin(2 * np.pi * 1000 * t)] * 2)
        self.assertEqual(float((N.mel_power(x * 1e-7, -13.4) <= N.FLOOR).mean()), 1.0)
        noise = np.random.default_rng(0).normal(size=x.shape)
        self.assertLess(float((N.mel_power(noise * 0.01, -13.4) <= N.FLOOR).mean()), 0.01)


if __name__ == "__main__":
    unittest.main()
