import unittest

import numpy as np

import closedloop_decode_check as C

A = {"q01": [-0.4, -0.6, -0.9], "q99": [0.6, 0.6, 0.8]}
B = {"q01": [-0.7, -0.9, -1.1], "q99": [1.5, 0.9, 1.3]}


class Decode(unittest.TestCase):
    def test_round_trip_same_stats(self):
        d = np.array([[0.14, -0.01, 0.02], [0.0, 0.0, 0.0]])
        np.testing.assert_allclose(C.redecode(d, A, A), d, atol=1e-12)

    def test_formula_endpoints(self):
        np.testing.assert_allclose(C.decode([-1, -1, -1], A), np.array(A["q01"]) / 4.0)
        np.testing.assert_allclose(C.decode([1, 1, 1], A), np.array(A["q99"]) / 4.0)

    def test_wider_stats_inflate_steps(self):
        out = C.redecode(np.array([0.14, 0.0, 0.0]), A, B)
        self.assertGreater(out[0], 0.14)


if __name__ == "__main__":
    unittest.main()
