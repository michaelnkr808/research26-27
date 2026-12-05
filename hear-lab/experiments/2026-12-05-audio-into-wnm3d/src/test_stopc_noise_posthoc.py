"""Test of the post hoc side-change labels. Run from src/: /opt/homebrew/bin/python3.11 -m unittest test_stopc_noise_posthoc"""
import unittest

import stopc_noise_posthoc as ph


class Transitions(unittest.TestCase):
    def test_labels(self):
        self.assertEqual(ph.transition(1, 1), "same_side")
        self.assertEqual(ph.transition(0, 0), "no_cue_both")
        self.assertEqual(ph.transition(1, -1), "side_to_other_side")
        self.assertEqual(ph.transition(-1, 0), "side_to_no_cue")
        self.assertEqual(ph.transition(0, 1), "no_cue_to_side")


if __name__ == "__main__":
    unittest.main()
