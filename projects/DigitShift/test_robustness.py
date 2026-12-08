import unittest

import numpy as np

from digitshift import paired_robustness


class RobustnessTests(unittest.TestCase):
    def test_counts_use_originals_instead_of_pooled_views(self):
        class ScriptedModel:
            predictions = iter(([0, 1, 2], [0, 1, 2], [0, 9, 2], [0, 1, 2], [0, 1, 2]))

            def predict(self, batch):
                return np.array(next(self.predictions))

        report = paired_robustness(ScriptedModel(), np.zeros((3, 8, 8)), np.array([0, 1, 9]))
        self.assertEqual(report, {
            "originals": 3,
            "clean_correct": 2,
            "all_shifts_correct": 1,
            "clean_and_all_shifts_correct": 1,
            "clean_correct_lost_on_a_shift": 1,
        })
