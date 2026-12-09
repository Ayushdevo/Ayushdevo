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


    def test_breakdown_groups_by_true_digit_not_predicted_digit(self):
        from digitshift import by_digit

        class Model:
            def predict(self, batch):
                return np.array([0, 0, 1])

        report = by_digit(Model(), np.zeros((3, 8, 8)), np.array([0, 1, 1]))
        self.assertEqual(report["0"]["all_shifts_correct"], 1)
        self.assertEqual(report["1"]["all_shifts_correct"], 1)
        self.assertEqual(report["1"]["originals"], 2)


    def test_compare_sees_gains_and_regressions_even_with_same_totals(self):
        from digitshift import compare_robustness

        class Model:
            def __init__(self, predictions):
                self.predictions = predictions

            def predict(self, batch):
                return np.array(self.predictions)

        report = compare_robustness(Model([0, 9]), Model([9, 1]), np.zeros((2, 8, 8)), np.array([0, 1]))
        self.assertEqual(report["all_shifts"], {"gained": 1, "lost": 1, "unchanged_correct": 0})
        self.assertEqual(report["centered"], report["all_shifts"])
