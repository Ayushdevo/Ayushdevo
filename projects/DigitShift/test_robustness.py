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

    def test_confusion_matrices_keep_absent_labels_and_true_by_predicted_orientation(self):
        from digitshift import confusion_by_view

        class Model:
            def predict(self, images):
                return [9, 1]

        report = confusion_by_view(Model(), np.zeros((2, 8, 8)), [0, 1])
        self.assertEqual(report["labels"], list(range(10)))
        for matrix in report["matrices"].values():
            self.assertEqual(np.asarray(matrix).shape, (10, 10))
            self.assertEqual(matrix[0][9], 1)
            self.assertEqual(matrix[1][1], 1)
            self.assertEqual(np.sum(matrix), 2)


    def test_paired_intervals_preserve_correlation_and_class_sizes(self):
        from digitshift import compare_intervals

        class Model:
            def __init__(self, predictions):
                self.predictions = predictions

            def predict(self, batch):
                return np.array(self.predictions)

        x = np.zeros((2, 8, 8))
        y = np.array([0, 1])
        baseline, augmented = Model([0, 9]), Model([0, 1])
        report = compare_intervals(baseline, augmented, x, y)
        self.assertEqual(report["originals"], 2)
        self.assertEqual(report["resamples"], 2000)
        self.assertEqual(report, compare_intervals(baseline, augmented, x, y))
        for metric in report["accuracy_change"].values():
            self.assertEqual(metric, {"estimate": 0.5, "lower_95": 0.5, "upper_95": 0.5})

    def test_paired_intervals_distinguish_one_shift_from_all_shifts(self):
        from digitshift import compare_intervals

        class Model:
            def __init__(self, predictions):
                self.predictions = iter(predictions)

            def predict(self, batch):
                return np.array([next(self.predictions)])

        report = compare_intervals(Model([0, 9, 0, 0, 0]), Model([0, 0, 0, 0, 0]),
                                   np.zeros((1, 8, 8)), np.array([0]))
        estimates = {metric: values["estimate"] for metric, values in report["accuracy_change"].items()}
        self.assertEqual(estimates, {"centered": 0, "mean_shifted": 0.25, "all_shifts": 1})
