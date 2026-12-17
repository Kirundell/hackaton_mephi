import unittest

import numpy as np

from evaluation.direction import metrics, temporal_metrics


class EvaluationTests(unittest.TestCase):
    def test_per_class_metrics(self):
        result = metrics(np.array([-1, 0, 0, 1]), np.array([-1, 0, 1, 1]))
        self.assertEqual(result["precision"], [1, 1, 0.5])
        self.assertEqual(result["recall"], [1, 0.5, 1])
        self.assertAlmostEqual(result["macro_f1"], 7 / 9)

    def test_first_correct_switch_and_gap(self):
        # Вторая серия начинается с разрыва. Повторный вход в рост ложный.
        truth = np.array([0, 1, 1, 1, 1, 0, -1, -1, 0])
        predicted = np.array([0, 0, 1, 0, 1, 1, -1, -1, 0])
        boundary = np.array([True, False, False, False, False, False, True, False, False])
        result = temporal_metrics(truth, predicted, boundary)
        self.assertEqual(result["true_changes"], 3)
        self.assertEqual(result["matched"], 2)
        self.assertEqual(result["missed"], 1)
        self.assertEqual(result["false_switches"], 2)
        self.assertAlmostEqual(result["false_per_1000_pairs"], 2000 / 7)
        self.assertEqual(result["delay_mean_minutes"], 0.5)
        self.assertEqual(result["duration_minutes"]["1"]["mean"], 1.5)

    def test_no_switches_does_not_imply_zero_delay(self):
        y = np.array([-1, 0, 1])
        result = temporal_metrics(y, np.zeros_like(y), np.array([True, False, False]))
        self.assertIsNone(result["delay_mean_minutes"])
        self.assertEqual(result["missed"], 2)
        self.assertEqual(result["false_switches"], 0)
