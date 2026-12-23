"""Numerical invariants of the two independent decision scales."""

import unittest

import numpy as np

from decision_score_histogram import analyze_scores


class DecisionTests(unittest.TestCase):
    def test_rates_have_distinct_denominators(self):
        result = analyze_scores([3, 2, -1, 0, -2], [1, 1, 1, -1, -1])
        self.assertEqual((result.n_normal, result.n_anomalous), (3, 2))
        self.assertAlmostEqual(result.false_alarm_rate, 1 / 3)
        self.assertEqual(result.miss_rate, 0.5)

    def test_threshold_ties_predict_normal_in_both_directions(self):
        for direction in (True, False):
            with self.subTest(higher_is_normal=direction):
                result = analyze_scores(
                    [0.25, 0.25], [1, -1], threshold=0.25, higher_is_normal=direction
                )
                np.testing.assert_array_equal(result.true_positives, [0])
                np.testing.assert_array_equal(result.false_positives, [0])
                self.assertEqual(result.false_alarm_rate, 0)
                self.assertEqual(result.miss_rate, 1)

    def test_higher_anomaly_scores_with_nonzero_threshold(self):
        result = analyze_scores(
            [2, 5, 8, 11, 14, 17], [1, 1, -1, 1, -1, -1], threshold=8, higher_is_normal=False
        )
        np.testing.assert_array_equal(result.true_positives, [1, 0.5])
        np.testing.assert_array_equal(result.false_positives, [0])
        np.testing.assert_array_equal(result.false_negatives, [0])
        np.testing.assert_array_equal(result.true_negatives, [-0.5, -1])

    def test_constant_sides_preserve_decisions(self):
        result = analyze_scores([-2, -2, 2, 2], [1, -1, 1, -1])
        np.testing.assert_array_equal(result.true_negatives, [-1])
        np.testing.assert_array_equal(result.false_negatives, [-1])
        np.testing.assert_array_equal(result.true_positives, [1])
        np.testing.assert_array_equal(result.false_positives, [1])

    def test_missing_class_has_no_rate(self):
        normal = analyze_scores([1, -1], [1, 1])
        self.assertIsNone(normal.miss_rate)
        anomaly = analyze_scores([1, -1], [-1, -1])
        self.assertIsNone(anomaly.false_alarm_rate)

    def test_order_and_input_ownership(self):
        scores = np.array([[3.0], [1.0], [-1.0], [2.0]])
        scores.setflags(write=False)
        result = analyze_scores(scores, [[1], [1], [-1], [1]])
        np.testing.assert_array_equal(result.true_positives, [1, 0, 0.5])
        self.assertFalse(np.shares_memory(result.true_positives, scores))
        self.assertFalse(result.true_positives.flags.writeable)

    def test_extreme_finite_range_does_not_overflow(self):
        limit = np.finfo(float).max
        with np.errstate(over="raise", invalid="raise"):
            result = analyze_scores([-limit, 0, limit], [1, 1, 1], threshold=-limit)
        np.testing.assert_allclose(result.true_positives, [0, 0.5, 1])

    def test_reference_counts_across_many_thresholds(self):
        rng = np.random.default_rng(135)
        scores = rng.integers(-5, 6, size=501)
        labels = rng.choice([-1, 1], size=len(scores))
        for threshold in range(-6, 7):
            for direction in (True, False):
                result = analyze_scores(
                    scores, labels, threshold=threshold, higher_is_normal=direction
                )
                predicted = scores >= threshold if direction else scores <= threshold
                for group, sign, normal in (
                    (result.true_positives, 1, True),
                    (result.true_negatives, -1, False),
                    (result.false_positives, -1, True),
                    (result.false_negatives, 1, False),
                ):
                    self.assertEqual(
                        group.size, np.count_nonzero((labels == sign) & (predicted == normal))
                    )
                    low, high = (0, 1) if normal else (-1, 0)
                    self.assertTrue(np.all((low <= group) & (group <= high)))

    def test_invalid_data(self):
        for data in (
            np.ma.array([1], mask=[True]),
            [None],
            [1j],
            [False],
            ["1"],
            [[1, 1]],
            [[[1]]],
            1,
            [np.inf],
            [np.nan],
            [],
        ):
            with self.subTest(data=data):
                with self.assertRaises(ValueError):
                    analyze_scores(data, [1])
                with self.assertRaises(ValueError):
                    analyze_scores([1], data)

    def test_integer_rounding_must_not_flip_decisions(self):
        for value in (2**53 + 1, -(2**53 + 1), np.uint64(2**63)):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "float64"):
                    analyze_scores([value], [1])
                with self.assertRaisesRegex(ValueError, "threshold"):
                    analyze_scores([1], [1], threshold=value)
        with self.assertRaisesRegex(ValueError, "threshold"):
            analyze_scores([1], [1], threshold=10**400)

    def test_mixed_integer_and_float_cannot_round_into_a_tie(self):
        for scores in ([-(2**53 + 1), 0.0], [[0.0], [2**53 + 1]], (0.0, np.uint64(2**63))):
            with self.subTest(scores=scores), self.assertRaisesRegex(ValueError, "float64"):
                analyze_scores(scores, [1, 1], threshold=-(2**53))
        self.assertEqual(analyze_scores([2**53, -1.0], [1, 1]).false_alarm_rate, 0.5)

    def test_invalid_options(self):
        for threshold in (np.nan, np.inf, "0", False, None):
            with self.subTest(threshold=threshold), self.assertRaisesRegex(ValueError, "threshold"):
                analyze_scores([1], [1], threshold=threshold)
        with self.assertRaisesRegex(TypeError, "higher_is_normal"):
            analyze_scores([1], [1], higher_is_normal="no")


class SyntheticExampleTests(unittest.TestCase):
    def test_published_example_counts(self):
        rng = np.random.default_rng(42)
        scores = np.r_[rng.normal(0.42, 0.26, 900), rng.normal(-0.28, 0.32, 100)]
        labels = np.repeat([1, -1], [900, 100])
        for cutoff, alarms, misses in ((-0.2, 8, 47), (0.0, 52, 20), (0.2, 196, 7)):
            with self.subTest(cutoff=cutoff):
                result = analyze_scores(scores, labels, threshold=cutoff)
                self.assertEqual(result.false_negatives.size, alarms)
                self.assertEqual(result.false_positives.size, misses)
