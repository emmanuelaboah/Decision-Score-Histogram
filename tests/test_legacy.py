import unittest

import matplotlib.pyplot as plt
import numpy as np

from hist_score import AnomalyScoreHist


class HistogramTests(unittest.TestCase):
    def setUp(self):
        self.hist = AnomalyScoreHist([0], [1])

    def test_supplied_arguments_and_threshold(self):
        groups = self.hist.compute_hist_data([0, -4, 2, -1], [1, -1, -1, 1])
        self.assertEqual([g.item() for g in groups], [0, -1, 1, 0])

    def test_scale_each_side_independently(self):
        groups = self.hist.compute_hist_data([-9, -5, -1, 0, 1, 2], [-1, -1, -1, 1, 1, 1])
        np.testing.assert_allclose(groups[0].ravel(), [0, 0.5, 1])
        np.testing.assert_allclose(groups[1].ravel(), [-1, -0.5, 0])

    def test_binary_and_constant_scores(self):
        for scores in ([1, -1], [0, 0], [-2, -2], [2, 2]):
            groups = self.hist.compute_hist_data(scores, [1, -1])
            self.assertEqual(sum(map(len, groups)), 2)
            self.assertTrue(all(np.isfinite(g).all() for g in groups))

    def test_class_weights_and_empty_class(self):
        for labels in ([1, 1, 1], [-1, 1, -1], [-1, -1, -1]):
            fig = AnomalyScoreHist([[-2], [0], [1]], labels).figure()
            self.addCleanup(plt.close, fig)
            for ax, label in zip(fig.axes, (1, -1), strict=True):
                mass = sum(bar.get_height() for bar in ax.patches)
                self.assertAlmostEqual(mass, 100 if label in labels else 0)

    def test_invalid_inputs(self):
        for scores, labels in (
            ([], []),
            ([1], [0]),
            ([1, 2], [1]),
            ([[1, 2]], [1, 1]),
            ([np.nan], [1]),
            ([np.inf], [1]),
            ([1], [True]),
        ):
            with self.subTest(scores=scores, labels=labels), self.assertRaises(ValueError):
                self.hist.compute_hist_data(scores, labels)
