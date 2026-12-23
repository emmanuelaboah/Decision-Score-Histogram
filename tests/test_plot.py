import io
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import matplotlib.pyplot as plt

from decision_score_histogram import analyze_scores
from hist_score import AnomalyScoreHist


class FigureTests(unittest.TestCase):
    def test_zero_endpoints_stay_on_original_side(self):
        result = analyze_scores([-2, -1, 0, 2], [-1, 1, -1, 1])
        figure = result.figure(bins=2)
        upper, lower = figure.axes
        self.assertEqual([b.get_height() for b in upper.patches], [0, 50, 0, 50])
        self.assertEqual([b.get_height() for b in lower.patches], [50, 0, 50, 0])

    def test_absent_class_has_no_bars(self):
        figure = analyze_scores([-2, -1, 0, 2], [1, 1, 1, 1]).figure(bins=1)
        self.assertEqual(len(figure.axes[0].patches), 2)
        self.assertEqual(len(figure.axes[1].patches), 0)
        self.assertIn("No observations", figure.axes[1].texts[0].get_text())

    def test_invalid_bin_count(self):
        data = analyze_scores([0], [1])
        for bins in (0, -1, True, 1.5):
            with self.subTest(bins=bins), self.assertRaisesRegex(ValueError, "bins"):
                data.figure(bins=bins)

    def test_export_does_not_capture_pyplot_state(self):
        original = plt.figure()
        self.addCleanup(plt.close, original)
        fig = analyze_scores([-2, 1], [-1, 1]).figure()
        for fmt, signature in (("png", b"\x89PNG"), ("svg", b"<?xml"), ("pdf", b"%PDF")):
            buf = io.BytesIO()
            fig.savefig(buf, format=fmt)
            self.assertTrue(buf.getvalue().startswith(signature))
        self.assertIs(plt.gcf(), original)

    def test_original_save_and_show(self):
        hist = AnomalyScoreHist([1, 0, -1], [1, -1, -1])
        with TemporaryDirectory() as directory, patch.object(plt, "show") as show, chdir(directory):
            hist.plot_hist("legacy")
            self.addCleanup(plt.close, plt.gcf())
            self.assertTrue(Path("plots/legacy.png").is_file())
            show.assert_called_once_with()
