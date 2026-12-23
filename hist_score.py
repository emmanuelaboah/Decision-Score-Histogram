"""Compatibility interface for scripts using the original hist_score module."""

from pathlib import Path

import numpy as np

from decision_score_histogram import analyze_scores
from decision_score_histogram._analysis import _labels, _vector
from decision_score_histogram._plot import make_figure


def save_plot(fig, path="plots", tight_layout=True, fig_extension="png", resolution=400):
    """Save the current pyplot figure using the original filename convention."""
    import matplotlib.pyplot as plt

    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    if tight_layout:
        plt.tight_layout()
    plt.savefig(directory / f"{fig}.{fig_extension}", format=fig_extension, dpi=resolution)


class AnomalyScoreHist:
    """Adapter for legacy notebooks. New callers can use analyze_scores directly."""

    def __init__(self, decision_scores, ground_truth):
        self.decision_scores = decision_scores
        self.ground_truth = ground_truth

    def check_input_dtype(self, input_data):
        return _vector(input_data, "scores")[:, None]

    def check_gtruth_dtype(self, ground_truth):
        return _labels(ground_truth)[:, None]

    def compute_hist_data(self, dec_score, ground_truth):
        """Return scaled TP, TN, FP and FN columns ready to plot."""
        data = analyze_scores(dec_score, ground_truth)
        return (
            data.true_positives[:, None],
            data.true_negatives[:, None],
            data.false_positives[:, None],
            data.false_negatives[:, None],
        )

    def flip_negative_plot(self, negative_scores_norm):
        """Reflect historical negative min-max values from [-1, 0] onto [0, -1]."""
        return -1.0 - np.asarray(negative_scores_norm)

    def figure(self):
        """Build a figure without opening a window or writing a file."""
        return analyze_scores(self.decision_scores, self.ground_truth).figure()

    def plot_hist(self, fig_name="hist_plot"):
        """Save under plots/ and display through pyplot, as in the original notebooks."""
        import matplotlib.pyplot as plt

        data = analyze_scores(self.decision_scores, self.ground_truth)
        figure = plt.figure(figsize=(9.6, 5.8))
        make_figure(data, bins=20, figure=figure)
        save_plot(fig_name, tight_layout=False)
        plt.show()
