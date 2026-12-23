"""Render a distribution without changing global styles or opening a window."""

from numbers import Integral

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

from ._analysis import ScoreDistribution

_INK = "#152E42"
_MUTED = "#475D6F"
_CORRECT = "#087973"
_ERROR = "#C04B21"
_GRID = "#DCE5E9"


def make_figure(data: ScoreDistribution, *, bins: int, figure: Figure | None = None) -> Figure:
    if isinstance(bins, bool) or not isinstance(bins, Integral) or bins < 1:
        raise ValueError("bins must be a positive integer per prediction side")
    fig = figure if figure is not None else Figure(figsize=(9.6, 5.8))
    fig.set_facecolor("white")
    axes = fig.subplots(2, 1, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.96, top=0.745, bottom=0.15, hspace=0.63)
    fig.text(0.09, 0.91, "Decision score distribution", size=19, weight="bold", color=_INK)
    fig.text(0.96, 0.915, "Share within each class", ha="right", size=11, color=_MUTED)
    fig.text(0.09, 0.847, "←  Predicted anomaly", color=_MUTED, size=11)
    fig.text(0.96, 0.847, "Predicted normal  →", ha="right", color=_MUTED, size=11)

    rows = (
        ("Normal", data.false_negatives, data.true_positives, data.false_alarm_rate, "false alarm"),
        ("Anomalous", data.true_negatives, data.false_positives, data.miss_rate, "missed anomaly"),
    )
    for index, (ax, (label, left, right, rate, outcome)) in enumerate(zip(axes, rows, strict=True)):
        total = len(left) + len(right)
        ax.set_facecolor("white")
        ax.set_title(f"{label}   ·   n = {total:,}", loc="left", color=_INK, size=12, weight="bold")
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=_GRID, linewidth=0.75)
        ax.tick_params(length=0, colors=_MUTED, labelsize=10, pad=6)
        if rate is None:
            ax.text(
                0.5,
                0.5,
                "No observations in this class",
                transform=ax.transAxes,
                color=_MUTED,
                ha="center",
                va="center",
                backgroundcolor="white",
            )
            continue

        errors = len(left) if index == 0 else len(right)
        if errors != 1:
            outcome = "false alarms" if index == 0 else "missed anomalies"
        ax.set_title(f"{errors:,} {outcome}   ·   {rate:.1%}", loc="right", color=_ERROR, size=11)
        # Bin the halves separately so even negative-side endpoints at zero
        # stay on the left. Integer counts avoid repeated fractional additions.
        for side, values in enumerate((left, right)):
            counts, edges = np.histogram(values, bins=bins, range=(side - 1, side))
            centers = (edges[1:] + edges[:-1]) / 2
            ax.bar(
                centers,
                counts * (100 / total),
                width=0.89 / bins,
                color=_ERROR if index == side else _CORRECT,
                linewidth=0,
            )
        ax.axvline(0, color=_MUTED, linestyle=(0, (3, 3)), linewidth=1)
    axes[1].set_xlim(-1, 1)
    axes[1].set_xticks([-1, -0.5, 0, 0.5, 1])
    axes[1].set_xlabel(
        "Relative score within each prediction side", color=_MUTED, labelpad=9, fontsize=11
    )
    axes[1].yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=2))
    axes[1].yaxis.set_major_formatter(PercentFormatter(xmax=100))
    return fig
