"""Rebuild the README illustration from synthetic scores, with no external data."""

from pathlib import Path

import numpy as np

from decision_score_histogram import ScoreDistribution, analyze_scores


def example() -> ScoreDistribution:
    rng = np.random.default_rng(42)
    scores = np.r_[rng.normal(0.42, 0.26, 900), rng.normal(-0.28, 0.32, 100)]
    labels = np.repeat([1, -1], [900, 100])
    return analyze_scores(scores, labels)


if __name__ == "__main__":
    output = Path(__file__).resolve().parent / "images" / "example.png"
    example().figure().savefig(output, dpi=160)
