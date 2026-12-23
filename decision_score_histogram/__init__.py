"""Inspect where a binary detector makes errors within its score distributions."""

from ._analysis import ScoreDistribution, analyze_scores

__all__ = ["ScoreDistribution", "analyze_scores"]
