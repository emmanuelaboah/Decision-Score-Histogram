"""Group and scale scores independently of the plotting backend."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

_MAX_EXACT_INTEGER = 2**53

if TYPE_CHECKING:
    from matplotlib.figure import Figure


@dataclass(frozen=True, slots=True, eq=False)
class ScoreDistribution:
    """One-dimensional scaled scores, in input order within each outcome.

    The positive class is normal. Rates are fractions in [0, 1] or None when
    the corresponding ground-truth class is absent.
    """

    true_positives: NDArray[np.float64]
    true_negatives: NDArray[np.float64]
    false_positives: NDArray[np.float64]
    false_negatives: NDArray[np.float64]

    @property
    def n_normal(self) -> int:
        """Number of actual normal observations."""
        return self.true_positives.size + self.false_negatives.size

    @property
    def n_anomalous(self) -> int:
        """Number of actual anomalous observations."""
        return self.true_negatives.size + self.false_positives.size

    @property
    def false_alarm_rate(self) -> float | None:
        """Fraction of normal observations flagged as anomalies."""
        return self.false_negatives.size / self.n_normal if self.n_normal else None

    @property
    def miss_rate(self) -> float | None:
        """Fraction of anomalies classified as normal."""
        return self.false_positives.size / self.n_anomalous if self.n_anomalous else None

    def figure(self, *, bins: int = 20) -> "Figure":
        """Return a standalone Matplotlib figure with this many bins per side."""
        from ._plot import make_figure

        return make_figure(self, bins=bins)


def _vector(values: ArrayLike, name: str) -> NDArray[np.float64]:
    if np.ma.is_masked(values):
        raise ValueError(f"{name} must not contain masked observations")
    data = np.asarray(values)
    # Mixed Python sequences can round a large integer before dtype validation.
    if (
        data.dtype.kind == "f"
        and isinstance(values, (list, tuple))
        and np.any(np.abs(data) >= _MAX_EXACT_INTEGER)
    ):
        originals = np.asarray(values, dtype=object)
        if any(
            isinstance(item, Integral) and abs(int(item)) > _MAX_EXACT_INTEGER
            for item in originals.flat
        ):
            raise ValueError(f"{name} contains integers outside the exact float64 range")
    if data.ndim == 2 and data.shape[1] == 1:
        data = data[:, 0]
    if data.ndim != 1 or not data.size:
        raise ValueError(f"{name} must be a nonempty vector or single-column table")
    if data.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers")
    if data.dtype.kind in "iu" and (
        int(data.min()) < -_MAX_EXACT_INTEGER or int(data.max()) > _MAX_EXACT_INTEGER
    ):
        raise ValueError(f"{name} contains integers outside the exact float64 range")
    with np.errstate(over="ignore"):
        result = data.astype(np.float64, copy=False)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain finite numbers")
    return result


def _labels(values: ArrayLike) -> NDArray[np.float64]:
    labels = _vector(values, "labels")
    if not ((labels == 1) | (labels == -1)).all():
        raise ValueError("labels must be +1 (normal) or -1 (anomaly)")
    return labels


def _scale_side(values: NDArray[np.float64], *, positive: bool, threshold: float) -> None:
    """Scale a private float64 buffer in place, even for extreme finite ranges."""
    if not values.size:
        return
    low, high = values.min(), values.max()
    if low == high:
        values.fill(0 if low == threshold else (1 if positive else -1))
        return
    # A nonzero threshold can put opposite signs on the same decision side.
    # Halve first only when their difference would overflow float64.
    if low < 0 < high and high > np.finfo(float).max + low:
        values *= 0.5
        low, high = values.min(), values.max()
    values -= low
    values /= high - low
    if not positive:
        values -= 1


def analyze_scores(
    scores: ArrayLike,
    labels: ArrayLike,
    *,
    threshold: float = 0.0,
    higher_is_normal: bool = True,
) -> ScoreDistribution:
    """Partition signed decisions and scale each predicted class independently.

    Scores at the threshold always predict normal. Set higher_is_normal=False
    for anomaly scores that increase with abnormality. Each score must have
    one ground-truth label (+1 normal, -1 anomaly) in the same position.
    """
    if isinstance(threshold, Integral) and abs(int(threshold)) > _MAX_EXACT_INTEGER:
        raise ValueError("threshold is outside the exact float64 integer range")
    if isinstance(threshold, bool) or not isinstance(threshold, Real) or not isfinite(threshold):
        raise ValueError("threshold must be a finite real number")
    if not isinstance(higher_is_normal, (bool, np.bool_)):
        raise TypeError("higher_is_normal must be boolean")

    values = _vector(scores, "scores")
    truth = _labels(labels)
    if values.size != truth.size:
        raise ValueError("scores and labels must have the same length")
    threshold = float(threshold)
    if not higher_is_normal:
        values = -values
        threshold = -threshold

    # A scaled zero can represent either decision. Retain the original masks.
    positive = values >= threshold
    normal = truth == 1
    scaled = np.empty_like(values)
    for side, mask in ((True, positive), (False, ~positive)):
        group = values[mask]
        _scale_side(group, positive=side, threshold=threshold)
        scaled[mask] = group

    def select(mask: NDArray[np.bool_]) -> NDArray[np.float64]:
        result = scaled[mask]
        result.setflags(write=False)
        return result

    return ScoreDistribution(
        true_positives=select(normal & positive),
        true_negatives=select(~normal & ~positive),
        false_positives=select(~normal & positive),
        false_negatives=select(normal & ~positive),
    )
