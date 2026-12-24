# Decision Score Histogram

**Where does your detector make mistakes?** A confusion matrix tells you how often a detector misses anomalies. A decision score histogram shows where those misses fall among the scores the model calls normal.

![Two class-normalized histograms. Orange bars show 52 false alarms among 900 normal observations and 20 missed anomalies among 100 anomalies.](images/example.png)

The synthetic detector above gets **92.8%** of its decisions right and still misses **one in five anomalies**. The two panels give each class its own denominator so the smaller class stays visible.

[Try the threshold notebook](examples/thresholds.ipynb) · [Recreate this figure](example.py) · [Read the paper](https://doi.org/10.3390/jcp2020012)

## Quick start

From a local checkout with Python 3.12 or later and uv, run the following commands to install the locked environment and regenerate the example.

```sh
uv sync --locked
uv run python example.py
```

For another project, install the wheel built with `uv build`. The installed package exposes the same API as the checkout.

```python
from decision_score_histogram import analyze_scores

scores = [0.8, -0.1, 0.4, 0.0, -0.7, 0.2]
labels = [1, 1, 1, 1, -1, -1]
result = analyze_scores(scores, labels)

print(f"False alarms: {result.false_alarm_rate:.0%}")  # 25%
print(f"Missed anomalies: {result.miss_rate:.0%}")     # 50%
result.figure(bins=8).savefig("scores.svg")
```

`figure()` returns a Matplotlib figure without opening a window or changing the active pyplot figure. Save it as PNG, SVG or PDF. Score analysis alone does not import Matplotlib.

## Read the chart

The [original study](https://doi.org/10.3390/jcp2020012) uses **normal as the positive class**. The upper panel contains actual normal observations. The lower panel contains actual anomalies. Orange marks the errors.

| Actual label | Left · predicted anomaly | Right · predicted normal |
| --- | --- | --- |
| Normal (+1) | False negative · false alarm | True positive |
| Anomaly (−1) | True negative | False positive · missed anomaly |

**The horizontal axis is relative.** First, the threshold assigns each observation to a side. Then each side is min–max scaled independently. The nearest observed score on either side can map to zero. Those observations stay on their original sides. A constant side sits at its outer edge unless all its scores equal the threshold, in which case they sit at zero.

The vertical axis shows the percentage of the actual class in each bin. Each nonempty panel sums to 100%. A score of 0.8 has no probability interpretation. Compare rates across operating points because the horizontal scale can change as you move the threshold.

## Choose an operating point

In the [worked example](examples/thresholds.ipynb), raising the threshold from 0 to 0.2 catches 13 more anomalies at the cost of 144 additional false alarms. Select a threshold using validation data and the relative cost of each error.

| Threshold | False alarms out of 900 | Misses out of 100 |
| ---: | ---: | ---: |
| −0.2 | 8 (0.9%) | 47 (47%) |
| 0.0 | 52 (5.8%) | 20 (20%) |
| 0.2 | 196 (21.8%) | 7 (7%) |

These numbers come from seeded synthetic scores. For the historical experiment, see the [Isolation Forest figure](images/img1.png) from [TLIGHT test set 2](https://github.com/emmanuelaboah/TLIGHT-SYSTEM/tree/main/Dataset).

### What would change the threshold choice?

Suppose a false alarm costs one unit. Multiply the number of misses by the cost of one miss and add the false alarms. The same synthetic scores give three different choices.

| Threshold | Miss costs 1 unit | Miss costs 5 units | Miss costs 15 units |
| ---: | ---: | ---: | ---: |
| −0.2 | **55** | 243 | 713 |
| 0.0 | 72 | **152** | 352 |
| 0.2 | 203 | 231 | **301** |

Each bold value is the lowest total cost among the three thresholds in that column. Moving from 0 to 0.2 breaks even when one miss costs as much as 144 ÷ 13 ≈ **11.08 false alarms**.

Use raw counts when the validation sample reflects the expected class mix. If the anomaly rate changes, weight the two error rates by the expected numbers of normal and anomalous observations before comparing costs.

## API

`analyze_scores(scores, labels, *, threshold=0.0, higher_is_normal=True)` returns a `ScoreDistribution`.

| Argument | Meaning |
| --- | --- |
| `scores` | Nonempty finite numeric vector or single-column table |
| `labels` | One +1 or −1 per score, matched by position |
| `threshold` | Finite cutoff in the original score units. Ties predict normal. |
| `higher_is_normal` | Use `False` for detectors that assign higher scores to anomalies. |

The calculation uses float64. Integer vectors and integer cutoffs outside ±2⁵³ are rejected to prevent rounding at the decision boundary.

For example, if larger scores indicate anomalies and the cutoff is 0.7, use the original score values directly.

```python
from decision_score_histogram import analyze_scores

result = analyze_scores([0.1, 0.7, 0.9], [1, 1, -1], threshold=0.7, higher_is_normal=False)
assert result.n_normal == 2
assert result.n_anomalous == 1
assert result.miss_rate == 0
```

- `false_alarm_rate` and `miss_rate` are fractions. If a class is absent, its rate is `None` and its panel is marked empty.
- `true_positives`, `true_negatives`, `false_positives` and `false_negatives` are read-only one-dimensional arrays of scaled scores in input order within each group.
- `figure(bins=20)` sets the number of bins **per side**. A smaller number is useful for small samples.

### Existing notebooks

`from hist_score import AnomalyScoreHist` still works. The original `plot_hist("scores")` call saves `plots/scores.png` and opens pyplot. The revised `compute_hist_data` returns four scaled columns ready to plot. Skip any manual negative-side flipping.

## Development

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run python -m unittest
uv build
```

The source distribution includes the example, notebook and tests. The wheel contains the typed package and the compatibility module.

## Citation

Emmanuel Aboah Boateng and J. W. Bruce (2022). [Unsupervised Machine Learning Techniques for Detecting PLC Process Control Anomalies](https://doi.org/10.3390/jcp2020012). *Journal of Cybersecurity and Privacy*, 2(2), 220–244.

[MIT license](LICENSE)
