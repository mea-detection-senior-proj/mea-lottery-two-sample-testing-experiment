"""Frozen empirical threshold for benign-only LOTTERY calibration windows."""

from dataclasses import dataclass

import numpy as np

from .mea_detector import UnsupportedDetector


QUANTILE_METHOD = "higher"
FIXED_REJECTION_RULE = "statistic > threshold"


@dataclass(frozen=True)
class FixedThreshold:
    threshold: float
    calibration_exceedance: float
    draw_count: int
    alpha: float

    def decide(self, statistic):
        statistic = float(statistic)
        if not np.isfinite(statistic):
            raise UnsupportedDetector("non-finite evaluation window statistic")
        return {
            "statistic": statistic,
            "p_value": None,
            "reject": statistic > self.threshold,
            "threshold": self.threshold,
            "threshold_rank": None,
        }


def fit_threshold(statistics, *, alpha=0.05):
    """Use the higher empirical quantile of benign holdout window statistics."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between zero and one")
    statistics = np.asarray(statistics, dtype=np.float64)
    if statistics.ndim != 1:
        raise ValueError("Fixed threshold needs a vector of benign calibration statistics")
    if not len(statistics):
        raise UnsupportedDetector("fixed threshold needs at least one benign calibration statistic")
    if not np.isfinite(statistics).all():
        raise UnsupportedDetector("non-finite benign calibration window statistic")
    threshold = float(np.quantile(statistics, 1 - alpha, method=QUANTILE_METHOD))
    exceedance = np.count_nonzero(statistics > threshold) / len(statistics)
    return FixedThreshold(threshold, exceedance, len(statistics), float(alpha))
