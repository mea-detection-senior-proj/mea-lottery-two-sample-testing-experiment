"""Reference-only LOTTERY statistics evaluated on shared window memberships."""

import math
from dataclasses import dataclass

import numpy as np

from .mea_detector import RDR_NAMES, UnsupportedDetector, sample_subsets


PAPER_EQUAL = "paper-lottery-equal"
MEAN_OF_SUMS = "mean-of-sums"
MEAN_OF_SQUARES = "mean-of-squares"
SQUARED_MEANS = "squared-means"
TPR_TARGET = 0.90
FPR_TARGET = 0.05
_RDR_COUNT = len(RDR_NAMES)


def passes_target(tpr, fpr):
    """Evaluate the research endpoint only when both held-out rates are available."""
    return tpr >= TPR_TARGET and fpr <= FPR_TARGET if tpr is not None and fpr is not None else None


@dataclass(frozen=True)
class StatisticComponents:
    """Formula components for one window or a batch of windows."""

    mean_of_sums: np.ndarray
    mean_of_squares: np.ndarray
    squared_means: np.ndarray

    def statistic(self, formula, weights=None):
        if formula == MEAN_OF_SUMS:
            if weights is not None:
                raise ValueError("Upstream LoTT mean of sums does not take weights")
            if not np.isfinite(self.mean_of_sums).all():
                raise UnsupportedDetector("non-finite LOTTERY statistic")
            return self.mean_of_sums

        if formula == MEAN_OF_SQUARES:
            components = self.mean_of_squares
        elif formula == SQUARED_MEANS:
            components = self.squared_means
        else:
            raise ValueError(f"Unknown statistic formula {formula!r}")

        if weights is not None:
            weights = np.asarray(weights, dtype=np.float64)
            if (
                weights.shape != (_RDR_COUNT,)
                or not np.isfinite(weights).all()
                or (weights < 0).any()
                or not (weights > 0).any()
            ):
                raise UnsupportedDetector("statistic needs finite, nonnegative RDR weights with positive mass")
        with np.errstate(over="ignore", invalid="ignore"):
            if weights is not None:
                components = components * weights
            value = components.sum(axis=-1)
        if not np.isfinite(value).all():
            raise UnsupportedDetector("non-finite LOTTERY statistic")
        return value


class ScorePool:
    """Cache per-query terms so each membership is reduced only once per formula."""

    def __init__(self, standardized_scores, *, paper_scale=None):
        scores = np.asarray(standardized_scores, dtype=np.float64)
        if scores.ndim != 2 or scores.shape[1] != _RDR_COUNT or not len(scores):
            raise ValueError("Score pool needs a nonempty matrix with one column per RDR")
        if not np.isfinite(scores).all():
            raise UnsupportedDetector("non-finite standardized scores")
        if paper_scale is None:
            paper_scale = np.ones(_RDR_COUNT)
        self._paper_scale = np.array(paper_scale, dtype=np.float64, copy=True)
        if (
            self._paper_scale.shape != (_RDR_COUNT,)
            or not np.isfinite(self._paper_scale).all()
            or (self._paper_scale <= 0).any()
        ):
            raise UnsupportedDetector("paper standardization multipliers must be finite and positive")
        with np.errstate(over="ignore", invalid="ignore"):
            self._query_terms = np.concatenate(
                (scores.sum(axis=1)[None, :], scores.T, np.square(scores.T)), axis=0
            )
        self._query_terms = np.ascontiguousarray(self._query_terms)

    def __len__(self):
        return self._query_terms.shape[1]

    def components(self, indices=None):
        """Reduce supplied memberships, or the whole pool for an observed window."""
        if indices is not None:
            indices = np.asarray(indices)
            if indices.ndim not in (1, 2) or not indices.size or indices.dtype.kind not in "iu":
                raise ValueError("Window memberships need one or two nonempty integer axes")
            if indices.min() < 0 or indices.max() >= len(self):
                raise ValueError("Window membership contains an index outside the score pool")
        return self._components(self._query_terms, indices)

    def _components(self, query_terms, indices):
        with np.errstate(over="ignore", invalid="ignore"):
            if indices is None:
                means = query_terms.mean(axis=1)
            else:
                # Gather one contiguous per-query term at a time to keep memory
                # proportional to draws × window size, independent of family count.
                means = np.stack([term[indices].mean(axis=-1) for term in query_terms], axis=-1)
            squared_means = (means[..., 1:1 + _RDR_COUNT] * self._paper_scale) ** 2
        mean_of_sums = means[..., 0]
        mean_of_squares = means[..., 1 + _RDR_COUNT:]
        return StatisticComponents(mean_of_sums, mean_of_squares, squared_means)


def pooled_components(hold_pool, window_pool, *, rng, n_permutations=500):
    """Prepare the observed components and one shared set of pooled null draws."""
    if not np.array_equal(hold_pool._paper_scale, window_pool._paper_scale):
        raise ValueError("Holdout and evaluation windows require the same paper standardization")
    pooled_terms = np.concatenate((hold_pool._query_terms, window_pool._query_terms), axis=1)
    indices = sample_subsets(pooled_terms.shape[1], len(window_pool), n_permutations, rng)
    return window_pool.components(), window_pool._components(pooled_terms, indices)


def pooled_decision(statistic, null_statistics, *, paper, alpha=0.05):
    """Apply upstream strict p rejection or the paper's strict quantile rejection."""
    statistic = float(statistic)
    null_statistics = np.asarray(null_statistics, dtype=np.float64)
    if null_statistics.ndim != 1 or not len(null_statistics):
        raise ValueError("Pooled decisions require a nonempty vector of null statistics")
    if not np.isfinite(statistic) or not np.isfinite(null_statistics).all():
        raise UnsupportedDetector("non-finite pooled permutation statistic")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between zero and one")

    count = len(null_statistics) + 1
    p_value = (np.count_nonzero(null_statistics >= statistic) + 1) / count
    threshold = rank = None
    if paper:
        rank = math.ceil((1 - alpha) * count)
        including_observed = np.append(null_statistics, statistic)
        threshold = float(np.partition(including_observed, rank - 1)[rank - 1])
        reject = statistic > threshold
    else:
        reject = p_value < alpha
    return {
        "statistic": statistic,
        "p_value": p_value,
        "reject": reject,
        "threshold": threshold,
        "threshold_rank": rank,
    }
