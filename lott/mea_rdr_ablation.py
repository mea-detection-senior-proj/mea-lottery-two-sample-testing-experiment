"""Opt-in family ablation on verified frozen RDR scores and locked windows.

The underlying detector, split, score scaling and original random streams are
unchanged. Only the unit-coefficient family mask varies.
"""
from __future__ import annotations

from collections import defaultdict
import math
from time import perf_counter

import numpy as np

from .mea import FIXED, POOLED, cell_metadata, digest_array, stream
from .mea_detector import RDR_NAMES, UnsupportedDetector, sample_subsets
from .mea_statistics import MEAN_OF_SUMS, MEAN_OF_SQUARES, SQUARED_MEANS, ScorePool
from .mea_threshold import fit_threshold, QUANTILE_METHOD, FIXED_REJECTION_RULE

BASELINE_METHODS = {
    MEAN_OF_SUMS: "official-lott-unweighted",
    MEAN_OF_SQUARES: "official-lott-weighted-equal",
    SQUARED_MEANS: "paper-lottery-equal",
}
FAMILY_IDS = {"ME": "me", "LOF": "lof", "kNN": "knn", "Mahalanobis": "mahalanobis"}
SUBSETS = {
    "all-four": tuple(True for _ in RDR_NAMES),
    **{f"{FAMILY_IDS[family]}-only": tuple(other == family for other in RDR_NAMES)
       for family in RDR_NAMES},
    **{f"all-minus-{FAMILY_IDS[family]}": tuple(other != family for other in RDR_NAMES)
       for family in RDR_NAMES},
}
DECISIONS = (POOLED, FIXED)
METHODS = tuple((subset, formula, f"{subset}:{formula}")
                for formula in BASELINE_METHODS for subset in SUBSETS)


def configuration_records():
    """All 54 named configurations, with explicit unit/zero coefficients."""
    return [
        {"method": method, "subset": subset, "formula": formula,
         "baseline_method": BASELINE_METHODS[formula], "decision": decision,
         "mask": list(SUBSETS[subset]), "families": [
             family for family, included in zip(RDR_NAMES, SUBSETS[subset]) if included
         ], "coefficients": [int(value) for value in SUBSETS[subset]]}
        for subset, formula, method in METHODS for decision in DECISIONS
    ]


class AblationPool(ScorePool):
    """Reuse original contiguous terms; keep signed means for omitted families."""

    def reduce(self, indices=None, *, terms=None):
        """Return the 27 subset/formula statistics in stable METHODS order.

        All-four reductions use precisely the original per-query sum and
        familywise means, including their arithmetic order. Null draws and the
        observed statistic use the same reductions so membership ties remain ties.
        """
        terms = self._query_terms if terms is None else terms
        n = len(RDR_NAMES)
        with np.errstate(over="ignore", invalid="ignore"):
            if indices is None:
                means = terms.mean(axis=1)
            else:
                means = np.stack([term[indices].mean(axis=-1) for term in terms], axis=-1)
            signed = means[..., 1:1 + n]
            squares = means[..., 1 + n:]
            squared_means = (signed * self._paper_scale) ** 2
            results = []
            for subset, formula, _ in METHODS:
                if subset == "all-four":
                    if formula == MEAN_OF_SUMS:
                        result = means[..., 0]
                    elif formula == MEAN_OF_SQUARES:
                        result = squares.sum(axis=-1)
                    else:
                        result = squared_means.sum(axis=-1)
                else:
                    components = {
                        MEAN_OF_SUMS: signed,
                        MEAN_OF_SQUARES: squares,
                        SQUARED_MEANS: squared_means,
                    }[formula]
                    result = components[..., SUBSETS[subset]].sum(axis=-1)
                results.append(result)
        return np.stack(results, axis=-1)


def pooled_statistics(hold_pool, window_pool, indices):
    """One shared, pre-drawn pseudo-window membership matrix for every mask."""
    if not np.array_equal(hold_pool._paper_scale, window_pool._paper_scale):
        raise ValueError("Holdout and evaluation windows require identical paper scaling")
    pooled = np.concatenate((hold_pool._query_terms, window_pool._query_terms), axis=1)
    return window_pool.reduce(), window_pool.reduce(indices, terms=pooled)


def pooled_results(observed, null, alpha):
    """Vectorize the exact legacy decision rules for the 27 statistic columns."""
    observed = np.asarray(observed, dtype=np.float64)
    null = np.asarray(null, dtype=np.float64)
    if observed.shape != (len(METHODS),) or null.ndim != 2 or null.shape[1] != len(METHODS) or not len(null):
        raise ValueError("expected a statistic vector and shared null matrix")
    valid = np.isfinite(observed) & np.isfinite(null).all(axis=0)
    count = len(null) + 1
    p = (np.count_nonzero(null >= observed, axis=0) + 1) / count
    rank = math.ceil((1 - alpha) * count)
    # Invalid columns are not interpreted, and do not contaminate valid columns.
    thresholds = np.partition(np.vstack((null, observed)), rank - 1, axis=0)[rank - 1]
    results = []
    for index, (_, formula, _) in enumerate(METHODS):
        if not valid[index]:
            results.append(None)
            continue
        paper = formula == SQUARED_MEANS
        result = {
            "statistic": float(observed[index]),
            "p_value": float(p[index]),
            "threshold": float(thresholds[index]) if paper else None,
            "threshold_rank": rank if paper else None,
            "reject": bool(observed[index] > thresholds[index] if paper else p[index] < alpha),
        }
        results.append(result)
    return results


def _freeze_thresholds(hold_pool, config, seed, diagnostics):
    frozen = {}
    details = diagnostics.setdefault("fixed_calibration", {})
    for size in config.sizes:
        entry = details[str(size)] = {"methods": {}}
        if size > len(hold_pool):
            entry["reason"] = f"Fixed threshold needs {size} distinct holdout rows; have {len(hold_pool)}"
            continue
        draws = sample_subsets(len(hold_pool), size, config.calibration_draws,
                               stream(seed, 2, size))
        entry["holdout_draw_positions_sha256"] = digest_array(draws)
        stats = hold_pool.reduce(draws)
        for index, (_, _, method) in enumerate(METHODS):
            try:
                threshold = fit_threshold(stats[:, index], alpha=config.alpha)
            except UnsupportedDetector as exc:
                entry["methods"][method] = {"reason": str(exc)}
                continue
            frozen[size, method] = threshold
            entry["methods"][method] = {
                "threshold": threshold.threshold,
                "calibration_exceedance": threshold.calibration_exceedance,
                "draw_count": threshold.draw_count,
                "quantile_method": QUANTILE_METHOD,
                "rejection_rule": FIXED_REJECTION_RULE,
            }
    return frozen


def evaluate_ablation(fitted, config):
    """Return full per-window results, cell availability, diagnostics and timing.

    Only pre-fitted seed scores and already verified window arrays are consumed.
    Original calibration/permutation positions are regenerated from the locked
    stream, with each size/ordinal draw generated once and shared across every
    condition, subset and formula. No learned weights or fitting happens here.
    """
    started = perf_counter()
    if set(config.decisions) != set(DECISIONS):
        raise ValueError("Ablation requires both original decision procedures")
    seed = fitted.seed
    diagnostics = {
        "configurations": configuration_records(),
        "paper_scale": fitted.paper_scale.tolist(),
        "pooled_permutation": {},
    }
    hold_pool = AblationPool(fitted.holdout_standardized, paper_scale=fitted.paper_scale)
    fixed = _freeze_thresholds(hold_pool, config, seed, diagnostics)
    calibration_seconds = perf_counter() - started
    availability = []
    contexts = defaultdict(list)
    # Prepare all cells, including the intentionally unsupported nominal cells.
    for cell in fitted.cells:
        statuses = {}
        records = []
        for subset, formula, method in METHODS:
            for decision in DECISIONS:
                reason = cell.reason
                threshold = fixed.get((cell.size, method))
                if reason is None and decision == FIXED and threshold is None:
                    details = diagnostics["fixed_calibration"][str(cell.size)]
                    reason = details.get("reason") or details["methods"][method]["reason"]
                identity = {
                    "protocol": config.protocol, **cell_metadata(seed, cell),
                    "method": method, "subset": subset, "formula": formula,
                    "baseline_method": BASELINE_METHODS[formula], "decision": decision,
                }
                status = {**identity, "supported": reason is None, "reason": reason}
                availability.append(status)
                statuses[method, decision] = status
        if cell.windows is not None:
            if cell.windows.shape != (config.test_draws, cell.size):
                raise ValueError("verified window shape differs from locked settings")
            contexts[cell.size].append((cell, statuses, records))
    scores = []
    for size, active in contexts.items():
        hashes = diagnostics["pooled_permutation"][str(size)] = {}
        for ordinal in range(config.test_draws):
            draws = sample_subsets(len(hold_pool) + size, size, config.permutations,
                                   stream(seed, 1, size, ordinal))
            hashes[str(ordinal)] = digest_array(draws)
            for cell, statuses, records in active:
                try:
                    window_pool = AblationPool(
                        fitted.window_scores(cell.windows[ordinal]), paper_scale=fitted.paper_scale,
                    )
                    observed, null = pooled_statistics(hold_pool, window_pool, draws)
                    pooled = pooled_results(observed, null, config.alpha)
                except UnsupportedDetector as exc:
                    for status in statuses.values():
                        if status["supported"]:
                            status.update(supported=False, reason=f"Window {ordinal}: {exc}")
                    continue
                for index, (_, _, method) in enumerate(METHODS):
                    for decision in DECISIONS:
                        status = statuses[method, decision]
                        if not status["supported"]:
                            continue
                        if decision == POOLED:
                            result = pooled[index]
                            if result is None:
                                status.update(supported=False, reason=f"Window {ordinal}: non-finite pooled statistic")
                                continue
                        else:
                            try:
                                result = fixed[size, method].decide(observed[index])
                            except UnsupportedDetector as exc:
                                status.update(supported=False, reason=f"Window {ordinal}: {exc}")
                                continue
                        identity = {key: value for key, value in status.items()
                                    if key not in ("supported", "reason")}
                        records.append({**identity, "window_id": ordinal, **result})
        # Drop partial records of configurations which became invalid mid-cell.
        for cell, statuses, records in active:
            scores.extend(record for record in records
                          if statuses[record["method"], record["decision"]]["supported"])
    timing = {
        "fixed_calibration_seconds": calibration_seconds,
        "decision_seconds": perf_counter() - started - calibration_seconds,
        "total_seconds": perf_counter() - started,
    }
    return scores, availability, diagnostics, timing
