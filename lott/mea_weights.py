"""Benign score resampling for the four-family LOTTERY weighting ablations."""

from dataclasses import dataclass

import numpy as np

from .mea_detector import RDR_NAMES, sample_subsets


OFFICIAL_METHODS = {
    "equal": "official-lott-weighted-equal",
    "precision": "official-lott-weighted-precision",
    "sensitivity": "official-lott-weighted-sensitivity",
}
PAPER_METHODS = {
    "equal": "paper-lottery-equal",
    "precision": "paper-lottery-precision",
    "sensitivity": "paper-lottery-sensitivity",
}
OFFICIAL_WEIGHT_STREAM = 3101
PERTURBATION_STREAM = 3102
PAPER_WEIGHT_STREAM = 3103
PAPER_WEIGHT_FLOOR = 1e-10
DEFAULT_RESAMPLES = 20
DEFAULT_PERTURBATION_SCALE = 0.01
WEIGHT_EPSILON = 1e-10


@dataclass(frozen=True)
class WeightResult:
    weights: np.ndarray | None
    diagnostics: dict
    reason: str | None


def _result(weights, diagnostics, reason=None):
    if weights is not None:
        weights.setflags(write=False)
    return WeightResult(weights, {
        **diagnostics,
        "weights": weights.tolist() if weights is not None else None,
        "reason": reason,
    }, reason)


def _rng(*keys):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(keys)))


def perturb_calibration(calibration_embeddings, *, seed, scale=DEFAULT_PERTURBATION_SCALE):
    """Add a single Gaussian perturbation to the benign calibration matrix."""
    embeddings = np.asarray(calibration_embeddings, dtype=np.float64)
    if embeddings.ndim != 2 or not embeddings.size or not np.isfinite(embeddings).all():
        raise ValueError("Expected a finite nonempty benign calibration embedding matrix")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Gaussian perturbation scale must be finite and positive")
    noise = _rng(seed, PERTURBATION_STREAM).normal(0, scale, size=embeddings.shape)
    return embeddings + noise


def official_weights(
    raw_calibration, *, seed, resamples=DEFAULT_RESAMPLES, perturbed_raw=None,
    perturbation_scale=DEFAULT_PERTURBATION_SCALE,
):
    """Reproduce upstream weighting using only the frozen benign calibration scores.

    Each family independently samples floor(n_cal/2) rows per draw. The official
    method uses population variance of raw-score means across the draws and
    absolute raw-score mean displacement divided by n_cal for sensitivity.
    """
    clean = np.asarray(raw_calibration, dtype=np.float64)
    families = len(RDR_NAMES)
    if clean.ndim != 2 or clean.shape[1] != families:
        raise ValueError("Expected one raw calibration score column per RDR")
    if type(resamples) is not int or resamples < 2:
        raise ValueError("Weight uncertainty needs at least two resamples")
    if not np.isfinite(perturbation_scale) or perturbation_scale <= 0:
        raise ValueError("Gaussian perturbation scale must be finite and positive")

    n_calibration = len(clean)
    subset_size = n_calibration // 2
    diagnostics = {
        "families": list(RDR_NAMES),
        "calibration_count": n_calibration,
        "subset_size": subset_size,
        "resamples": resamples,
        "resampling": "distinct row positions within each draw, independent draws per RDR",
        "score_scale": "raw",
        "implementation": "LoTTWithSelection, all four base families",
        "normalization_target": families,
        "variance_ddof": 0,
        "variance_epsilon": WEIGHT_EPSILON,
        "minimum_uncertainty_variance": WEIGHT_EPSILON,
        "resampling_streams": [[seed, OFFICIAL_WEIGHT_STREAM, family] for family in range(families)],
        "random_generator": "PCG64 with NumPy SeedSequence keys",
    }
    weighted = {
        "equal": _result(np.ones(families), {
            "families": list(RDR_NAMES),
            "weighting": "equal",
            "normalization": "one per RDR",
        }),
    }
    sensitivity_diagnostics = {
        "sensitivity_convention": "absolute raw-score mean displacement divided by calibration count",
        "perturbation_distribution": "independent Gaussian noise per calibration embedding coordinate",
        "perturbation_scale": perturbation_scale,
        "perturbation_stream": [seed, PERTURBATION_STREAM],
        "normalization_epsilon": WEIGHT_EPSILON,
    }
    variance = None
    if n_calibration < 2:
        reason = "Official weighting needs at least two benign calibration rows"
    elif not np.isfinite(clean).all():
        reason = "Non-finite raw benign calibration scores"
    else:
        means = np.empty((resamples, families))
        for family in range(families):
            draws = sample_subsets(
                n_calibration, subset_size, resamples, _rng(seed, OFFICIAL_WEIGHT_STREAM, family),
            )
            with np.errstate(over="ignore", invalid="ignore"):
                means[:, family] = clean[draws, family].mean(axis=1)
        with np.errstate(over="ignore", invalid="ignore"):
            variance = means.var(axis=0, ddof=0)
        diagnostics["uncertainty_variance"] = [float(v) if np.isfinite(v) else None for v in variance]
        invalid = [name for name, var in zip(RDR_NAMES, variance) if not np.isfinite(var) or var <= WEIGHT_EPSILON]
        reason = "Non-finite or near-zero uncertainty variance for " + ", ".join(invalid) if invalid else None

    precision_diagnostics = {**diagnostics, "weighting": "inverse uncertainty variance"}
    sensitivity_diagnostics = {**diagnostics, **sensitivity_diagnostics, "weighting": "sensitivity over uncertainty variance"}
    if reason is not None:
        weighted["precision"] = _result(None, precision_diagnostics, reason)
        weighted["sensitivity"] = _result(None, sensitivity_diagnostics, reason)
        return weighted

    precisions = 1 / (variance + WEIGHT_EPSILON)
    weighted["precision"] = _result(precisions / precisions.sum() * families, precision_diagnostics)
    if perturbed_raw is None:
        weighted["sensitivity"] = _result(None, sensitivity_diagnostics, "Perturbed benign calibration scores are unavailable")
        return weighted
    perturbed = np.asarray(perturbed_raw, dtype=np.float64)
    if perturbed.shape != clean.shape or not np.isfinite(perturbed).all():
        weighted["sensitivity"] = _result(None, sensitivity_diagnostics, "Invalid perturbed benign calibration scores")
        return weighted

    with np.errstate(over="ignore", invalid="ignore"):
        sensitivity = np.abs(perturbed.mean(axis=0) - clean.mean(axis=0)) / n_calibration
        raw = sensitivity * precisions
        total = raw.sum()
    sensitivity_diagnostics["sensitivity"] = [float(v) if np.isfinite(v) else None for v in sensitivity]
    if not np.isfinite(total) or total <= WEIGHT_EPSILON:
        weighted["sensitivity"] = _result(None, sensitivity_diagnostics, "Non-finite or near-zero total sensitivity weight")
    else:
        weighted["sensitivity"] = _result(raw / (total + WEIGHT_EPSILON) * families, sensitivity_diagnostics)
    return weighted


def paper_weights(
    calibration_standardized, size, *, seed, resamples=DEFAULT_RESAMPLES, perturbed_standardized=None,
    perturbation_scale=DEFAULT_PERTURBATION_SCALE,
):
    """Compute Section 5 weights from standardized benign calibration scores."""
    clean = np.asarray(calibration_standardized, dtype=np.float64)
    families = len(RDR_NAMES)
    if clean.ndim != 2 or clean.shape[1] != families:
        raise ValueError("Expected one standardized calibration score column per RDR")
    if type(size) is not int or size < 1:
        raise ValueError("Paper weighting subset size must be a positive integer")
    if type(resamples) is not int or resamples < 2:
        raise ValueError("Weight uncertainty needs at least two resamples")
    if not np.isfinite(perturbation_scale) or perturbation_scale <= 0:
        raise ValueError("Gaussian perturbation scale must be finite and positive")

    n_calibration = len(clean)
    keys = [seed, PAPER_WEIGHT_STREAM, size]
    diagnostics = {
        "families": list(RDR_NAMES),
        "implementation": "LOTTERY Section 5",
        "calibration_count": n_calibration,
        "subset_size": size,
        "resamples": resamples,
        "resampling": "distinct row positions within each draw, same subset per RDR",
        "score_scale": "standardized",
        "variance_ddof": 1,
        "minimum_uncertainty_variance": PAPER_WEIGHT_FLOOR,
        "resampling_stream": keys,
        "random_generator": "PCG64 with NumPy SeedSequence keys",
        "normalize_weights": False,
    }
    weighted = {
        "equal": _result(np.ones(families), {
            "families": list(RDR_NAMES),
            "weighting": "equal",
            "normalization": "one per RDR",
        }),
    }
    precision_diagnostics = {**diagnostics, "weighting": "inverse uncertainty variance"}
    sensitivity_diagnostics = {
        **diagnostics,
        "weighting": "sensitivity over uncertainty variance",
        "sensitivity_convention": "absolute displacement of the mean standardized score",
        "minimum_sensitivity": PAPER_WEIGHT_FLOOR,
        "perturbation_distribution": "independent Gaussian noise per calibration embedding coordinate",
        "perturbation_scale": perturbation_scale,
        "perturbation_stream": [seed, PERTURBATION_STREAM],
    }
    if n_calibration <= size:
        reason = f"Paper weighting requires calibration capacity > window size ({n_calibration} <= {size})"
    elif not np.isfinite(clean).all():
        reason = "Non-finite standardized benign calibration scores"
    else:
        draws = sample_subsets(n_calibration, size, resamples, _rng(*keys))
        with np.errstate(over="ignore", invalid="ignore"):
            subset_means = clean[draws].mean(axis=1)
            variance = subset_means.var(axis=0, ddof=1)
        variance_report = [float(value) if np.isfinite(value) else None for value in variance]
        precision_diagnostics["uncertainty_variance"] = variance_report
        sensitivity_diagnostics["uncertainty_variance"] = variance_report
        invalid = [
            name for name, value in zip(RDR_NAMES, variance)
            if not np.isfinite(value) or value <= PAPER_WEIGHT_FLOOR
        ]
        reason = "Non-finite or near-zero uncertainty variance for " + ", ".join(invalid) if invalid else None

    if reason is not None:
        weighted["precision"] = _result(None, precision_diagnostics, reason)
        weighted["sensitivity"] = _result(None, sensitivity_diagnostics, reason)
        return weighted

    weighted["precision"] = _result(1 / variance, precision_diagnostics)
    if perturbed_standardized is None:
        weighted["sensitivity"] = _result(
            None, sensitivity_diagnostics, "Perturbed standardized benign calibration scores are unavailable",
        )
        return weighted

    perturbed = np.asarray(perturbed_standardized, dtype=np.float64)
    if perturbed.shape != clean.shape or not np.isfinite(perturbed).all():
        weighted["sensitivity"] = _result(
            None, sensitivity_diagnostics, "Invalid perturbed standardized benign calibration scores",
        )
        return weighted

    with np.errstate(over="ignore", invalid="ignore"):
        sensitivity = np.abs(perturbed.mean(axis=0) - clean.mean(axis=0))
        weights = sensitivity / variance
    sensitivity_diagnostics["sensitivity"] = [
        float(value) if np.isfinite(value) else None for value in sensitivity
    ]
    invalid = [
        name for name, delta, weight in zip(RDR_NAMES, sensitivity, weights)
        if delta <= PAPER_WEIGHT_FLOOR or not np.isfinite(weight)
    ]
    if invalid:
        weighted["sensitivity"] = _result(
            None, sensitivity_diagnostics, "Non-finite or near-zero sensitivity for " + ", ".join(invalid),
        )
    else:
        weighted["sensitivity"] = _result(weights, sensitivity_diagnostics)
    return weighted
