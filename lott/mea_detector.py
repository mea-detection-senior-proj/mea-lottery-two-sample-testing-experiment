"""Four-family reference-only LOTTERY for frozen query embeddings."""

import numpy as np
import torch

from .mea_blockwise import BlockwiseLOF, BlockwiseME, InvalidDistances, exact_bandwidth
from .mea_execution import EXACT_BLOCKWISE, CapacityError, Execution, resolve_fit
from .rdr import KNN_RDR, LOF_RDR, ME_RDR, Mahalanobis_RDR


OFFICIAL_UNWEIGHTED = "official-lott-unweighted"
RDR_NAMES = ("ME", "LOF", "kNN", "Mahalanobis")
KNN_K = 5
LOF_K = 20
SCALE_FLOOR = 1e-10
SCORE_BATCH_SIZE = 512


class UnsupportedDetector(ValueError):
    """A detector cannot be fit or scored under its declared numerical policy."""

    def __init__(self, reason, diagnostics=None):
        super().__init__(reason)
        self.diagnostics = dict(diagnostics or {}, reason=reason)


def _embeddings(values, purpose, dimension=None):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not values.shape[1]:
        raise UnsupportedDetector(f"{purpose} embeddings must be a nonempty-feature matrix")
    if dimension is not None and values.shape[1] != dimension:
        raise UnsupportedDetector(f"{purpose} embeddings have the wrong feature dimension")
    if not np.isfinite(values).all():
        raise UnsupportedDetector(f"{purpose} embeddings contain non-finite values")
    return values


class ReferenceDetector:
    """Fit the upstream RDR geometry and standardize from benign calibration only."""

    def __init__(self, rdrs, dimension, diagnostics, *, score_rows=SCORE_BATCH_SIZE, execution=None):
        self._rdrs = rdrs
        self._dimension = dimension
        self.diagnostics = diagnostics
        self.execution = execution
        self._score_rows = score_rows

    @classmethod
    def fit(cls, train, calibration, *, execution=None, admitted=False):
        execution = execution or Execution()
        blockwise = execution.backend == EXACT_BLOCKWISE
        if blockwise and not admitted and np.ndim(train) == 2 and len(train) > LOF_K:
            execution, _ = resolve_fit(execution, *np.shape(train))
        train = _embeddings(train, "reference training")
        calibration = _embeddings(calibration, "reference calibration", train.shape[1])
        diagnostics = {
            "families": list(RDR_NAMES),
            "landmarks": 0,
            "train_count": len(train),
            "calibration_count": len(calibration),
            "dimension": train.shape[1],
            "knn_k": KNN_K,
            "lof_k": LOF_K,
            "covariance_regularizer": 1e-6,
            "minimum_bandwidth": SCALE_FLOOR,
            "minimum_calibration_std": SCALE_FLOOR,
            "standardization_ddof": 0,
            "standardization_epsilon": SCALE_FLOOR,
            "bandwidth_heuristic": "median pairwise Euclidean distance including diagonal",
            "geometry_dtype": "float64",
            "score_batch_size": SCORE_BATCH_SIZE,
        }
        if len(train) <= LOF_K:
            raise UnsupportedDetector(f"reference training needs at least {LOF_K + 1} rows", diagnostics)
        if len(calibration) < 2:
            raise UnsupportedDetector("reference calibration needs at least two rows", diagnostics)
        _, train_multiplicities = np.unique(train, axis=0, return_counts=True)
        diagnostics["duplicate_train_embeddings"] = len(train) - len(train_multiplicities)
        diagnostics["duplicate_calibration_embeddings"] = (
            len(calibration) - len(np.unique(calibration, axis=0))
        )
        # Exact duplicate pairs can acquire tiny nonzero distances from cdist's
        # matrix multiplication fast path. Count them before using its median.
        zero_pairs = np.square(train_multiplicities, dtype=np.int64).sum()
        if zero_pairs >= (len(train) ** 2 + 1) // 2:
            raise UnsupportedDetector("ME median bandwidth is zero due to duplicate training rows", diagnostics)
        reference = torch.tensor(train)
        execution_diagnostics = {}
        try:
            if blockwise:
                bandwidth, execution_diagnostics["median"] = exact_bandwidth(reference, execution)
            else:
                bandwidth = torch.cdist(reference, reference).median().item()
            if not np.isfinite(bandwidth) or bandwidth <= SCALE_FLOOR:
                raise UnsupportedDetector("ME median bandwidth is non-finite or near zero", diagnostics)
            diagnostics["bandwidth"] = bandwidth
            if blockwise:
                me = BlockwiseME(reference, bandwidth, execution.fit_rows)
                lof = BlockwiseLOF(reference, LOF_K, execution.fit_rows)
            else:
                me = ME_RDR(reference, bandwidth=bandwidth)
                lof = LOF_RDR(reference, k=LOF_K)
            rdrs = me, lof, KNN_RDR(reference, k=KNN_K), Mahalanobis_RDR(reference)
            covariance_inverse = rdrs[-1].cov_inv
            if not torch.isfinite(covariance_inverse).all().item():
                raise UnsupportedDetector("regularized covariance pseudo-inverse is non-finite", diagnostics)
            eigenvalues = torch.linalg.eigvalsh(covariance_inverse)
            # A truncated direction is usable under the upstream pseudo-inverse.
            eigenvalue_max = eigenvalues[-1].item()
            inverse_floor = eigenvalue_max * train.shape[1] * np.finfo(np.float64).eps
            retained = eigenvalues[eigenvalues > inverse_floor]
            if not len(retained):
                raise UnsupportedDetector("regularized covariance pseudo-inverse has zero rank", diagnostics)
            diagnostics["covariance_inverse_rank"] = len(retained)
            diagnostics["covariance_inverse_condition_retained"] = (
                eigenvalue_max / retained[0].item()
            )
        except CapacityError:
            raise
        except InvalidDistances as error:
            raise UnsupportedDetector(f"invalid exact bandwidth: {error}", diagnostics) from error
        except RuntimeError as error:
            raise UnsupportedDetector(f"reference geometry failed: {error}", diagnostics) from error

        detector = cls(rdrs, train.shape[1], diagnostics,
                       score_rows=execution.score_rows if blockwise else SCORE_BATCH_SIZE,
                       execution=execution_diagnostics)
        scores = detector.raw_scores(calibration)
        mu = scores.mean(axis=0)
        std = scores.std(axis=0)
        if not np.isfinite(mu).all() or not np.isfinite(std).all():
            raise UnsupportedDetector("non-finite calibration mean or standard deviation", diagnostics)
        diagnostics["calibration_mean"] = mu.tolist()
        diagnostics["calibration_std"] = std.tolist()
        invalid_families = [name for name, scale in zip(RDR_NAMES, std) if scale <= SCALE_FLOOR]
        if invalid_families:
            raise UnsupportedDetector(
                "near-zero calibration standard deviation for " + ", ".join(invalid_families),
                diagnostics,
            )
        detector._mu = mu
        detector._scale = std + SCALE_FLOOR
        return detector

    def raw_scores(self, embeddings):
        embeddings = _embeddings(embeddings, "scoring", self._dimension)
        scores = np.empty((len(embeddings), len(RDR_NAMES)))
        with torch.no_grad():
            for start in range(0, len(embeddings), self._score_rows):
                batch = torch.tensor(embeddings[start:start + self._score_rows])
                scores[start:start + len(batch)] = np.column_stack(
                    [rdr(batch).detach().cpu().numpy() for rdr in self._rdrs]
                )
        if not np.isfinite(scores).all():
            raise UnsupportedDetector("non-finite raw RDR scores", self.diagnostics)
        return scores

    def score(self, embeddings):
        standardized = (self.raw_scores(embeddings) - self._mu) / self._scale
        if not np.isfinite(standardized).all():
            raise UnsupportedDetector("non-finite standardized RDR scores", self.diagnostics)
        return standardized


def sample_subsets(pool_size, subset_size, draws, rng):
    """Draw independently from the pool without replacement within each subset."""
    if not 1 <= subset_size <= pool_size:
        raise ValueError(f"subset size {subset_size} is outside pool capacity {pool_size}")
    if draws < 1:
        raise ValueError("number of subset draws must be positive")
    indices = np.empty((draws, subset_size), dtype=np.intp)
    for draw in indices:
        draw[:] = rng.choice(pool_size, size=subset_size, replace=False, shuffle=False)
    # Canonical order makes a resampled copy of the observed window an exact tie.
    indices.sort(axis=1)
    return indices
