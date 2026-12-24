"""Reference-only LOTTERY experiment runner for pre-existing MEA query pools."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch

from .mea_data import (
    FULL_ATTACK_SELECTION, LEGACY_ATTACK_SELECTION, UNRESTRICTED_ATTACK_SELECTION, SEED_REFERENCE_SPLIT, SEED_WINDOWS, draw_windows, encode_embeddings,
    load_locked_embeddings, load_rows, split_reference, window_conditions,
)
from .mea_detector import (
    KNN_K, LOF_K, OFFICIAL_UNWEIGHTED, RDR_NAMES, SCALE_FLOOR,
    ReferenceDetector, UnsupportedDetector, sample_subsets,
)
from .mea_execution import EXACT_BLOCKWISE, Execution, add_execution_arguments, admit_run, execution_from_args, resolve_fit
from .mea_statistics import (
    FPR_TARGET, MEAN_OF_SQUARES, MEAN_OF_SUMS, SQUARED_MEANS, TPR_TARGET, ScorePool,
    passes_target, pooled_components, pooled_decision,
)
from .mea_threshold import FIXED_REJECTION_RULE, QUANTILE_METHOD, fit_threshold
from .mea_weights import (
    OFFICIAL_METHODS, OFFICIAL_WEIGHT_STREAM, PAPER_METHODS, PAPER_WEIGHT_STREAM,
    PERTURBATION_STREAM, official_weights, paper_weights, perturb_calibration,
)


REFERENCE_PROTOCOL = "lottery-mea-reference-only-v1"
SMOKE_PROTOCOL = "lottery-mea-smoke-v1"
EXPANDED_PROTOCOL = "lottery-mea-expanded-reference-only-v1"
FULL_ATTACKER_PROTOCOL = "lottery-mea-expanded-full-attacker-v1"
UNRESTRICTED_ATTACKER_PROTOCOL = "lottery-mea-expanded-unrestricted-attacker-v1"
INITIAL_SEEDS = (1, 20, 42)
INITIAL_SIZES = (200, 500)
INITIAL_FRACTIONS = (0.0, 0.05, 0.10)
EXPANDED_SIZES = (20, 50, 100, 200, 500, 1500)
EXPANDED_FRACTIONS = (0.0, 0.01, 0.05, 0.10, 0.25, 1.0)
POOLED = "pooled-permutation"
FIXED = "fixed-benign-percentile"


@dataclass(frozen=True)
class Variant:
    name: str
    formula: str
    weighting: str
    upstream: str
    paper: bool = False


VARIANTS = {
    variant.name: variant
    for variant in (
        Variant(OFFICIAL_UNWEIGHTED, MEAN_OF_SUMS, "equal", "LoTT"),
        *(Variant(name, MEAN_OF_SQUARES, key, "LoTTWithSelection")
          for key, name in OFFICIAL_METHODS.items()),
        *(Variant(name, SQUARED_MEANS, key, "Sections 4.3–5", True)
          for key, name in PAPER_METHODS.items()),
    )
}


@dataclass(frozen=True)
class Experiment:
    protocol: str = REFERENCE_PROTOCOL
    seeds: tuple[int, ...] = INITIAL_SEEDS
    sizes: tuple[int, ...] = INITIAL_SIZES
    fractions: tuple[float, ...] = INITIAL_FRACTIONS
    reference_fractions: tuple[float, ...] = (0.4, 0.1, 0.5)
    test_draws: int = 200
    permutations: int = 500
    calibration_draws: int = 500
    weight_resamples: int = 20
    perturbation_scale: float = 0.01
    alpha: float = 0.05
    minimum_one: bool = False
    methods: tuple[str, ...] = tuple(VARIANTS)
    decisions: tuple[str, ...] = (POOLED, FIXED)

    def __post_init__(self):
        for name in ("seeds", "sizes", "fractions", "methods", "decisions"):
            values = getattr(self, name)
            if not values or len(values) != len(set(values)):
                raise ValueError(f"{name} must be nonempty and unique")
        if any(type(seed) is not int or seed < 0 for seed in self.seeds):
            raise ValueError("seeds must be nonnegative integers")
        if any(type(size) is not int or size < 1 for size in self.sizes):
            raise ValueError("window sizes must be positive integers")
        if 0 not in self.fractions or any(not 0 <= ratio <= 1 for ratio in self.fractions):
            raise ValueError("fractions must include benign windows and lie in [0, 1]")
        if not set(self.methods) <= VARIANTS.keys() or not set(self.decisions) <= {POOLED, FIXED}:
            raise ValueError("unknown detector or decision identity")
        if min(self.test_draws, self.permutations, self.calibration_draws) < 1:
            raise ValueError("draw counts must be positive")
        if not 0 < self.alpha < 1 or self.weight_resamples < 2:
            raise ValueError("invalid alpha or weight resample count")
        if not np.isfinite(self.perturbation_scale) or self.perturbation_scale <= 0:
            raise ValueError("perturbation scale must be positive and finite")
        if self.protocol in (FULL_ATTACKER_PROTOCOL, UNRESTRICTED_ATTACKER_PROTOCOL) and tuple(self.reference_fractions) != (0.4, 0.1, 0.5):
            raise ValueError("Expanded attacker evaluation must preserve the 40:10:50 reference allocation")


def digest_array(values):
    """Bind dtype, shape and ordered values to the same identity."""
    array = np.ascontiguousarray(values)
    digest = sha256(str(array.dtype).encode() + repr(array.shape).encode())
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows, fields=()):
    columns = dict.fromkeys(fields)
    for row in rows:
        columns.update(dict.fromkeys(row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def stream(seed, purpose, *keys):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, purpose, *keys])))


def reference_plan(rows, config):
    plans = {}
    for seed in config.seeds:
        split = split_reference(rows, seed, reference_fractions=config.reference_fractions,
                                full_attacker_pool=config.protocol == FULL_ATTACKER_PROTOCOL,
                                unrestricted_attacker_pool=config.protocol == UNRESTRICTED_ATTACKER_PROTOCOL)
        cells = tuple(
            cell
            for size in config.sizes
            for cell in draw_windows(
                split, seed, size, config.fractions, config.test_draws,
                minimum_one=config.minimum_one,
            )
        )
        plans[seed] = (split, cells)
    return plans


def cell_metadata(seed, cell):
    return {
        "seed": seed,
        "window_size": cell.size,
        "condition": cell.condition,
        "requested_fraction": cell.requested_fraction,
        "attack_count": cell.attack_count,
        "actual_fraction": cell.actual_fraction,
    }


def audit_plan(rows, split, cells, config):
    """Check that planned windows use the declared held-out pools and exact counts."""
    labels = np.asarray([row.label for row in rows])
    parts = {}
    for name in ("train", "calibration", "holdout", "benign_test", "attack_test"):
        indices = np.asarray(getattr(split, name))
        if indices.ndim != 1 or indices.dtype.kind not in "iu":
            raise ValueError(f"{name} must contain integer traffic-row positions")
        label = "attack" if name == "attack_test" else "benign"
        if (indices < 0).any() or (indices >= len(rows)).any() or (labels[indices] != label).any():
            raise ValueError(f"{name} contains out-of-bounds or incorrectly labeled rows")
        parts[name] = indices
    pooled = np.concatenate(tuple(parts.values()))
    if len(np.unique(pooled)) != len(pooled):
        raise ValueError("traffic rows overlap across split purposes")

    eligible = np.zeros(len(rows), dtype=bool)
    eligible[split.benign_test] = True
    eligible[split.attack_test] = True
    is_attack = labels == "attack"
    expected = [
        condition
        for size in config.sizes
        for condition in window_conditions(split, size, config.fractions, minimum_one=config.minimum_one)
    ]
    if len(cells) != len(expected):
        raise ValueError("test plan must include the complete declared condition grid")
    for cell, condition in zip(cells, expected):
        if (cell_metadata(None, cell) != cell_metadata(None, condition)
                or cell.reason != condition.reason
                or (cell.windows is None) != (condition.reason is not None)):
            raise ValueError("test cell differs from the declared grid or capacity")
        if cell.windows is None:
            continue
        indices = np.asarray(cell.windows)
        if (indices.shape != (config.test_draws, cell.size) or indices.dtype.kind not in "iu"
                or (indices < 0).any() or (indices >= len(rows)).any()
                or not eligible[indices].all() or cell.reason):
            raise ValueError("test window draws do not match the declared held-out design")
        if (np.diff(np.sort(indices, axis=-1), axis=-1) == 0).any():
            raise ValueError("test window contains duplicate traffic rows")
        if not np.all(is_attack[indices].sum(axis=-1) == cell.attack_count):
            raise ValueError("test window attacker count disagrees with its condition")

    return {
        "train_rows": len(split.train),
        "train_minimum": LOF_K + 1,
        "calibration_rows": len(split.calibration),
        "calibration_minimum": 2,
        "holdout_rows": len(split.holdout),
        "benign_test_rows": len(split.benign_test),
        "attack_test_rows": len(split.attack_test),
        "sizes": {
            str(size): {
                "paper_weight_capacity": len(split.calibration) > size,
                "fixed_threshold_capacity": len(split.holdout) >= size,
                "pooled_permutation_capacity": len(split.holdout) > 0,
            }
            for size in config.sizes
        },
        "conditions": [
            {**cell_metadata(None, cell), "reason": cell.reason,
             "benign_test_capacity": None if cell.attack_count is None else len(split.benign_test) >= cell.size - cell.attack_count,
             "attacker_test_capacity": None if cell.attack_count is None else len(split.attack_test) >= cell.attack_count,
             "paper_weight_capacity": len(split.calibration) > cell.size,
             "fixed_threshold_capacity": len(split.holdout) >= cell.size,
             "pooled_permutation_capacity": len(split.holdout) > 0}
            for cell in cells
        ],
    }


def calibration_weights(fitted, calibration, paper_std, config, seed, diagnostics):
    """Fit official weights once and paper weights by declared window size."""
    selected = [VARIANTS[name] for name in config.methods]
    official_selected = any(method.formula == MEAN_OF_SQUARES for method in selected)
    paper_selected = any(method.paper for method in selected)
    weight_info = {}
    if official_selected or paper_selected:
        raw = fitted.raw_scores(calibration)
        perturbed_raw = None
        if any(method.weighting == "sensitivity" for method in selected):
            perturbed = perturb_calibration(calibration, seed=seed, scale=config.perturbation_scale)
            try:
                perturbed_raw = fitted.raw_scores(perturbed)
            except UnsupportedDetector as exc:
                diagnostics["perturbation_error"] = str(exc)
    if official_selected:
        weight_info = official_weights(
            raw, seed=seed, resamples=config.weight_resamples, perturbed_raw=perturbed_raw,
            perturbation_scale=config.perturbation_scale,
        )
    if paper_selected:
        mean = np.asarray(fitted.diagnostics["calibration_mean"])
        clean_standardized = (raw - mean) / paper_std
        perturbed_standardized = None if perturbed_raw is None else (perturbed_raw - mean) / paper_std
    by_size = {}
    for size in config.sizes:
        by_size[size] = {}
        if paper_selected:
            paper_weight_info = paper_weights(
                clean_standardized, size, seed=seed, resamples=config.weight_resamples,
                perturbed_standardized=perturbed_standardized, perturbation_scale=config.perturbation_scale,
            )
        for method in selected:
            name = method.name
            if method.paper:
                result = paper_weight_info[method.weighting]
                diagnostics["methods"].setdefault(name, {})[str(size)] = result.diagnostics
            elif method.formula == MEAN_OF_SQUARES:
                result = weight_info[method.weighting]
                diagnostics["methods"][name] = result.diagnostics
            else:
                by_size[size][name] = (None, None)
                diagnostics["methods"][name] = {"implicit_unit_coefficients": list(RDR_NAMES)}
                continue
            by_size[size][name] = (result.weights, result.reason)
    return by_size


def freeze_thresholds(hold_pool, weights_by_size, config, seed, diagnostics):
    """Calibrate each viable statistic on common benign holdout draws by size."""
    frozen = {}
    calibration = diagnostics.setdefault("fixed_calibration", {})
    for size, weights in weights_by_size.items():
        details = calibration[str(size)] = {"methods": {}}
        if size > len(hold_pool):
            details["reason"] = f"Fixed threshold needs {size} distinct holdout rows; have {len(hold_pool)}"
            continue
        draws = sample_subsets(len(hold_pool), size, config.calibration_draws, stream(seed, 2, size))
        stats = hold_pool.components(draws)
        details["holdout_draw_positions_sha256"] = digest_array(draws)
        for name, (coefficients, reason) in weights.items():
            if reason is not None:
                continue
            try:
                threshold = fit_threshold(stats.statistic(VARIANTS[name].formula, coefficients),
                                          alpha=config.alpha)
            except UnsupportedDetector as exc:
                details["methods"][name] = {"reason": str(exc)}
                continue
            frozen[size, name] = threshold
            details["methods"][name] = {
                "threshold": threshold.threshold,
                "calibration_exceedance": threshold.calibration_exceedance,
                "draw_count": threshold.draw_count,
                "quantile_method": QUANTILE_METHOD,
                "rejection_rule": FIXED_REJECTION_RULE,
            }
    return frozen


def evaluate_seed(embeddings, split, cells, config, seed, execution=None):
    """Fit strictly on benign reference partitions before scoring test rows."""
    started = perf_counter()
    timing = {}
    diagnostics = {"methods": {}}
    scores = []
    availability = []
    invalid = None
    fixed_thresholds = {}
    try:
        calibration = embeddings[split.calibration]
        if execution is not None:
            execution, _ = resolve_fit(execution, len(split.train), embeddings.shape[1])
        fitted = ReferenceDetector.fit(embeddings[split.train], calibration, execution=execution,
                                       admitted=execution is not None)
        if execution is not None:
            timing["reference_execution"] = {**execution.record(), **fitted.execution}
        diagnostics.update(fitted.diagnostics)
        if len(split.holdout) == 0:
            raise UnsupportedDetector("calibrated decisions require benign reference holdout rows")
        n_calibration = len(calibration)
        std = np.asarray(fitted.diagnostics["calibration_std"])
        paper_std = std * np.sqrt(n_calibration / (n_calibration - 1))
        paper_scale = (std + SCALE_FLOOR) / paper_std
        diagnostics.update({"paper_calibration_std": paper_std.tolist(), "paper_standardization_ddof": 1})
        hold_pool = ScorePool(fitted.score(embeddings[split.holdout]), paper_scale=paper_scale)
        weights_by_size = calibration_weights(fitted, calibration, paper_std, config, seed, diagnostics)
        if FIXED in config.decisions:
            fixed_thresholds = freeze_thresholds(hold_pool, weights_by_size, config, seed, diagnostics)
    except UnsupportedDetector as exc:
        invalid = str(exc)
        diagnostics.update(exc.diagnostics)
    timing["fit_and_holdout_seconds"] = perf_counter() - started

    required = [cell.windows.ravel() for cell in cells if cell.windows is not None]
    test_indices = np.unique(np.concatenate(required)) if required else np.empty(0, dtype=int)
    test_scores = None
    if invalid is None and len(test_indices):
        try:
            test_scores = fitted.score(embeddings[test_indices])
        except UnsupportedDetector as exc:
            diagnostics["test_scoring"] = exc.diagnostics
    timing["test_score_seconds"] = perf_counter() - started - timing["fit_and_holdout_seconds"]
    evaluation_started = perf_counter()
    for cell in cells:
        runnable = {}
        cell_status = {}
        cell_results = []
        for method in config.methods:
            weights, weight_reason = (None, None) if invalid else weights_by_size[cell.size][method]
            method_reason = cell.reason or invalid or weight_reason
            for decision in config.decisions:
                reason = method_reason
                threshold = fixed_thresholds.get((cell.size, method))
                if reason is None and decision == FIXED and threshold is None:
                    details = diagnostics["fixed_calibration"][str(cell.size)]
                    reason = details.get("reason") or details["methods"][method]["reason"]
                identity = {**cell_metadata(seed, cell), "method": method, "decision": decision}
                status = {**identity, "supported": reason is None, "reason": reason}
                availability.append(status)
                cell_status[method, decision] = status
                if reason is None:
                    runnable[method, decision] = (identity, weights, threshold)
        if not runnable:
            continue
        # A failed shared batch can contain a bad row used only in one condition.
        # Score each affected window independently on that exceptional path.
        for ordinal, indices in enumerate(cell.windows):
            if not runnable:
                break
            try:
                window_scores = (
                    fitted.score(embeddings[indices]) if test_scores is None
                    else test_scores[np.searchsorted(test_indices, indices)]
                )
                observed_pool = ScorePool(window_scores, paper_scale=paper_scale)
                if any(decision == POOLED for _, decision in runnable):
                    observed, null = pooled_components(
                        hold_pool, observed_pool,
                        rng=stream(seed, 1, cell.size, ordinal),
                        n_permutations=config.permutations,
                    )
                else:
                    observed = observed_pool.components()
            except UnsupportedDetector as exc:
                for key in runnable:
                    cell_status[key].update(supported=False, reason=f"Window {ordinal}: {exc}")
                runnable.clear()
                break
            for key, (identity, weights, threshold) in tuple(runnable.items()):
                method, decision = key
                variant = VARIANTS[method]
                try:
                    statistic = observed.statistic(variant.formula, weights)
                    if decision == POOLED:
                        result = pooled_decision(statistic, null.statistic(variant.formula, weights),
                                                 paper=variant.paper, alpha=config.alpha)
                    else:
                        result = threshold.decide(statistic)
                except UnsupportedDetector as exc:
                    cell_status[key].update(supported=False, reason=f"Window {ordinal}: {exc}")
                    del runnable[key]
                    continue
                cell_results.append({**identity, "window_id": ordinal, **result})
        scores.extend(row for row in cell_results if (row["method"], row["decision"]) in runnable)
    timing["decision_seconds"] = perf_counter() - evaluation_started
    timing["total_seconds"] = perf_counter() - started
    return scores, availability, diagnostics, timing


def per_seed_rates(scores, availability):
    buckets = {}
    for score in scores:
        key = tuple(score[name] for name in ("seed", "window_size", "condition", "method", "decision"))
        buckets.setdefault(key, []).append(score["reject"])
    benign_rates = {}
    for cell in availability:
        if cell["attack_count"] == 0 and cell["supported"]:
            key = tuple(cell[name] for name in ("seed", "window_size", "method", "decision"))
            flags = buckets[(*key[:2], cell["condition"], *key[2:])]
            benign_rates[key] = sum(flags) / len(flags)
    rates = []
    for cell in availability:
        key = tuple(cell[name] for name in ("seed", "window_size", "method", "decision"))
        flags = buckets.get((*key[:2], cell["condition"], *key[2:]), [])
        rate = sum(flags) / len(flags) if flags else None
        fpr = benign_rates.get(key)
        tpr = rate if cell["attack_count"] else None
        passed = passes_target(tpr, fpr)
        rates.append({**cell, "draws": len(flags), "rejects": sum(flags), "fpr": fpr,
                      "tpr": tpr, "passed_target": passed})
    return rates


def verify_supplied_plans(rows, plans, config):
    """Rebuild the grouped audit and accept only the declared purpose partitions."""
    verified = {}
    for seed in config.seeds:
        supplied, cells = plans[seed]
        expanded_pool = config.protocol in (FULL_ATTACKER_PROTOCOL, UNRESTRICTED_ATTACKER_PROTOCOL)
        if expanded_pool:
            policy = "full-pool" if config.protocol == FULL_ATTACKER_PROTOCOL else "unrestricted-pool"
            canonical, canonical_cells = reference_plan(rows, replace(config, seeds=(seed,)))[seed]
            if supplied.audit != canonical.audit:
                raise ValueError(f"Seed {seed} supplied audit disagrees with the canonical {policy} grouped split")
            for name in ("train", "calibration", "holdout", "benign_test", "attack_test"):
                provided = np.asarray(getattr(supplied, name))
                if provided.dtype.kind not in "iu" or not np.array_equal(provided, getattr(canonical, name)):
                    raise ValueError(f"Seed {seed} supplied {name} disagrees with the canonical {policy} grouped split")
            audit_plan(rows, canonical, cells, config)
            for cell, expected in zip(cells, canonical_cells):
                if cell.windows is not None and not np.array_equal(cell.windows, expected.windows):
                    raise ValueError(f"Seed {seed} supplied windows disagree with the {policy} seeded design")
            verified[seed] = (canonical, canonical_cells)
            continue
        if supplied.audit.get("attacker_selection_policy") in (FULL_ATTACK_SELECTION, UNRESTRICTED_ATTACK_SELECTION):
            raise ValueError("Expanded attacker pool plan is incompatible with a legacy or matched protocol")
        canonical = split_reference(
            rows, seed, reference_fractions=config.reference_fractions,
            locked_test={"benign": supplied.benign_test, "attack": supplied.attack_test},
        )
        for name in ("train", "calibration", "holdout"):
            provided = np.asarray(getattr(supplied, name))
            if provided.dtype.kind not in "iu" or not np.array_equal(provided, getattr(canonical, name)):
                raise ValueError(f"Seed {seed} supplied {name} disagrees with the canonical grouped reference split")
        verified[seed] = (canonical, tuple(cells))
    return verified


def seed_results(embeddings, plans, config, workers, executions=None):
    executions = executions or {}
    if workers == 1:
        for seed, (split, cells) in plans.items():
            yield seed, evaluate_seed(embeddings, split, cells, config, seed, executions.get(seed))
        return
    with ProcessPoolExecutor(
        max_workers=workers, initializer=torch.set_num_threads, initargs=(torch.get_num_threads(),)
    ) as executor:
        futures = {
            seed: executor.submit(evaluate_seed, embeddings, split, cells, config, seed, executions.get(seed))
            for seed, (split, cells) in plans.items()
        }
        for seed, future in futures.items():
            yield seed, future.result()


def run_experiment(rows, embeddings, input_identity, config, output, *, plans=None, workers=1, execution=None):
    """Write the frozen plan, evaluate its supported conditions and persist outcomes."""
    started = perf_counter()
    embeddings = np.asarray(embeddings)
    if embeddings.ndim != 2 or len(embeddings) != len(rows) or not np.isfinite(embeddings).all():
        raise ValueError("expected a finite feature matrix aligned one-to-one with traffic rows")
    supplied = plans is not None
    plans = reference_plan(rows, config) if not supplied else plans
    if set(plans) != set(config.seeds):
        raise ValueError("plan seeds differ from resolved settings")
    if supplied:
        plans = verify_supplied_plans(rows, plans, config)
    if type(workers) is not int or workers < 1:
        raise ValueError("seed workers must be a positive integer")
    workers = min(workers, len(plans))
    preflight = {str(seed): audit_plan(rows, split, cells, config)
                 for seed, (split, cells) in plans.items()}
    output = Path(output)
    execution = execution or Execution()
    requested_workers = workers
    if execution.backend == EXACT_BLOCKWISE:
        workers = 1
    executions, admission = admit_run(execution, embeddings, plans, config, output, workers=workers)
    output.mkdir(parents=True, exist_ok=False)
    version_sources = {p.name: sha256(p.read_bytes()).hexdigest()
                       for p in sorted(Path(__file__).parent.glob("*.py"))}
    manifest = {
        "settings": asdict(config),
        "attacker_selection_policy": {
            FULL_ATTACKER_PROTOCOL: FULL_ATTACK_SELECTION,
            UNRESTRICTED_ATTACKER_PROTOCOL: UNRESTRICTED_ATTACK_SELECTION,
        }.get(config.protocol, LEGACY_ATTACK_SELECTION),
        "inputs": {**input_identity, "aligned_embedding_sha256": digest_array(embeddings),
                   "row_manifest_sha256": sha256(
                       json.dumps([asdict(row) for row in rows], ensure_ascii=True).encode()
                   ).hexdigest()},
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "torch": torch.__version__, "torch_threads_per_worker": torch.get_num_threads(),
                    "seed_workers": workers,
                    "platform": platform.platform(), "source_sha256": version_sources},
        "methods": [asdict(VARIANTS[name]) for name in config.methods],
        "execution": {"declared": execution.record(), "resolved": admission, "seed_workers": workers,
                      "requested_seed_workers": requested_workers,
                      "threads": torch.get_num_threads()},
        "rdr_geometry": {"families": list(RDR_NAMES), "landmarks": 0, "knn_k": KNN_K, "lof_k": LOF_K,
                         "bandwidth": "median pairwise Euclidean distance including diagonal",
                         "covariance_regularizer": 1e-6, "minimum_scale": SCALE_FLOOR},
        "random_streams": {
            "group_split": "[seed]",
            "reference_split": f"[seed, {SEED_REFERENCE_SPLIT}]",
            "new_test_draws": f"[seed, {SEED_WINDOWS}, size, attack_count]",
            "pooled_permutation": "[seed, 1, size, window_id] shared across conditions",
            "fixed_calibration": "[seed, 2, size] shared across methods",
            "official_weights": f"[seed, {OFFICIAL_WEIGHT_STREAM}, rdr_index]",
            "paper_weights": f"[seed, {PAPER_WEIGHT_STREAM}, size]",
            "perturbation": f"[seed, {PERTURBATION_STREAM}] shared across weighting formulations",
            "engine": "PCG64 with NumPy SeedSequence",
        },
        "decision_rules": {
            "official_pooled": "strict p < alpha with plus-one Monte Carlo p-value",
            "paper_pooled": "strict above ascending rank ceil((1-alpha)*(B+1)) including observed",
            FIXED: f"{QUANTILE_METHOD} empirical quantile at 1-alpha; {FIXED_REJECTION_RULE}",
        },
        "research_endpoint": {"minimum_tpr": TPR_TARGET, "maximum_measured_fpr": FPR_TARGET},
        "draw_policy": "distinct rows within a window; dependent finite-pool resampling across windows",
        "source_independence": "available group identifiers do not establish user or campaign independence",
    }
    if config.protocol == UNRESTRICTED_ATTACKER_PROTOCOL:
        manifest["source_independence"] = (
            "cross-label source overlap is permitted; all effective row purposes and benign groups remain disjoint. "
            "This is a development-exposed reference-only study, not independent or unseen-source validation."
        )
    write_json(output / "preflight.json", preflight)
    for seed, (split, cells) in plans.items():
        seed_dir = output / f"seed_{seed}"
        seed_dir.mkdir()
        write_json(seed_dir / "split_audit.json", split.audit)
        arrays = {name: getattr(split, name)
                  for name in ("train", "calibration", "holdout", "benign_test", "attack_test")}
        design = []
        for idx, cell in enumerate(cells):
            item = {**cell_metadata(seed, cell), "reason": cell.reason}
            if cell.windows is not None:
                key = f"windows_{idx}"
                arrays[key] = cell.windows
                item.update({"array": key, "sha256": digest_array(cell.windows)})
            design.append(item)
        np.savez_compressed(seed_dir / "membership.npz", **arrays)
        write_json(seed_dir / "window_design.json", design)
    write_json(output / "lock.json", manifest)

    scores, availability, timing = [], [], {}
    for seed, (seed_scores, seed_availability, diagnostics, elapsed) in seed_results(
        embeddings, plans, config, workers, executions
    ):
        for record in (*seed_scores, *seed_availability):
            record["protocol"] = config.protocol
        scores.extend(seed_scores)
        availability.extend(seed_availability)
        timing[str(seed)] = elapsed
        write_json(output / f"seed_{seed}" / "detector.json", diagnostics)
    rates = per_seed_rates(scores, availability)
    for filename, records in (("scores.csv", scores), ("availability.csv", availability),
                              ("per_seed.csv", rates)):
        write_csv(output / filename, records,
                  fields=("protocol", "seed", "window_size", "condition", "method", "decision"))
    write_json(output / "timing.json", {"seeds": timing, "total_seconds": perf_counter() - started})
    if config.protocol in (FULL_ATTACKER_PROTOCOL, UNRESTRICTED_ATTACKER_PROTOCOL):
        from .mea_report import generate_report

        policy_note = (
            "Unrestricted evaluation preserves the legacy ordered benign allocation while making every retained attacker "
            "row eligible, including those linked to benign reference groups. This is a source-overlapping, "
            "development-exposed reference-only data-efficiency experiment, not unseen-source generalization or independent "
            "final validation. Full eligibility does not establish actual participation or improved detection power. "
            "The original group provenance, effective row purposes and overlap evidence are recorded in split_audit.json."
            if config.protocol == UNRESTRICTED_ATTACKER_PROTOCOL else
            "Full-pool evaluation preserves the legacy benign allocation and promotes only whole "
            "eligible attacker-only development groups. Mixed groups remain on their original side. "
            "Audit details and actual seed-level capacity are recorded in split_audit.json and preflight.json."
        )
        generate_report(output, comparison_notes=(
            policy_note,
            "Paper-aligned precision and sensitivity weighting require more benign calibration rows "
            "than the window size; availability is recorded separately for each condition and method.",
            "Attack-containing windows are newly sampled; this is not a paired mixed-window "
            "contrast or a matched MMD benchmark.",
        ))
    return rates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benign", type=Path, required=True)
    parser.add_argument("--attack", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    input_bank = parser.add_mutually_exclusive_group()
    input_bank.add_argument("--embedding-lock", type=Path, help="MEA protocol directory with locked BGE embeddings")
    input_bank.add_argument("--embedding-bank", type=Path, help="verified row-aligned BGE bank (aligned.npy and identity.json), no test lock")
    parser.add_argument("--encoder", default=None, help="optional BGE snapshot path for fresh encoding")
    parser.add_argument("--revision", help="Hugging Face revision for fresh encoding")
    parser.add_argument("--encoder-device", choices=("cpu", "cuda"), default="cpu",
                        help="device for fresh BGE encoding only; LOTTERY scoring stays on CPU")
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads per seed worker")
    parser.add_argument("--workers", type=int, default=1, help="number of independent seed workers")
    add_execution_arguments(parser)
    grid = parser.add_mutually_exclusive_group()
    grid.add_argument("--smoke", action="store_true", help="single-seed bounded run on the initial grid")
    grid.add_argument("--expanded", action="store_true", help="reference-only extended query-budget grid")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--full-attacker-pool", action="store_true",
                        help="opt-in expanded evaluation promoting eligible attacker-only development groups")
    selection.add_argument("--unrestricted-attacker-pool", action="store_true",
                           help="opt-in expanded evaluation of all retained attacker rows regardless of source group")
    options = parser.parse_args()
    try:
        execution = execution_from_args(options)
    except ValueError as exc:
        parser.error(str(exc))
    if min(options.threads, options.workers) < 1:
        parser.error("--threads and --workers must be positive")
    if options.full_attacker_pool and (not options.expanded or options.embedding_lock is not None):
        parser.error("--full-attacker-pool requires --expanded and is incompatible with --embedding-lock")
    if options.unrestricted_attacker_pool and (not options.expanded or options.embedding_lock is not None):
        parser.error("--unrestricted-attacker-pool requires --expanded; use --embedding-bank rather than a historical --embedding-lock")
    if (options.embedding_lock is not None or options.embedding_bank is not None) and options.encoder_device != "cpu":
        parser.error("--encoder-device cuda is only used for fresh encoding, not a locked embedding bank")
    if options.embedding_bank is not None and (options.encoder is not None or options.revision is not None):
        parser.error("--embedding-bank is incompatible with fresh encoder options")
    if options.output.exists():
        parser.error("--output must be a fresh directory")
    if options.encoder_device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment; use CUDA-enabled PyTorch or --encoder-device cpu")
    torch.set_num_threads(options.threads)
    rows = load_rows(options.benign, options.attack)
    if options.embedding_lock is not None:
        embeddings, input_identity = load_locked_embeddings(
            rows, options.embedding_lock, options.benign, options.attack
        )
    elif options.embedding_bank is not None:
        from .mea_full_pool_report import load_verified_aligned_bank

        embeddings, input_identity = load_verified_aligned_bank(rows, options.embedding_bank)
        if input_identity.get("embedding_source") != "frozen-encoder":
            parser.error("--embedding-bank requires verified frozen encoder provenance")
    else:
        embeddings, input_identity = encode_embeddings(
            rows, model_path=options.encoder, revision=options.revision, device=options.encoder_device
        )
    if options.smoke:
        config = Experiment(protocol=SMOKE_PROTOCOL, seeds=(1,), test_draws=3, permutations=39,
                            calibration_draws=39)
    elif options.expanded:
        protocol = (UNRESTRICTED_ATTACKER_PROTOCOL if options.unrestricted_attacker_pool else
                    FULL_ATTACKER_PROTOCOL if options.full_attacker_pool else EXPANDED_PROTOCOL)
        config = Experiment(protocol=protocol, sizes=EXPANDED_SIZES,
                            fractions=EXPANDED_FRACTIONS, minimum_one=True)
    else:
        config = Experiment()
    run_experiment(rows, embeddings, input_identity, config, options.output, workers=options.workers,
                   execution=execution)
    if options.expanded and not (options.full_attacker_pool or options.unrestricted_attacker_pool):
        from .mea_report import generate_report

        generate_report(options.output, comparison_notes=(
            "The Phase 1 reference-only and paired benchmarks reached no common all-seed target at "
            "200 or 500 queries. The expanded reference-only study retains the 40:10:50 benign "
            "reference allocation and uses its own protocol identity.",
            "Paper-aligned precision and sensitivity weighting require more calibration rows than "
            "the evaluated window size. Under this allocation they are unavailable at 1,500 queries. "
            "Paper-aligned equal weights remain eligible.",
            "The archived MMD comparator covers only the locked Phase 1B windows. "
            "The expanded study reports LOTTERY outcomes on its reference-only windows.",
        ))


if __name__ == "__main__":
    main()
