"""Verified archived unrestricted LOTTERY inputs and shared reference-only scores."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch

from .mea import (
    EXPANDED_FRACTIONS, EXPANDED_SIZES, FIXED, POOLED, UNRESTRICTED_ATTACKER_PROTOCOL,
    Experiment, VARIANTS, digest_array, write_json, stream, freeze_thresholds,
)
from .mea_data import (
    SEED_REFERENCE_SPLIT, SEED_WINDOWS, UNRESTRICTED_ATTACK_SELECTION, sha256_file, WindowCell,
)
from .mea_detector import KNN_K, LOF_K, RDR_NAMES, SCALE_FLOOR, ReferenceDetector
from .mea_execution import resolve_fit
from .mea_statistics import FPR_TARGET, TPR_TARGET, ScorePool, pooled_components, pooled_decision
from .mea_threshold import FIXED_REJECTION_RULE, QUANTILE_METHOD
from .mea_weights import OFFICIAL_WEIGHT_STREAM, PAPER_WEIGHT_STREAM, PERTURBATION_STREAM
from .mea_full_pool_report import CORE_SOURCES, PARTS, _require, _numeric_equal, load_verified_aligned_bank
from .mea_unrestricted_report import _canonical_plan, _config

CONTROL_METHODS = ("official-lott-unweighted", "official-lott-weighted-equal", "paper-lottery-equal")


@dataclass(frozen=True)
class VerifiedInputs:
    rows: tuple
    embeddings: np.ndarray
    config: Experiment
    baseline: Path
    bank: Path
    lock: dict
    preflight: dict
    plans: dict
    diagnostics: dict
    evidence: dict


@dataclass(frozen=True)
class SeedScores:
    seed: int
    split: object
    cells: tuple
    test_indices: np.ndarray
    test_raw: np.ndarray
    test_standardized: np.ndarray
    holdout_raw: np.ndarray
    holdout_standardized: np.ndarray
    paper_scale: np.ndarray
    diagnostics: dict
    execution: dict | None = None

    def window_scores(self, indices):
        """Look up in the full scored unique test pool; reject unknown positions."""
        indices = np.asarray(indices)
        offsets = np.searchsorted(self.test_indices, indices)
        if (offsets >= len(self.test_indices)).any() or not np.array_equal(self.test_indices[offsets], indices):
            raise ValueError("Window contains scores outside the verified test pool")
        return self.test_standardized[offsets]


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _verify_lock(lock, config, *, require_frozen):
    _require(config.protocol == UNRESTRICTED_ATTACKER_PROTOCOL, "expected unrestricted attacker protocol")
    _require(lock["attacker_selection_policy"] == UNRESTRICTED_ATTACK_SELECTION, "wrong attacker selection policy")
    _require(tuple(config.reference_fractions) == (.4, .1, .5), "reference allocation differs")
    _require(set(CONTROL_METHODS) <= set(config.methods) and set(config.decisions) == {POOLED, FIXED},
             "missing baseline controls or decisions")
    if require_frozen:
        expected = Experiment(protocol=UNRESTRICTED_ATTACKER_PROTOCOL, sizes=EXPANDED_SIZES,
                              fractions=EXPANDED_FRACTIONS, minimum_one=True)
        _require(config == expected, "not the locked complete expanded grid")
    _require(lock["rdr_geometry"] == {
        "families": list(RDR_NAMES), "landmarks": 0, "knn_k": KNN_K, "lof_k": LOF_K,
        "bandwidth": "median pairwise Euclidean distance including diagonal",
        "covariance_regularizer": 1e-6, "minimum_scale": SCALE_FLOOR,
    }, "RDR geometry differs")
    _require(lock["methods"] == [asdict(VARIANTS[name]) for name in config.methods], "baseline method identity differs")
    _require(lock["random_streams"] == {
        "group_split": "[seed]", "reference_split": f"[seed, {SEED_REFERENCE_SPLIT}]",
        "new_test_draws": f"[seed, {SEED_WINDOWS}, size, attack_count]",
        "pooled_permutation": "[seed, 1, size, window_id] shared across conditions",
        "fixed_calibration": "[seed, 2, size] shared across methods",
        "official_weights": f"[seed, {OFFICIAL_WEIGHT_STREAM}, rdr_index]",
        "paper_weights": f"[seed, {PAPER_WEIGHT_STREAM}, size]",
        "perturbation": f"[seed, {PERTURBATION_STREAM}] shared across weighting formulations",
        "engine": "PCG64 with NumPy SeedSequence",
    }, "random streams differ")
    _require(lock["decision_rules"] == {
        "official_pooled": "strict p < alpha with plus-one Monte Carlo p-value",
        "paper_pooled": "strict above ascending rank ceil((1-alpha)*(B+1)) including observed",
        FIXED: f"{QUANTILE_METHOD} empirical quantile at 1-alpha; {FIXED_REJECTION_RULE}",
    }, "decision rules differ")
    _require(lock["research_endpoint"] == {"minimum_tpr": TPR_TARGET, "maximum_measured_fpr": FPR_TARGET},
             "research endpoint differs")
    _require(lock["draw_policy"] == "distinct rows within a window; dependent finite-pool resampling across windows",
             "draw policy differs")
    runtime = {"python": platform.python_version(), "numpy": np.__version__,
               "torch": str(torch.__version__), "torch_threads_per_worker": torch.get_num_threads(),
               "platform": platform.platform()}
    for key, value in runtime.items():
        _require(lock["runtime"].get(key) == value, f"runtime {key} differs: {lock['runtime'].get(key)!r} != {value!r}")
    for name in (*CORE_SOURCES, "mea.py", "mea_data.py"):
        actual = sha256_file(Path(__file__).parent / name)
        _require(lock["runtime"]["source_sha256"].get(name) == actual, f"core source identity differs: {name}")
    return runtime


def load_verified_inputs(rows, bank_directory, baseline, *, require_frozen=True):
    """Require current rows, bank, lock, saved ordered memberships and runtime to agree.

    Synthetic archives can opt out of expanded-grid/frozen BGE checks; they
    cannot be represented as a full Model Leeching run.
    """
    rows = tuple(rows)
    baseline, bank = Path(baseline).resolve(), Path(bank_directory).resolve()
    lock = _read_json(baseline / "lock.json")
    config = _config(lock)
    runtime = _verify_lock(lock, config, require_frozen=require_frozen)
    embeddings, identity = load_verified_aligned_bank(rows, bank)
    _require(not require_frozen or identity.get("embedding_source") == "frozen-encoder",
             "expected a verified frozen BGE encoder bank")
    actual = {**identity, "aligned_embedding_sha256": digest_array(embeddings),
              "row_manifest_sha256": sha256(json.dumps([asdict(row) for row in rows],
                                                       ensure_ascii=True).encode()).hexdigest()}
    _require(lock["inputs"] == actual, "current row manifest, encoder or embedding identity differs from baseline lock")
    canonical = _canonical_plan(baseline, rows, config)
    preflight = _read_json(baseline / "preflight.json")
    plans, diagnostics, seed_evidence = {}, {}, {}
    for seed, (split, arrays, design, diagnostic) in canonical.items():
        # Canonical replay only verifies; scoring consumes the SAVED arrays.
        split = replace(split, **{name: arrays[name] for name in PARTS})
        cells = tuple(WindowCell(
            item["window_size"], item["condition"], item["requested_fraction"],
            item["attack_count"], item["actual_fraction"],
            arrays[item["array"]] if "array" in item else None, item["reason"],
        ) for item in design.values())
        for value in arrays.values():
            value.flags.writeable = False
        audit = split.audit
        expansion = audit["attacker_pool_expansion"]
        _require(audit["effective_row_purposes_disjoint"] and audit["benign_group_audit_disjoint"],
                 f"seed {seed}: row purpose or benign group overlap")
        _require(expansion["omitted_retained_attack_rows"] == 0 and
                 expansion["retained_attack_rows"] == len(split.attack_test) and
                 expansion["raw_attack_rows"] == len(split.attack_test) + sum(expansion["excluded_attack_rows_by_reason"].values()),
                 f"seed {seed}: unrestricted attacker conservation differs")
        plans[seed], diagnostics[seed] = (split, cells), diagnostic
        folder = baseline / f"seed_{seed}"
        seed_evidence[str(seed)] = {
            "array_sha256": {name: digest_array(value) for name, value in arrays.items()},
            "file_sha256": {name: sha256_file(folder / name) for name in
                            ("membership.npz", "split_audit.json", "window_design.json", "detector.json")},
            "counts": {name: len(arrays[name]) for name in PARTS},
            "cross_label_source_overlap": audit["cross_label_source_overlap"],
            "effective_row_purposes_disjoint": True, "benign_group_audit_disjoint": True,
        }
    evidence = {
        "verified_inputs": True, "bounded_fixture": not require_frozen,
        "baseline": str(baseline), "bank": str(bank), "inputs": actual, "runtime": runtime,
        "baseline_file_sha256": {name: sha256_file(baseline / name) for name in
                                 ("lock.json", "preflight.json", "scores.csv", "availability.csv", "per_seed.csv")},
        "seeds": seed_evidence,
        "limitations": lock["source_independence"],
        "reference_fit_and_window_control_verified": False,
    }
    return VerifiedInputs(rows, embeddings, config, baseline, bank, lock, preflight, plans, diagnostics, evidence)


def write_verified_inputs(inputs, output):
    """Persist evidence/ordered memberships without mutating source runs."""
    output = Path(output).resolve()
    for source in (inputs.baseline, inputs.bank):
        _require(not output.is_relative_to(source) and not source.is_relative_to(output),
                 "output must not overlap a source run or bank")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "verified_inputs"
    path.mkdir(exist_ok=False)
    write_json(path / "verification.json", inputs.evidence)
    write_json(path / "baseline_lock.json", inputs.lock)
    write_json(path / "preflight.json", inputs.preflight)
    for seed, (split, cells) in inputs.plans.items():
        folder = path / f"seed_{seed}"
        folder.mkdir()
        arrays = {name: getattr(split, name) for name in PARTS}
        for i, cell in enumerate(cells):
            if cell.windows is not None:
                arrays[f"windows_{i}"] = cell.windows
        np.savez_compressed(folder / "membership.npz", **arrays)
        write_json(folder / "split_audit.json", split.audit)
        write_json(folder / "archived_detector.json", inputs.diagnostics[seed])
        write_json(folder / "window_design.json", _read_json(inputs.baseline / f"seed_{seed}" / "window_design.json"))
    return path


def fit_seed(inputs, seed, execution=None):
    """Fit once and score each unique eligible query once, preserving sampled-test batching."""
    started = perf_counter()
    split, cells = inputs.plans[seed]
    features = inputs.embeddings
    if execution is not None:
        execution, _ = resolve_fit(execution, len(split.train), features.shape[1])
    detector = ReferenceDetector.fit(features[split.train], features[split.calibration],
                                     execution=execution, admitted=True)
    std = np.asarray(detector.diagnostics["calibration_std"])
    mu = np.asarray(detector.diagnostics["calibration_mean"])
    n = len(split.calibration)
    paper_std = std * np.sqrt(n / (n - 1))
    paper_scale = (std + SCALE_FLOOR) / paper_std
    diagnostic = {**detector.diagnostics, "paper_calibration_std": paper_std.tolist(),
                  "paper_standardization_ddof": 1}
    archived = inputs.diagnostics[seed]
    for key, value in diagnostic.items():
        _require(key in archived and _numeric_equal(value, archived[key]), f"seed {seed}: reference fit diagnostic differs: {key}")
    hold_raw = detector.raw_scores(features[split.holdout])
    test_indices = np.sort(np.r_[split.benign_test, split.attack_test])
    _require(len(test_indices) == len(np.unique(test_indices)), "duplicate eligible test row")
    required = [cell.windows.ravel() for cell in cells if cell.windows is not None]
    sampled = np.unique(np.concatenate(required)) if required else np.empty(0, dtype=np.intp)
    unsampled = np.setdiff1d(test_indices, sampled, assume_unique=True)
    raw = np.empty((len(test_indices), len(RDR_NAMES)))
    for positions in (sampled, unsampled):
        if len(positions):
            raw[np.searchsorted(test_indices, positions)] = detector.raw_scores(features[positions])
    standardized = (raw - mu) / (std + SCALE_FLOOR)
    hold_std = (hold_raw - mu) / (std + SCALE_FLOOR)
    _require(np.isfinite(standardized).all() and np.isfinite(hold_std).all(), "non-finite standardized score")
    diagnostic.update({
        "reference_fit_verified": True, "n_sampled_test_rows": len(sampled),
        "n_unsampled_eligible_test_rows": len(unsampled), "test_rows": len(test_indices),
        "score_hashes": {name: digest_array(array) for name, array in (
            ("test_indices", test_indices), ("test_raw", raw), ("test_standardized", standardized),
            ("holdout_raw", hold_raw), ("holdout_standardized", hold_std), ("paper_scale", paper_scale))},
        "fit_and_scoring_seconds": perf_counter() - started,
    })
    operational = {**execution.record(), **detector.execution} if execution is not None else None
    return SeedScores(seed, split, cells, test_indices, raw, standardized, hold_raw, hold_std,
                      paper_scale, diagnostic, operational)


def verify_calibration_draws(inputs, fitted, size, draws):
    """Confirm regenerated draw stream matches archived holdout draw membership."""
    archived = inputs.diagnostics[fitted.seed]["fixed_calibration"][str(size)]
    _require(archived.get("holdout_draw_positions_sha256") == digest_array(draws),
             f"seed {fitted.seed} Q{size}: calibration draw membership differs")


def control_records(inputs, fitted):
    """Bounded all-four reference control without learned weights."""
    config = replace(inputs.config, methods=CONTROL_METHODS)
    hold = ScorePool(fitted.holdout_standardized, paper_scale=fitted.paper_scale)
    weights = {name: (None if name == CONTROL_METHODS[0] else np.ones(len(RDR_NAMES)), None)
               for name in CONTROL_METHODS}
    diagnostics = {}
    frozen = freeze_thresholds(hold, {size: weights for size in config.sizes}, config, fitted.seed, diagnostics)
    for size in config.sizes:
        current = diagnostics["fixed_calibration"][str(size)]
        archived = inputs.diagnostics[fitted.seed]["fixed_calibration"][str(size)]
        _require(current.get("reason") == archived.get("reason") and
                 current.get("holdout_draw_positions_sha256") == archived.get("holdout_draw_positions_sha256"),
                 f"seed {fitted.seed} Q{size}: calibration membership differs")
        for method in CONTROL_METHODS:
            if method in current["methods"]:
                _require(_numeric_equal(current["methods"][method], archived["methods"][method]),
                         f"seed {fitted.seed} Q{size}: threshold diagnostic differs for {method}")
    for cell in fitted.cells:
        if cell.windows is None:
            continue
        for i, indices in enumerate(cell.windows):
            observed, null = pooled_components(hold, ScorePool(fitted.window_scores(indices), paper_scale=fitted.paper_scale),
                                               rng=stream(fitted.seed, 1, cell.size, i),
                                               n_permutations=config.permutations)
            for method in CONTROL_METHODS:
                variant, coeff = VARIANTS[method], weights[method][0]
                value = observed.statistic(variant.formula, coeff)
                base = {"seed": fitted.seed, "window_size": cell.size, "condition": cell.condition,
                        "window_id": i, "method": method}
                yield {**base, "decision": POOLED, **pooled_decision(
                    value, null.statistic(variant.formula, coeff), paper=variant.paper, alpha=config.alpha)}
                if (cell.size, method) in frozen:
                    yield {**base, "decision": FIXED, **frozen[cell.size, method].decide(value)}
