"""Evaluate LOTTERY on the verified, archived Calibration B MMD windows."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from fractions import Fraction
import json
import math
from pathlib import Path
from statistics import fmean, stdev
import sys
from time import perf_counter

import numpy as np
import torch

from .mea import Experiment, digest_array, per_seed_rates, run_experiment, write_csv, write_json
from .mea_data import (
    COMPARATOR_PROTOCOL, LABELS, WindowCell, digest, load_locked_bank, load_rows,
    normalize, sha256_file, split_reference,
)


MATCHED_PROTOCOL = "lottery-mea-matched-calibration-b-v1"
BASELINES = ("rbf", "deep_kernel")
BASELINE_DECISION = "mmd-fixed-benign-percentile"
BASELINE_PARTITIONS = ("train", "reference", "calibration", "test")
REFERENCE_REPEATS = 20
EXPERIMENT_NOTES = (
    "Both MMD methods and every LOTTERY variant share every ordered held-out window and frozen BGE bank. "
    "RBF chooses bandwidth from benign development training traffic. Deep Kernel is trained on benign "
    "and attacker development traffic; evaluation uses its final scheduled checkpoint.",
    "The MMD methods score mean unbiased MMD² over 20 resampled benign reference windows and use a "
    "separate benign calibration pool with a strict 95th-percentile rule. LOTTERY fits and calibrates "
    "on purpose-separated benign development data and uses its declared fixed or pooled rule.",
    "Paired differences describe the finite resampled windows at each method's measured benign FPR. "
    "They do not establish independent confirmation, unseen-family generalization, or population FPR.",
)


@dataclass(frozen=True)
class VerifiedComparator:
    embeddings: np.ndarray
    plans: dict
    scores: list
    provenance: dict


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _require(condition, detail):
    if not condition:
        raise ValueError(f"Incompatible Calibration B comparator: {detail}")


def _locked_path(protocol, lock, name):
    path = (protocol / name).resolve()
    _require(path.is_relative_to(protocol) and name in lock["files"], f"unbound protocol file {name}")
    _require(sha256_file(path) == lock["files"][name], f"modified protocol file {name}")
    return path


def _verify_run(root, lock, config):
    settings = lock["settings"]
    wanted = {
        "dataset": "model_leeching", "split_policy": "grouped-train-test",
        "grouped_train_fraction": 0.8, "calibration_policy": "separate-resampled",
        "seeds": list(config.seeds), "window_sizes": list(config.sizes),
        "attacker_ratios": [ratio for ratio in config.fractions if ratio],
        "test_windows": config.test_draws, "calibration_windows": config.calibration_draws,
        "target_fpr": config.alpha, "reference_repeats": REFERENCE_REPEATS, "dtype": "float64",
        "bandwidth_sample_size": 2000,
    }
    _require(all(settings.get(key) == value for key, value in wanted.items()), "settings or grid differ")
    result = _read_json(root / "results/metadata.json")
    options = _read_json(root / "results/config.json")
    run = _read_json(root / "run.json")
    _require(set(options.get("methods", [])) == set(BASELINES) and len(options["methods"]) == len(BASELINES),
             "expected RBF and Deep Kernel results")
    _require(all(options.get(key) == value for key, value in settings.items()),
             "historical result settings differ from protocol")
    _require(run.get("status") == "complete" and result.get("status") == "complete"
             and result.get("protocol") == COMPARATOR_PROTOCOL and result.get("lock_id") == lock["lock_id"]
             and result.get("dataset") == lock["dataset"] and run.get("code") == result.get("code") == lock["code"]
             and bool(lock["code"].get("git_head")) and bool(lock["code"].get("pipeline_source_sha256")),
             "run, result and protocol source identities disagree or are incomplete")
    _require(lock["dataset"].get("grouping_policy") == "id-text-attack-context", "unexpected source grouping")
    expected = {(seed, size) for seed in config.seeds for size in config.sizes}
    cases = {(item["seed"], item["window_size"]): item["draws"] for item in lock["cases"]}
    _require(set(cases) == expected and len(lock["cases"]) == len(expected), "protocol case coverage differs")
    signatures = {(item["seed"], item["window_size"]): item["draws_sha256"] for item in result["cases"]}
    _require(len(result["cases"]) == len(expected)
             and signatures == {key: lock["files"][name] for key, name in cases.items()},
             "result case bindings differ from locked draws")
    expected_seeds = {str(seed) for seed in config.seeds}
    _require(set(lock["seeds"]) == set(result["seeds"]) == expected_seeds, "seed provenance incomplete")
    return result, options, cases


def _integer_array(value, shape, capacity, purpose):
    array = np.asarray(value)
    _require(array.shape == shape and array.dtype.kind in "iu"
             and np.all((array >= 0) & (array < capacity)), f"invalid {purpose} coordinates")
    if array.shape[-1] > 1:
        _require(np.all(np.diff(np.sort(array, axis=-1), axis=-1) > 0), f"duplicate rows in {purpose}")
    return array


def _verify_pools(rows, row_to_bank, bank_size, protocol, lock, config, seed):
    prefix = f"seed_{seed}"
    pools = _read_json(_locked_path(protocol, lock, f"{prefix}/pools.json"))
    manifest = _read_json(_locked_path(protocol, lock, f"{prefix}/split_manifest.json"))
    audit = _read_json(_locked_path(protocol, lock, f"{prefix}/split_audit.json"))
    seed_meta = lock["seeds"][str(seed)]
    _require(set(pools) == set(manifest) == set(BASELINE_PARTITIONS), f"seed {seed} pool purposes differ")
    _require(audit["sizes"] == seed_meta["sizes"] and audit["group_counts"] == seed_meta["group_counts"],
             f"seed {seed} audit differs from lock")
    derived = split_reference(rows, seed, reference_fractions=config.reference_fractions)
    inverse = np.full(bank_size, -1, dtype=np.int64)
    groups = derived.audit["group_membership"]
    group_owner = np.full(len(rows), -1, dtype=np.int64)
    for number, group in enumerate(group for part in groups.values() for group in part):
        positions = np.asarray(group, dtype=np.int64)
        bank_indices = row_to_bank[positions]
        _require(np.all(bank_indices >= 0) and np.unique(bank_indices).size == len(group)
                 and np.all(inverse[bank_indices] == -1), "ambiguous retained embedding-bank mapping")
        inverse[bank_indices] = positions
        group_owner[positions] = number

    taken = np.zeros(bank_size, dtype=bool)
    owners = {}
    locked_test = {}
    for part in BASELINE_PARTITIONS:
        _require(set(pools[part]) == set(manifest[part]) == set(LABELS), f"bad {part} labels")
        size = seed_meta["sizes"][part]
        for label in LABELS:
            indices = _integer_array(pools[part][label], (size[label],), bank_size, f"{part} {label} pool")
            positions = inverse[indices]
            _require(np.all(positions >= 0) and not taken[indices].any(), "ineligible or overlapping baseline pool")
            _require(all(rows[i].label == label for i in positions), f"mislabeled {part} pool")
            expected = [{"id_sha256": digest(rows[i].id), "text_sha256": digest(normalize(rows[i].query))}
                        for i in positions]
            _require(manifest[part][label] == expected, f"seed {seed} {part} {label} identity/order differs")
            for group_id in np.unique(group_owner[positions]):
                _require(owners.setdefault(int(group_id), part) == part, "source group crosses baseline pool purposes")
            taken[indices] = True
            pools[part][label] = indices
            if part == "test":
                locked_test[label] = positions
    _require(np.array_equal(np.flatnonzero(taken), np.flatnonzero(inverse >= 0)), "baseline pools omit eligible traffic")
    _require(all(np.array_equal(locked_test[label], getattr(derived, f"{label}_test")) for label in LABELS),
             f"seed {seed} grouped test identities/order differ")
    derived.audit["tested_locked_membership"] = True
    return derived, pools, inverse


def _verify_checkpoint(result, options, lock, result_root, seed):
    directory = result_root / f"seed_{seed}"
    checkpoint_path = directory / "deep_kernel.pt"
    training_path = directory / "training.json"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    training = _read_json(training_path)
    summary = result["seeds"][str(seed)]
    config = options["training"]
    _require(checkpoint["format"] == "mea-detection-deep-v1"
             and checkpoint["lock_id"] == lock["lock_id"]
             and checkpoint["code"] == lock["code"]["pipeline_source_sha256"]
             and checkpoint["config"] == training["config"] == config
             and checkpoint["initial_base_bandwidth"] == lock["seeds"][str(seed)]["median_bandwidth"],
             f"seed {seed} frozen deep checkpoint binding differs")
    _require(config["mode"] == "pure" and training["selected_epoch"] == summary["selected_epoch"] == config["epochs"]
             and training["optimizer_steps"] == config["epochs"] * config["steps_per_epoch"]
             and training["selection"] == "final checkpoint from declared schedule",
             f"seed {seed} final checkpoint schedule differs")
    state = checkpoint["state_dict"]
    n_features = config["feature_dim"]
    hidden = config["hidden_dim"]
    expected_shapes = {"network.0.weight": (hidden, 384), "network.0.bias": (hidden,),
                       "network.2.weight": (n_features, hidden), "network.2.bias": (n_features,),
                       "log_base_bandwidth": (), "log_feature_bandwidth": (), "epsilon_logit": ()}
    _require(checkpoint["input_dim"] == 384 and set(state) == set(expected_shapes)
             and all(v.shape == expected_shapes[k] and v.dtype == torch.float64
                     and torch.isfinite(v).all().item() for k, v in state.items()),
             f"seed {seed} invalid checkpoint tensors")
    parameters = {"base_bandwidth": state["log_base_bandwidth"].exp().item(),
                  "feature_bandwidth": state["log_feature_bandwidth"].exp().item(),
                  "epsilon": state["epsilon_logit"].sigmoid().item()}
    _require(training["kernel_parameters"] == summary["kernel_parameters"]
             and all(math.isclose(v, training["kernel_parameters"][key], rel_tol=1e-12, abs_tol=1e-15)
                     for key, v in parameters.items())
             and math.isfinite(training["elapsed_seconds"]) and training["elapsed_seconds"] >= 0,
             f"seed {seed} saved kernel parameters or timing differ")
    return {"sha256": sha256_file(checkpoint_path), "training_sha256": sha256_file(training_path),
            "training_seconds": training["elapsed_seconds"], "selected_epoch": training["selected_epoch"]}


def _verify_draws(path, pools, inverse, config, size):
    with np.load(path, allow_pickle=False) as stored:
        arrays = {name: stored[name] for name in stored.files}
    cells = []
    expected = [(float(fraction), Fraction(str(fraction)) * size) for fraction in config.fractions]
    _require(all(count.denominator == 1 for _, count in expected), "non-exact requested test fraction")
    test_labels = np.zeros(len(inverse), dtype=np.int8)
    test_labels[pools["test"]["benign"]] = 1
    test_labels[pools["test"]["attack"]] = 2
    for phase, n in (("calibration", config.calibration_draws),
                     ("test", config.test_draws * len(expected))):
        positions = _integer_array(arrays[f"{phase}_indices"], (n, size), len(inverse), f"{phase} targets")
        references = _integer_array(arrays[f"{phase}_references"], (n, REFERENCE_REPEATS, size),
                                    len(inverse), f"{phase} references")
        _require(np.isin(references, pools["reference"]["benign"]).all(), "non-reference row in MMD draws")
        ratios, counts, labels = (arrays[f"{phase}_{key}"] for key in ("ratios", "counts", "splits"))
        _require(ratios.shape == counts.shape == labels.shape == (n,) and counts.dtype.kind in "iu",
                 f"bad {phase} labels")
        if phase == "calibration":
            _require(np.isin(positions, pools["calibration"]["benign"]).all()
                     and np.all(ratios == 0) and np.all(counts == 0) and np.all(labels == "heldout_benign"),
                     "MMD calibration contains ineligible draws")
            continue
        _require(np.all(test_labels[positions] > 0)
                 and np.array_equal(np.sum(test_labels[positions] == 2, axis=1), counts),
                 "test targets or labels disagree with locked source pools")
        for block, (ratio, count) in enumerate(expected):
            begin = block * config.test_draws
            section = slice(begin, begin + config.test_draws)
            name = "heldout_benign" if ratio == 0 else "attacker" if ratio == 1 else f"mixed_{ratio:g}"
            _require(np.all(ratios[section] == ratio) and np.all(counts[section] == count)
                     and np.all(labels[section] == name), "test window order, count or condition differs")
            cell = WindowCell(size, f"{ratio:.15g}", ratio, int(count), float(count) / size,
                              inverse[positions[section]], None)
            cells.append(cell)
    return tuple(cells), arrays


def _score_index(path, count):
    entries = _read_csv(path)
    scores = {(row["method"], int(row["window_id"])): row for row in entries}
    _require(set(scores) == {(method, i) for method in BASELINES for i in range(count)}
             and len(entries) == len(scores), f"duplicates or missing score rows in {path.name}")
    return scores


def _verify_scores(result_root, lock, cases, config, seed, size, cells, arrays):
    directory = result_root / f"seed_{seed}/window_{size}"
    archived = _read_json(directory / "metadata.json")
    draws = cases[seed, size]
    _require(archived["locked_draws"] == draws and archived["draws_sha256"] == lock["files"][draws]
             and math.isfinite(archived["elapsed_seconds"]) and archived["elapsed_seconds"] >= 0,
             f"seed {seed} size {size} score/window binding differs")
    calibration_path, scores_path = directory / "calibration_scores.csv", directory / "scores.csv"
    calibration = _score_index(calibration_path, config.calibration_draws)
    scores = _score_index(scores_path, config.test_draws * len(cells))
    verified, summaries = [], {}
    for method in BASELINES:
        cal_rows = [calibration[method, i] for i in range(config.calibration_draws)]
        null = np.asarray([float(row["score"]) for row in cal_rows])
        _require(np.isfinite(null).all(), "non-finite archived calibration score")
        threshold = float(np.quantile(null, 1 - config.alpha, method="higher"))
        _require(threshold == archived["thresholds"][method]
                 and all(float(row["threshold"]) == threshold for row in cal_rows),
                 "archived threshold differs from benign percentile")
        for block, cell in enumerate(cells):
            alerts = 0
            for ordinal in range(config.test_draws):
                global_id = block * config.test_draws + ordinal
                row = scores[method, global_id]
                value = float(row["score"])
                p_value = float(row["p_value"])
                rejected = int(row["suspicious"])
                _require(row["split"] == arrays["test_splits"][global_id]
                         and int(row["window_size"]) == size and int(row["attacker_count"]) == cell.attack_count
                         and float(row["requested_ratio"]) == cell.requested_fraction
                         and float(row["actual_ratio"]) == cell.actual_fraction,
                         "archived score label, row order or composition differs")
                _require(math.isfinite(value) and float(row["threshold"]) == threshold
                         and rejected == (value > threshold)
                         and p_value == (1 + np.count_nonzero(null >= value)) / (len(null) + 1),
                         "archived score, decision or p-value inconsistent with calibration")
                alerts += rejected
                verified.append({
                    "protocol": COMPARATOR_PROTOCOL, "seed": seed, "window_size": size,
                    "condition": cell.condition, "requested_fraction": cell.requested_fraction,
                    "actual_fraction": cell.actual_fraction, "attack_count": cell.attack_count,
                    "window_id": ordinal, "comparator_window_id": global_id, "method": method,
                    "decision": BASELINE_DECISION, "statistic": value, "threshold": threshold,
                    "p_value": p_value, "reject": bool(rejected),
                    "window_indices_sha256": digest_array(cell.windows[ordinal]),
                })
            summaries[method, seed, size, row["split"]] = alerts
    return verified, summaries, {
        "draws_sha256": archived["draws_sha256"], "scores_sha256": sha256_file(scores_path),
        "calibration_scores_sha256": sha256_file(calibration_path),
        "metadata_sha256": sha256_file(directory / "metadata.json"),
        "evaluation_seconds_both_methods": archived["elapsed_seconds"],
        "test_membership_bank_sha256": digest_array(arrays["test_indices"]),
    }


def verify_comparator(rows, comparator, config, *, benign_path=None, attack_path=None):
    """Check historical evidence and consume its exact windows without fitting the baselines."""
    root = Path(comparator).resolve()
    protocol = root / "protocol"
    bank, provenance, row_to_bank = load_locked_bank(rows, protocol, benign_path, attack_path)
    lock = _read_json(protocol / "lock.json")
    _require(lock["lock_id"] == provenance["source_lock_id"], "protocol changed between reads")
    result, options, cases = _verify_run(root, lock, config)
    result_root = root / "results"
    plans, scores, summaries, case_evidence, checkpoints = {}, [], {}, {}, {}
    for seed in config.seeds:
        split, pools, inverse = _verify_pools(rows, row_to_bank, len(bank), protocol, lock, config, seed)
        checkpoints[str(seed)] = _verify_checkpoint(result, options, lock, result_root, seed)
        seed_cells = []
        for size in config.sizes:
            draw_path = _locked_path(protocol, lock, cases[seed, size])
            cells, arrays = _verify_draws(draw_path, pools, inverse, config, size)
            records, counts, evidence = _verify_scores(result_root, lock, cases, config, seed, size, cells, arrays)
            seed_cells.extend(cells)
            scores.extend(records)
            summaries.update(counts)
            case_evidence[f"{seed}/{size}"] = evidence
        plans[seed] = (split, tuple(seed_cells))
    summary_path = result_root / "summary.csv"
    summary_rows = _read_csv(summary_path)
    _require(len(summary_rows) == len(summaries), "archived summary coverage differs")
    for row in summary_rows:
        key = (row["method"], int(row["seed"]), int(row["window_size"]), row["split"])
        count = summaries.pop(key, None)
        _require(count is not None and row["dataset"] == "model_leeching"
                 and int(row["windows"]) == config.test_draws and int(row["alerts"]) == count
                 and float(row["detection_rate"]) == count / config.test_draws,
                 "archived summary differs from audited outcomes")
    _require(math.isfinite(result["elapsed_seconds"]) and result["elapsed_seconds"] >= 0,
             "invalid archived baseline timing")
    bank_by_text = {normalize(row.query): int(index) for row, index in zip(rows, row_to_bank) if index >= 0}
    for index in np.flatnonzero(row_to_bank < 0):
        substitute = bank_by_text.get(normalize(rows[index].query))
        _require(substitute is not None, "discarded query lacks a genuine canonical feature vector")
        row_to_bank[index] = substitute
    return VerifiedComparator(bank[row_to_bank], plans, scores, {
        **provenance, "comparator_variant": root.name, "baseline_code": result["code"],
        "baseline_software": result["software"], "baseline_configuration": options,
        "baseline_total_seconds": result["elapsed_seconds"], "checkpoints": checkpoints,
        "baseline_cases": case_evidence, "baseline_summary_sha256": sha256_file(summary_path),
        "baseline_run_metadata_sha256": sha256_file(result_root / "metadata.json"),
        "baseline_config_sha256": sha256_file(result_root / "config.json"),
        "baseline_provenance": "structural validation against archived draw and checkpoint bindings",
    })


def replay_baseline_scores(verified, comparator, source_checkout, config):
    """Use the sibling checkout's detector APIs to replay a fixed subset on CPU."""
    checkout = Path(source_checkout).resolve()
    root = Path(comparator).resolve()
    started = perf_counter()
    sys.path.insert(0, str(checkout))
    try:
        from mea_detection.detection.kernels.deep import DeepKernelMMD
        from mea_detection.detection.mmd import MMDDetector
    finally:
        sys.path.pop(0)
    replay_paths = ("detection/mmd.py", "detection/kernels/fixed.py", "detection/kernels/deep.py")
    source_hashes = {name: sha256_file(checkout / "mea_detection" / name) for name in replay_paths}
    _require(Path(sys.modules[DeepKernelMMD.__module__].__file__).resolve().is_relative_to(checkout)
             and Path(sys.modules[MMDDetector.__module__].__file__).resolve().is_relative_to(checkout),
             "replay modules do not come from the selected sibling checkout")
    protocol = root / "protocol"
    lock = _read_json(protocol / "lock.json")
    _require(lock["lock_id"] == verified.provenance["source_lock_id"], "replay lock changed")
    bank = torch.as_tensor(np.load(_locked_path(protocol, lock, "embeddings.npy"), allow_pickle=False),
                           dtype=torch.float64)
    cases = {(c["seed"], c["window_size"]): c["draws"] for c in lock["cases"]}
    replays = []
    for seed in config.seeds:
        case_root = root / "results" / f"seed_{seed}"
        checkpoint_path = case_root / "deep_kernel.pt"
        _require(sha256_file(checkpoint_path) == verified.provenance["checkpoints"][str(seed)]["sha256"],
                 "checkpoint changed after verification")
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        deep = DeepKernelMMD(ckpt["input_dim"], ckpt["initial_base_bandwidth"],
                             ckpt["config"]["hidden_dim"], ckpt["config"]["feature_dim"]).to(dtype=torch.float64)
        deep.load_state_dict(ckpt["state_dict"])
        detectors = {"rbf": MMDDetector((lock["seeds"][str(seed)]["median_bandwidth"],)),
                     "deep_kernel": deep.eval().requires_grad_(False)}
        for size in config.sizes:
            with np.load(_locked_path(protocol, lock, cases[seed, size]), allow_pickle=False) as stored:
                arrays = {name: stored[name] for name in stored.files}
            for phase, archival_name, count in (("calibration", "calibration_scores.csv", config.calibration_draws),
                                                 ("test", "scores.csv", config.test_draws)):
                source = case_root / f"window_{size}" / archival_name
                field = "calibration_scores_sha256" if phase == "calibration" else "scores_sha256"
                _require(sha256_file(source) == verified.provenance["baseline_cases"][f"{seed}/{size}"][field],
                         "archived score file changed after verification")
                n_conditions = len(config.fractions) if phase == "test" else 1
                archived = _score_index(source, count * n_conditions)
                picks = sorted({block * count + i for block in range(n_conditions)
                                for i in (0, count // 2, count - 1)})
                for method, detector in detectors.items():
                    for i in picks:
                        value = detector.score(bank, bank[arrays[f"{phase}_indices"][i]],
                                               torch.as_tensor(arrays[f"{phase}_references"][i]))
                        prior = float(archived[method, i]["score"])
                        discrepancy = abs(value - prior)
                        _require(discrepancy <= 1e-12, f"{method} replay differs at {seed}/{size}/{phase}/{i}")
                        replays.append({"seed": seed, "window_size": size, "phase": phase,
                                        "method": method, "comparator_window_id": i, "archive_score": prior,
                                        "replayed_score": value, "absolute_error": discrepancy})
    return {
        "mode": "representative CPU scoring replay with archived checkpoint; no baseline retraining",
        "source_files_sha256": source_hashes, "rows": len(replays), "max_absolute_error": max(
            record["absolute_error"] for record in replays
        ), "absolute_tolerance": 1e-12, "elapsed_seconds": perf_counter() - started,
        "torch": torch.__version__, "torch_threads": torch.get_num_threads(), "scores": replays,
    }


def _lottery_results(output, seeds):
    memberships = {}
    for seed in seeds:
        directory = output / f"seed_{seed}"
        design = _read_json(directory / "window_design.json")
        with np.load(directory / "membership.npz", allow_pickle=False) as stored:
            for cell in design:
                if "array" not in cell:
                    continue
                windows = stored[cell["array"]]
                _require(digest_array(windows) == cell["sha256"], "stored LOTTERY window design changed")
                for ordinal, window in enumerate(windows):
                    memberships[seed, cell["window_size"], cell["condition"], ordinal] = digest_array(window)
    for row in _read_csv(output / "scores.csv"):
        for name in ("seed", "window_size", "window_id", "attack_count"):
            row[name] = int(row[name])
        for name in ("statistic", "p_value", "threshold", "requested_fraction", "actual_fraction"):
            row[name] = float(row[name]) if row.get(name) else None
        _require(row["reject"] in ("True", "False"), "invalid LOTTERY decision field")
        row["reject"] = row["reject"] == "True"
        key = tuple(row[field] for field in ("seed", "window_size", "condition", "window_id"))
        row["window_indices_sha256"] = memberships.get(key)
        yield row


def pair_scores(lottery, baseline):
    """Join exact target windows using condition-local IDs and verified membership."""
    def key(row):
        return tuple(row[name] for name in ("seed", "window_size", "condition", "window_id"))

    archived = {(key(row), row["method"]): row for row in baseline}
    _require(len(archived) == len(baseline), "duplicate baseline window result")
    seen = set()
    paired = []
    for row in lottery:
        identity = (*key(row), row["method"], row["decision"])
        _require(identity not in seen, "duplicate LOTTERY window result")
        seen.add(identity)
        for method in BASELINES:
            prior = archived.get((key(row), method))
            _require(prior is not None and all(row[name] == prior[name] for name in
                                              ("attack_count", "actual_fraction", "requested_fraction",
                                               "window_indices_sha256")),
                     "LOTTERY result has no exact paired baseline target")
            paired.append({
                "protocol": row["protocol"], "baseline_protocol": prior["protocol"],
                "seed": row["seed"], "window_size": row["window_size"], "condition": row["condition"],
                "requested_fraction": row["requested_fraction"], "actual_fraction": row["actual_fraction"],
                "attack_count": row["attack_count"], "window_id": row["window_id"],
                "comparator_window_id": prior["comparator_window_id"],
                "window_indices_sha256": prior["window_indices_sha256"],
                "method": row["method"], "decision": row["decision"],
                "baseline_method": method, "baseline_decision": prior["decision"],
                "lottery_statistic": row["statistic"], "lottery_threshold": row["threshold"],
                "lottery_p_value": row["p_value"], "lottery_reject": row["reject"],
                "baseline_statistic": prior["statistic"], "baseline_threshold": prior["threshold"],
                "baseline_p_value": prior["p_value"], "baseline_reject": prior["reject"],
                "reject_difference": int(row["reject"]) - int(prior["reject"]),
            })
    return paired


def _paired_rates(paired):
    names = ("protocol", "baseline_protocol", "seed", "window_size", "condition",
             "method", "decision", "baseline_method", "baseline_decision")
    buckets = defaultdict(list)
    for row in paired:
        buckets[tuple(row[name] for name in names)].append(row)
    rates = []
    for key, records in sorted(buckets.items()):
        background = buckets.get((*key[:4], "0", *key[5:]), [])
        rate = {
            **dict(zip(names, key)), "paired_windows": len(records),
            "requested_fraction": records[0]["requested_fraction"],
            "actual_fraction": records[0]["actual_fraction"], "attack_count": records[0]["attack_count"],
            "lottery_only": sum(r["reject_difference"] == 1 for r in records),
            "baseline_only": sum(r["reject_difference"] == -1 for r in records),
            "lottery_fpr": fmean(r["lottery_reject"] for r in background) if background else None,
            "baseline_fpr": fmean(r["baseline_reject"] for r in background) if background else None,
            "fpr_difference": fmean(r["reject_difference"] for r in background) if background else None,
        }
        if records[0]["attack_count"]:
            rate.update(lottery_tpr=fmean(r["lottery_reject"] for r in records),
                        baseline_tpr=fmean(r["baseline_reject"] for r in records),
                        tpr_difference=fmean(r["reject_difference"] for r in records))
        rates.append(rate)
    groups = defaultdict(list)
    for row in rates:
        groups[tuple(row[name] for name in names if name != "seed")].append(row)
    overall = []
    for key, records in sorted(groups.items()):
        entry = {**dict(zip((name for name in names if name != "seed"), key)),
                 "n_seeds": len(records), "actual_fraction": records[0]["actual_fraction"]}
        for field in ("lottery_fpr", "baseline_fpr", "fpr_difference", "lottery_tpr", "baseline_tpr", "tpr_difference"):
            values = [row[field] for row in records if row.get(field) is not None]
            entry[f"{field}_mean"] = fmean(values) if values else None
            entry[f"{field}_sd"] = stdev(values) if len(values) > 1 else None
            entry[f"{field}_seed_count"] = len(values)
        overall.append(entry)
    return rates, overall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benign", type=Path, required=True)
    parser.add_argument("--attack", type=Path, required=True)
    parser.add_argument("--comparator", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU worker threads")
    parser.add_argument("--replay-source", type=Path, help="sibling MMD checkout for representative CPU scoring replay")
    parser.add_argument("--verify-only", action="store_true", help="verify historical evidence without evaluating LOTTERY")
    options = parser.parse_args()
    if options.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(options.threads)
    config = Experiment(protocol=MATCHED_PROTOCOL)
    try:
        rows = load_rows(options.benign, options.attack)
        verified = verify_comparator(rows, options.comparator, config,
                                     benign_path=options.benign, attack_path=options.attack)
        replay = None
        if options.replay_source:
            replay = replay_baseline_scores(verified, options.comparator, options.replay_source, config)
            verified.provenance["baseline_replay"] = {k: v for k, v in replay.items() if k != "scores"}
    except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError) as exc:
        parser.exit(2, f"Calibration B verification failed. No matched outputs created. {exc}\n"
                    "Use a fresh shared baseline run and verify its new lock before any matched claim.\n")
    if options.verify_only:
        options.output.mkdir(parents=True, exist_ok=False)
        write_json(options.output / "baseline_verification.json", verified.provenance)
        if replay:
            write_json(options.output / "baseline_replay.json", replay)
        return
    from .mea_report import generate_report

    output = options.output
    run_experiment(rows, verified.embeddings, verified.provenance, config, output, plans=verified.plans)
    write_json(output / "baseline_verification.json", verified.provenance)
    if replay:
        write_json(output / "baseline_replay.json", replay)
    write_csv(output / "baseline_scores.csv", verified.scores)
    paired = pair_scores(_lottery_results(output, config.seeds), verified.scores)
    rates, overall = _paired_rates(paired)
    write_csv(output / "paired_windows.csv", paired)
    write_csv(output / "paired_per_seed.csv", rates)
    write_csv(output / "paired_overall.csv", overall)
    fields = ("protocol", "seed", "window_size", "condition", "requested_fraction", "actual_fraction",
              "attack_count", "method", "decision")
    availability = {
        tuple(row[field] for field in fields): {**{field: row[field] for field in fields},
                                               "supported": True, "reason": ""}
        for row in verified.scores
    }
    baseline_rates = per_seed_rates(verified.scores, list(availability.values()))
    report = generate_report(output, extra_rates=baseline_rates, comparison_notes=EXPERIMENT_NOTES)
    report_path = report / "REPORT.md"
    with report_path.open("a", encoding="utf-8") as handle:
        handle.write(
            "\n## Paired outcomes\n\n"
            "Differences are LOTTERY minus MMD. The paired CSVs include measured FPR "
            "beside TPR differences and retain discordant decisions by seed and condition.\n\n"
            "- [Paired seed means and sample standard deviations](../paired_overall.csv)\n"
            "- [Paired per-seed rates and disagreement counts](../paired_per_seed.csv)\n"
            "- [Paired per-window scores and decisions](../paired_windows.csv)\n"
            "- [Verified historical baseline decisions](../baseline_scores.csv)\n"
            "- [Calibration B provenance and timings](../baseline_verification.json)\n"
        )
        if replay:
            handle.write("- [Representative CPU score replay](../baseline_replay.json)\n")


if __name__ == "__main__":
    main()
