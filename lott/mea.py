"""Reference-only LOTTERY experiment runner for pre-existing MEA query pools."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch

from .mea_data import draw_windows, encode_embeddings, load_locked_embeddings, load_rows, split_reference
from .mea_detector import OFFICIAL_UNWEIGHTED, ReferenceDetector, UnsupportedDetector, permutation_decision


REFERENCE_PROTOCOL = "lottery-mea-reference-only-v1"
SMOKE_PROTOCOL = "lottery-mea-smoke-v1"
INITIAL_SEEDS = (1, 20, 42)
INITIAL_SIZES = (200, 500)
INITIAL_FRACTIONS = (0.0, 0.05, 0.10)
POOLED = "pooled-permutation"


@dataclass(frozen=True)
class Experiment:
    protocol: str = REFERENCE_PROTOCOL
    seeds: tuple[int, ...] = INITIAL_SEEDS
    sizes: tuple[int, ...] = INITIAL_SIZES
    fractions: tuple[float, ...] = INITIAL_FRACTIONS
    reference_fractions: tuple[float, ...] = (0.4, 0.1, 0.5)
    test_draws: int = 200
    permutations: int = 500
    alpha: float = 0.05
    minimum_one: bool = False

    def __post_init__(self):
        for name in ("seeds", "sizes", "fractions"):
            values = getattr(self, name)
            if not values or len(values) != len(set(values)):
                raise ValueError(f"{name} must be nonempty and unique")
        if any(type(seed) is not int or seed < 0 for seed in self.seeds):
            raise ValueError("seeds must be nonnegative integers")
        if any(type(size) is not int or size < 1 for size in self.sizes):
            raise ValueError("window sizes must be positive integers")
        if 0 not in self.fractions or any(not 0 <= ratio <= 1 for ratio in self.fractions):
            raise ValueError("fractions must include benign windows and lie in [0, 1]")
        if self.test_draws < 1 or self.permutations < 1 or not 0 < self.alpha < 1:
            raise ValueError("invalid test draws, permutations, or alpha")


def digest_array(values):
    """Bind dtype, shape and ordered values to the same identity."""
    array = np.ascontiguousarray(values)
    digest = sha256(str(array.dtype).encode() + repr(array.shape).encode())
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows, fields=()):
    columns = tuple(dict.fromkeys((*fields, *(key for row in rows for key in row))))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def stream(seed, purpose, *keys):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, purpose, *keys])))


def reference_plan(rows, config):
    plans = {}
    for seed in config.seeds:
        split = split_reference(rows, seed, reference_fractions=config.reference_fractions)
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


def evaluate_seed(embeddings, split, cells, config, seed):
    """Fit strictly on benign reference partitions before scoring test rows."""
    started = perf_counter()
    timing = {}
    diagnostics = {"method": OFFICIAL_UNWEIGHTED}
    scores = []
    availability = []
    invalid = None
    try:
        fitted = ReferenceDetector.fit(embeddings[split.train], embeddings[split.calibration])
        diagnostics.update(fitted.diagnostics)
        if len(split.holdout) == 0:
            raise UnsupportedDetector("pooled permutation requires benign reference holdout rows")
        hold_scores = fitted.score(embeddings[split.holdout])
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
            invalid = str(exc)
            diagnostics["test_scoring"] = exc.diagnostics
    timing["test_score_seconds"] = perf_counter() - started - timing["fit_and_holdout_seconds"]
    evaluation_started = perf_counter()
    for cell in cells:
        identity = {**cell_metadata(seed, cell), "method": OFFICIAL_UNWEIGHTED, "decision": POOLED}
        reason = cell.reason or invalid
        availability.append({**identity, "supported": reason is None, "reason": reason})
        if reason is not None:
            continue
        for ordinal, indices in enumerate(cell.windows):
            result = permutation_decision(
                hold_scores,
                test_scores[np.searchsorted(test_indices, indices)],
                rng=stream(seed, 1, cell.size, cell.attack_count, ordinal),
                n_permutations=config.permutations,
                alpha=config.alpha,
            )
            scores.append({**identity, "window_id": ordinal, **result})
    timing["decision_seconds"] = perf_counter() - evaluation_started
    timing["total_seconds"] = perf_counter() - started
    return scores, availability, diagnostics, timing


def per_seed_rates(scores, availability, *, alpha=0.05):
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
        passed = tpr >= 0.90 and fpr <= alpha if tpr is not None and fpr is not None else None
        rates.append({**cell, "draws": len(flags), "rejects": sum(flags), "fpr": fpr,
                      "tpr": tpr, "passed_target": passed})
    return rates


def run_experiment(rows, embeddings, input_identity, config, output, *, plans=None):
    """Write the frozen plan, evaluate its supported conditions and persist outcomes."""
    started = perf_counter()
    embeddings = np.asarray(embeddings)
    if embeddings.ndim != 2 or len(embeddings) != len(rows) or not np.isfinite(embeddings).all():
        raise ValueError("expected a finite feature matrix aligned one-to-one with traffic rows")
    plans = reference_plan(rows, config) if plans is None else plans
    if set(plans) != set(config.seeds):
        raise ValueError("plan seeds differ from resolved settings")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    version_sources = {p.name: sha256(p.read_bytes()).hexdigest()
                       for p in sorted(Path(__file__).parent.glob("*.py"))}
    manifest = {
        "settings": asdict(config),
        "inputs": {**input_identity, "aligned_embedding_sha256": digest_array(embeddings),
                   "row_manifest_sha256": sha256(
                       json.dumps([asdict(row) for row in rows], ensure_ascii=True).encode()
                   ).hexdigest()},
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
                    "platform": platform.platform(), "source_sha256": version_sources},
        "random_streams": {"pooled_permutation": "PCG64 with SeedSequence([seed, 1, size, attack_count, window_id])"},
        "draw_policy": "distinct rows within a window; dependent finite-pool resampling across windows",
        "source_independence": "available group identifiers do not establish user or campaign independence",
    }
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
    for seed, (split, cells) in plans.items():
        seed_scores, seed_availability, diagnostics, elapsed = evaluate_seed(
            embeddings, split, cells, config, seed
        )
        scores.extend(seed_scores)
        availability.extend(seed_availability)
        timing[str(seed)] = elapsed
        write_json(output / f"seed_{seed}" / "detector.json", diagnostics)
    rates = per_seed_rates(scores, availability, alpha=config.alpha)
    for filename, records in (("scores.csv", scores), ("availability.csv", availability),
                              ("per_seed.csv", rates)):
        write_csv(output / filename, [{**record, "protocol": config.protocol} for record in records],
                  fields=("protocol", "seed", "window_size", "condition", "method", "decision"))
    write_json(output / "timing.json", {"seeds": timing, "total_seconds": perf_counter() - started})
    return rates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benign", type=Path, required=True)
    parser.add_argument("--attack", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--embedding-lock", type=Path, help="MEA protocol directory with locked BGE embeddings")
    parser.add_argument("--encoder", default=None, help="optional BGE snapshot path for fresh encoding")
    parser.add_argument("--revision", help="Hugging Face revision for fresh encoding")
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU worker threads")
    parser.add_argument("--smoke", action="store_true", help="single-seed bounded run on the initial grid")
    options = parser.parse_args()
    if options.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(options.threads)
    rows = load_rows(options.benign, options.attack)
    if options.embedding_lock is not None:
        embeddings, input_identity = load_locked_embeddings(
            rows, options.embedding_lock, options.benign, options.attack
        )
    else:
        embeddings, input_identity = encode_embeddings(
            rows, model_path=options.encoder, revision=options.revision
        )
    config = (Experiment(protocol=SMOKE_PROTOCOL, seeds=(1,), test_draws=3, permutations=39)
              if options.smoke else Experiment())
    run_experiment(rows, embeddings, input_identity, config, options.output)


if __name__ == "__main__":
    main()
