"""Opt-in RDR discriminability and ablation study; reuses an archived run."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from dataclasses import asdict
from hashlib import sha256
from time import perf_counter

import torch

from .mea import write_csv, write_json
from .mea_data import load_rows
from .mea_execution import EXACT_BLOCKWISE, Execution, FULL_MATRIX, add_execution_arguments, admit_run, execution_from_args
from .mea_rdr_inputs import load_verified_inputs, fit_seed, write_verified_inputs
from .mea_rdr_analysis import analyze_seed, summarize_analysis
from .mea_rdr_ablation import evaluate_ablation, configuration_records, BASELINE_METHODS
from .mea_rdr_report import read_csv, verify_controls, summarize_seed, report, equal_value


def verify_calibration(diagnostics, archived):
    for size, details in diagnostics["fixed_calibration"].items():
        old = archived["fixed_calibration"][size]
        if details.get("holdout_draw_positions_sha256") != old.get("holdout_draw_positions_sha256"):
            raise ValueError(f"Calibration draw hash mismatch: Q{size}")
        for formula, baseline in BASELINE_METHODS.items():
            new = details["methods"].get(f"all-four:{formula}")
            before = old["methods"].get(baseline)
            if new is None and before is None:
                continue
            if new is None or before is None:
                raise ValueError(f"Missing calibration evidence Q{size} {formula}")
            for field in ("threshold", "calibration_exceedance", "draw_count", "reason"):
                if not equal_value(new.get(field), before.get(field), field in ("threshold","calibration_exceedance")):
                    raise ValueError(f"Calibration mismatch Q{size} {formula} {field}")


def run_seed(inputs, seed, output, execution=None):
    started = perf_counter()
    fitted = fit_seed(inputs, seed, execution)
    analyze_seed(inputs, fitted, output / "analysis")
    scores, availability, diagnostics, timing = evaluate_ablation(fitted, inputs.config)
    expected = len(inputs.plans[seed][1]) * len(configuration_records())
    expected_keys = {(cell.size, cell.condition, r["method"], r["decision"]) for cell in inputs.plans[seed][1] for r in configuration_records()}
    actual_keys = {(r["window_size"], r["condition"], r["method"], r["decision"]) for r in availability}
    if len(availability) != expected or actual_keys != expected_keys:
        raise ValueError(f"Missing configurations for seed {seed}: expected {expected}, got {len(availability)}")
    verify_calibration(diagnostics, inputs.diagnostics[seed])
    rates, paired = summarize_seed(scores, availability, inputs.config)
    evidence = {}
    for filename, records, kwargs in (
        ("scores.csv", scores, {"window": True}),
        ("availability.csv", availability, {}),
        ("per_seed.csv", rates, {"rates": True}),
    ):
        original = (r for r in read_csv(inputs.baseline / filename) if int(r["seed"]) == seed)
        evidence[filename] = verify_controls(records, original, **kwargs)
    seed_dir = output / "ablation" / f"seed_{seed}"
    seed_dir.mkdir(parents=True)
    write_csv(seed_dir / "scores.csv", scores)
    write_csv(seed_dir / "availability.csv", availability)
    write_json(seed_dir / "decisions.json", diagnostics)
    write_json(seed_dir / "reference_fit.json", fitted.diagnostics)
    if fitted.execution is not None:
        write_json(seed_dir / "execution.json", fitted.execution)
    write_json(seed_dir / "verification.json", evidence)
    timing["total_with_analysis_and_parity_seconds"] = perf_counter() - started
    return rates, paired, evidence, timing


def run_study(inputs, output, *, workers=1, execution=None):
    """Use only verified inputs; never overwrite results or the archived controls."""
    started = perf_counter()
    output = Path(output).resolve()
    for source in (inputs.baseline, inputs.bank):
        if output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError("output must not overlap baseline or embedding bank")
    if type(workers) is not int or workers < 1:
        raise ValueError("seed workers must be a positive integer")
    locked_execution = inputs.lock.get("execution", {}).get("declared", {})
    locked_backend = locked_execution.get("backend", FULL_MATRIX)
    if execution is None:
        execution = Execution(**{key: locked_execution[key] for key in (
            "backend", "fit_rows", "score_rows", "selection_values", "ram_bytes", "disk_bytes", "scratch")
            if key in locked_execution}) if locked_execution else Execution(FULL_MATRIX)
    if execution.backend != locked_backend:
        raise ValueError(f"Study backend {execution.backend} differs from baseline backend {locked_backend}")
    requested_workers = workers
    if execution.backend == EXACT_BLOCKWISE:
        workers = 1
    executions, admission = admit_run(execution, inputs.embeddings, inputs.plans, inputs.config,
                                        output, study=True, workers=workers)
    output.mkdir(parents=True, exist_ok=False)
    try:
        write_verified_inputs(inputs, output)
        write_json(output / "configurations.json", configuration_records())
        write_json(output / "study_lock.json", {"experiment": "rdr-analysis-ablation-v1", "settings": asdict(inputs.config), "baseline": str(inputs.baseline), "bank": str(inputs.bank), "bounded_fixture": inputs.evidence["bounded_fixture"], "source_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("mea_rdr*.py")}, "workers": workers, "threads": torch.get_num_threads(),
                                                "execution": {"declared": execution.record(), "resolved": admission,
                                                              "requested_seed_workers": requested_workers}})
        (output / "analysis").mkdir(exist_ok=True)
        rates, paired, timings, checks = [], [], {}, {}
        if workers == 1:
            results = (run_seed(inputs, seed, output, executions.get(seed)) for seed in inputs.config.seeds)
            for seed, (r, p, e, t) in zip(inputs.config.seeds, results):
                rates.extend(r); paired.extend(p); checks[str(seed)] = e; timings[str(seed)] = t
        else:
            with ProcessPoolExecutor(max_workers=min(workers, len(inputs.config.seeds)),
                                     initializer=torch.set_num_threads, initargs=(torch.get_num_threads(),)) as pool:
                futures = {seed: pool.submit(run_seed, inputs, seed, output, executions.get(seed))
                           for seed in inputs.config.seeds}
                for seed, future in futures.items():
                    r,p,e,t = future.result()
                    rates.extend(r); paired.extend(p); checks[str(seed)] = e; timings[str(seed)] = t
        summarize_analysis(output / "analysis", expected_seeds=inputs.config.seeds)
        evidence = {"verified": True, "baseline": str(inputs.baseline), "bounded_fixture": inputs.evidence["bounded_fixture"],
                    "seeds": checks, "score_records": sum(e["scores.csv"] for e in checks.values()),
                    "availability_records": sum(e["availability.csv"] for e in checks.values()),
                    "rate_records": sum(e["per_seed.csv"] for e in checks.values())}
        report(output, rates, paired, inputs.config.seeds, evidence)
        write_json(output / "verification.json", evidence)
        write_json(output / "timing.json", {"seeds": timings, "total_seconds": perf_counter()-started})
        return evidence
    except Exception as exc:
        write_json(output / "verification.json", {"verified": False, "error": str(exc)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("benign", "attack", "embedding-bank", "baseline", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1)
    add_execution_arguments(parser)
    args = parser.parse_args()
    if min(args.threads, args.workers) < 1:
        parser.error("threads and workers must be positive")
    if args.output.exists():
        parser.error("output must be fresh")
    torch.set_num_threads(args.threads)
    rows = load_rows(args.benign, args.attack)
    inputs = load_verified_inputs(rows, args.embedding_bank, args.baseline)
    execution = execution_from_args(args) if args.backend else None
    run_study(inputs, args.output, workers=args.workers, execution=execution)


if __name__ == "__main__":
    main()



