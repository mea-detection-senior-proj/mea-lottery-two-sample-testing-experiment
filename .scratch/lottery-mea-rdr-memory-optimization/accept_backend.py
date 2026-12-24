"""Record the release gate from both real transitions and matched benchmarks."""
import argparse
import json
from pathlib import Path
import sys

from capture_controls import DATASETS, REPO, RUNS

sys.path.insert(0, str(REPO))

from lott.mea import write_json
from lott.mea_backend_parity import compare_csv, compare_json, require, verify_query_hashes
from lott.mea_data import sha256_file
from lott.mea_execution import DEFAULT_BACKEND, DEFAULT_FIT_ROWS, EXACT_BLOCKWISE, FULL_MATRIX


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reference(path):
    return {"path": str(path.resolve()), "sha256": sha256_file(path)}


def verify_full_replay(dataset, root):
    _, baseline, study = DATASETS[dataset]
    old_baseline, old_study = RUNS / baseline, RUNS / study
    fresh_baseline, fresh_study = root / "baseline", root / "study"
    evidence = {"records": 0, "max_absolute_deviation": 0., "max_relative_deviation": 0.}
    before, after = (read(path / "lock.json") for path in (old_baseline, fresh_baseline))
    for key in before.keys() - {"runtime", "execution"}:
        require(before[key] == after.get(key), f"{dataset}: full-matrix baseline lock differs at {key}")
    for key in before["runtime"].keys() - {"seed_workers", "source_sha256"}:
        require(before["runtime"][key] == after["runtime"].get(key), f"{dataset}: full-matrix runtime differs at {key}")
    require(after["execution"]["declared"]["backend"] == FULL_MATRIX, f"{dataset}: wrong replay backend")
    baseline_files = ("scores.csv", "availability.csv", "per_seed.csv", "report/minimum_windows.csv")
    study_files = sorted(str(p.relative_to(old_study)) for p in old_study.rglob("*.csv"))
    for a, b, names in ((old_baseline, fresh_baseline, baseline_files), (old_study, fresh_study, study_files)):
        for name in names:
            compare_csv(a / name, b / name, evidence)
    for seed in before["settings"]["seeds"]:
        folder = f"seed_{seed}"
        for name in ("window_design.json", "split_audit.json"):
            require(sha256_file(old_baseline / folder / name) == sha256_file(fresh_baseline / folder / name),
                    f"{dataset}: full-matrix replay {folder}/{name} differs")
        compare_json(read(old_baseline / folder / "detector.json"), read(fresh_baseline / folder / "detector.json"),
                     f"{dataset}/{folder}/detector", evidence)
        archive, replay = [read(path / "ablation" / folder / "reference_fit.json")
                           for path in (old_study, fresh_study)]
        for path, fit in ((old_study, archive), (fresh_study, replay)):
            verify_query_hashes(path, seed, fit)
            fit.pop("fit_and_scoring_seconds")
        compare_json(archive, replay, f"{dataset}/{folder}/reference_fit", evidence)
    require(read(fresh_study / "verification.json")["verified"], f"{dataset}: replay study failed validation")
    return evidence


def evaluate(dataset, root, full_control=None):
    transition_path, benchmark_path = root / "transition.json", root / "benchmark.json"
    transition, benchmark = read(transition_path), read(benchmark_path)
    require(transition["verified"] and benchmark["fit_memory_improved"],
            f"{dataset}: numerical parity or fitting memory gate unsatisfied")
    full_control = full_control or root / FULL_MATRIX
    replay = verify_full_replay(dataset, full_control)
    measurements = {}
    for backend in (FULL_MATRIX, EXACT_BLOCKWISE):
        measurements[backend] = {}
        for stage in ("fit", "baseline", "study"):
            run = full_control if backend == FULL_MATRIX else root / backend
            path = run / f"{stage}.measurement.json"
            record = read(path)
            require(record["exit_code"] == 0 and record["scratch_cleaned"] and
                    record["sampled_tree_peak_resident_bytes"],
                    f"{dataset}: incomplete resource evidence for {backend}/{stage}")
            measurements[backend][stage] = {**reference(path), **{name: record[name] for name in (
                "sampled_tree_peak_resident_bytes", "sampled_scratch_peak_bytes", "wall_seconds")}}
    return {"transition": reference(transition_path), "benchmark": reference(benchmark_path),
            "full_replay": replay, "maximum_absolute_deviation": transition["max_absolute_deviation"],
            "fit_memory_reduction_bytes": benchmark["reduction_bytes"],
            "fit_memory_reduction_fraction": benchmark["relative_reduction"],
            "measurements": measurements}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-leeching", type=Path, required=True)
    parser.add_argument("--meaeq-sst2", type=Path, required=True)
    parser.add_argument("--model-leeching-control", type=Path)
    parser.add_argument("--meaeq-sst2-control", type=Path)
    parser.add_argument("--regression", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--promoted", action="store_true")
    parser.add_argument("--eligible-record", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Gate record requires a fresh destination")
    result = {"eligible": False, "promoted": False, "datasets": {}}
    try:
        require("\nOK\n" in args.regression.read_text(encoding="utf-8", errors="replace"),
                "Complete regression output does not report success")
        result["regression"] = reference(args.regression)
        if args.eligible_record:
            prior = read(args.eligible_record)
            require(prior["eligible"] is True and prior["promoted"] is False, "Pre-promotion gate was not satisfied")
            require(set(prior["datasets"]) == set(DATASETS), "Pre-promotion gate lacks a validation dataset")
            for dataset, path in (("model_leeching", args.model_leeching), ("Meaeq_SST-2", args.meaeq_sst2)):
                entry = prior["datasets"][dataset]
                for name in ("transition", "benchmark"):
                    require(entry[name] == reference(path / f"{name}.json"), f"{dataset}: {name} evidence differs")
                for stages in entry["measurements"].values():
                    for record in stages.values():
                        require(sha256_file(Path(record["path"])) == record["sha256"], "Measured evidence differs")
                result["datasets"][dataset] = entry
            result["eligible_record"] = reference(args.eligible_record)
        else:
            for dataset, path, control in (
                ("model_leeching", args.model_leeching, args.model_leeching_control),
                ("Meaeq_SST-2", args.meaeq_sst2, args.meaeq_sst2_control),
            ):
                result["datasets"][dataset] = evaluate(dataset, path.resolve(), control.resolve() if control else None)
        result["eligible"] = True
        if args.promoted:
            require(DEFAULT_BACKEND == EXACT_BLOCKWISE, "Declared default is not exact-blockwise")
            result["default"] = {"backend": DEFAULT_BACKEND, "fit_rows": DEFAULT_FIT_ROWS}
            result["release_source_sha256"] = {p.name: sha256_file(p) for p in sorted((REPO / "lott").glob("*.py"))}
            result["promoted"] = True
    except (ValueError, OSError, KeyError) as error:
        result["blocker"] = str(error)
        raise
    finally:
        write_json(args.output, result)


if __name__ == "__main__":
    main()
