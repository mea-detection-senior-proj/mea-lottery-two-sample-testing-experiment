"""Capture and verify the byte identities of the archived full-matrix controls."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / ".scratch/lottery-mea/runs"
DATASETS = {
    "model_leeching": (
        "model_leeching_aligned_bank_full_pool_v1",
        "model_leeching_unrestricted_pool_v1",
        "model_leeching_rdr_analysis_ablation_v1",
    ),
    "Meaeq_SST-2": (
        "meaeq_aligned_bank_full_pool_v1",
        "meaeq_sst2_unrestricted_pool_rdr_v1",
        "multi_dataset_rdr_v1/Meaeq_SST-2/ablation",
    ),
}


def main(output, model_leeching_report, source_root, allow_report_exception):
    output.mkdir(parents=True, exist_ok=False)
    incomplete = []
    for dataset in DATASETS:
        target = output / dataset
        snapshot = target / "source"
        source = source_root / dataset / "source" if source_root else REPO
        shutil.copytree(source / "lott", snapshot / "lott", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(source / "tests", snapshot / "tests", ignore=shutil.ignore_patterns("__pycache__"))
        if dataset == "model_leeching":
            # Restore the wording and trailing line from the original study run.
            # The strict source check below verifies the reconstructed bytes.
            report = snapshot / "lott/mea_rdr_report.py"
            current = b'f"Scope: locked full evaluation against {Path(verification[\'baseline\']).name}."'
            contents = report.read_bytes()
            if current in contents:
                report.write_bytes(contents.replace(current, b'"Scope: locked full Model Leeching evaluation."')
                                   .removesuffix(b"\r\n"))
            if model_leeching_report is not None:
                historical = model_leeching_report.read_bytes()
                baseline = RUNS / DATASETS[dataset][1] / "lock.json"
                lock = json.loads(baseline.read_text(encoding="utf-8"))
                expected = lock["runtime"]["source_sha256"]["mea_unrestricted_report.py"]
                if sha256(historical).hexdigest() != expected:
                    raise ValueError("Supplied baseline report source does not match the Model Leeching lock")
                # The later study used the updated unrestricted report.
                original = target / "baseline-source"
                shutil.copytree(snapshot / "lott", original / "lott")
                (original / "lott/mea_unrestricted_report.py").write_bytes(historical)
                source_names = set(lock["runtime"]["source_sha256"])
                for source in (original / "lott").glob("*.py"):
                    if source.name not in source_names:
                        source.unlink()
        command = [sys.executable, str(Path(__file__).resolve()), "--verify", dataset, str(target)]
        environment = {**os.environ, "PYTHONPATH": str(snapshot), "PYTHONDONTWRITEBYTECODE": "1"}
        subprocess.run(command, cwd=snapshot, env=environment, check=True)
        result = json.loads((target / "inventory.json").read_text(encoding="utf-8"))
        differences = result["baseline_source_differences"]
        approved = allow_report_exception and dataset == "model_leeching" and differences == {
            "mea_unrestricted_report.py": {
                "archived": "21b950b41927527bd572e143743cb7a396b9a253303d5d009e3ef69cc108a928",
                "snapshot": "893de188bd46f8cafccb289c411b3c430710c2906239ff457d22b9265be99658",
            }
        }
        if differences and not approved:
            incomplete.append(dataset)
    if incomplete:
        raise SystemExit(f"Incomplete historical baseline source evidence for {', '.join(incomplete)}")


def verify(dataset, target):
    from importlib.metadata import distributions

    import numpy as np
    import torch

    from lott.mea import digest_array, stream
    from lott.mea_data import load_rows, sha256_file
    from lott.mea_detector import sample_subsets
    from lott.mea_full_pool_report import _numeric_equal, _read_run_rates
    from lott.mea_rdr_analysis import _inventory, _score_rows
    from lott.mea_rdr_inputs import fit_seed, load_verified_inputs, verify_calibration_draws
    from lott.mea_unrestricted_report import _canonical_plan

    torch.set_num_threads(4)
    bank, baseline, study = (RUNS / name for name in DATASETS[dataset])
    dataset_root = REPO / "data" / dataset
    benign = dataset_root / "normal/queries.jsonl"
    attack = dataset_root / "attacker/queries.jsonl"
    rows = load_rows(benign, attack)
    inputs = load_verified_inputs(rows, bank, baseline)

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    def require(condition, description):
        if not condition:
            raise ValueError(f"{dataset}: {description}")

    source = {path.name: sha256_file(path) for path in Path("lott").glob("*.py")}
    study_lock = read(study / "study_lock.json")
    verification = read(study / "verification.json")
    require(verification["verified"] is True and not verification["bounded_fixture"], "study completion evidence")
    require(Path(study_lock["baseline"]).resolve() == baseline and Path(study_lock["bank"]).resolve() == bank,
            "study input paths")
    require(study_lock["settings"] == inputs.lock["settings"], "study settings")
    require(study_lock["threads"] == torch.get_num_threads(), "study thread count")
    for name, digest in study_lock["source_sha256"].items():
        require(source.get(name) == digest, f"study source hash for {name}")

    baseline_directory = target / "baseline-source/lott"
    baseline_source = ({path.name: sha256_file(path) for path in baseline_directory.glob("*.py")}
                       if baseline_directory.is_dir() else source)
    baseline_differences = {name: {"archived": digest, "snapshot": baseline_source.get(name)}
                            for name, digest in inputs.lock["runtime"]["source_sha256"].items()
                            if baseline_source.get(name) != digest}
    require(not baseline_differences.keys() - {"mea_unrestricted_report.py"}, "baseline source differs")
    require(read(study / "verified_inputs/baseline_lock.json") == inputs.lock, "study baseline lock")
    archived_inputs = read(study / "verified_inputs/verification.json")
    for key in ("inputs", "runtime", "baseline_file_sha256", "seeds"):
        require(archived_inputs[key] == inputs.evidence[key], f"verified archive input {key}")

    plans = _canonical_plan(baseline, rows, inputs.config)
    rates, _ = _read_run_rates(baseline, inputs.lock, plans, ())
    configurations = read(study / "configurations.json")
    identities = {(item["method"], item["decision"]) for item in configurations}
    require(len(configurations) == len(identities) == 54, "54 unique configurations")

    def table(path):
        with path.open(encoding="utf-8", newline="") as stream:
            yield from csv.DictReader(stream)

    study_counts = {}
    for seed, (_, cells) in inputs.plans.items():
        family = study / "ablation" / f"seed_{seed}"
        expected = {(str(cell.size), cell.condition, *identity) for cell in cells for identity in identities}
        records = list(table(family / "availability.csv"))
        availability = {(r["window_size"], r["condition"], r["method"], r["decision"]): r
                        for r in records}
        require(len(records) == len(availability) and availability.keys() == expected,
                f"seed {seed} availability identities")
        observed = set()
        for row in table(family / "scores.csv"):
            key = tuple(row[field] for field in ("window_size", "condition", "method", "decision"))
            require(int(row["seed"]) == seed and key in expected and availability[key]["supported"] == "True",
                    f"seed {seed} score identity {key}")
            ordinal = int(row["window_id"])
            require(0 <= ordinal < inputs.config.test_draws and (*key, ordinal) not in observed,
                    f"seed {seed} window ordinal {key} {ordinal}")
            observed.add((*key, ordinal))
        require(len(observed) == sum(r["supported"] == "True" for r in availability.values())
                * inputs.config.test_draws, f"seed {seed} score coverage")
        fitted = fit_seed(inputs, seed)
        archived_fit = read(family / "reference_fit.json")
        metadata = {"score_hashes", "fit_and_scoring_seconds"}
        require(_numeric_equal({k: v for k, v in archived_fit.items() if k not in metadata},
                               {k: v for k, v in fitted.diagnostics.items() if k not in metadata}),
                f"seed {seed} reference diagnostics")
        tests, _, holdout, test_scores, holdout_scores = _inventory(inputs, fitted)
        analysis = study / "analysis" / f"seed_{seed}"
        query_checks = {}
        numeric_columns = ("raw_score", "standardized_score", "paper_standardized_score")
        for prefix, filename, positions, scores in (
            ("test", "query_scores.csv", tests, test_scores),
            ("holdout", "holdout_scores.csv", holdout, holdout_scores),
        ):
            values = []
            for archived, fresh in zip(table(analysis / filename), _score_rows(inputs, seed, positions, scores),
                                       strict=True):
                require(all(archived[key] == ("" if val is None else str(val)) for key, val in fresh.items()
                            if key not in numeric_columns),
                        f"seed {seed} query identity at {fresh['row_position']} {fresh['family']}")
                values.append([float(archived[key]) for key in numeric_columns])
            matrices = np.asarray(values).reshape(*scores[0].shape, len(numeric_columns))
            for i, kind in enumerate(("raw", "standardized")):
                require(digest_array(np.ascontiguousarray(matrices[:, :, i])) ==
                        archived_fit["score_hashes"][f"{prefix}_{kind}"],
                        f"seed {seed} archived {prefix} {kind} score hash")
            differences = np.abs(matrices - np.stack(scores, axis=-1))
            require(np.allclose(matrices, np.stack(scores, axis=-1), rtol=1e-10, atol=1e-10),
                    f"seed {seed} {prefix} score parity")
            query_checks[prefix] = {"score_records": len(values), "max_abs_difference": float(differences.max())}

        draw_hashes = {}
        for size in inputs.config.sizes:
            if size <= len(holdout):
                draws = sample_subsets(len(holdout), size, inputs.config.calibration_draws, stream(seed, 2, size))
                verify_calibration_draws(inputs, fitted, size, draws)
                draw_hashes[str(size)] = digest_array(draws)
        study_counts[str(seed)] = {"availability": len(availability), "scores": len(observed),
                                   "query_replay": query_checks, "calibration_draw_sha256": draw_hashes}

    artifacts = {str(path.relative_to(REPO)): sha256_file(path)
                 for root in (bank, baseline, study) for path in sorted(root.rglob("*")) if path.is_file()}
    record = {
        "backend": "full-matrix",
        "strict_numerical_and_input_verification": True,
        "all_baseline_source_bytes_verified": not baseline_differences,
        "baseline_source_differences": baseline_differences,
        "study_source_verified": True,
        "source_sha256": source,
        "baseline_source_sha256": baseline_source,
        "verified_baseline_cells": len(rates),
        "verified_study_cells": study_counts,
        "artifact_sha256": artifacts,
        "raw_data_sha256": {str(path.relative_to(REPO)): sha256_file(path) for path in (benign, attack)},
        "input_evidence": inputs.evidence,
        "environment": {
            "python": sys.executable,
            "distributions": dict(sorted((d.metadata["Name"], d.version) for d in distributions())),
        },
    }
    (target / "inventory.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    score_count = sum(count["scores"] for count in study_counts.values())
    print(f"{dataset}: {len(rates)} baseline cells and {score_count} study window records inspected.",
          flush=True)
    if baseline_differences:
        print(f"Historical baseline source mismatch: {', '.join(baseline_differences)}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--verify"]:
        verify(sys.argv[2], Path(sys.argv[3]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("output", type=Path)
        parser.add_argument("--model-leeching-report-source", type=Path)
        parser.add_argument("--source-root", type=Path)
        parser.add_argument("--allow-model-leeching-report-exception", action="store_true")
        options = parser.parse_args()
        main(options.output.resolve(), options.model_leeching_report_source, options.source_root,
             options.allow_model_leeching_report_exception)

