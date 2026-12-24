"""Compare archived full-matrix experiments with exact-blockwise replays."""
import argparse
import csv
import json
from itertools import zip_longest
from math import isclose, isfinite
from pathlib import Path

import numpy as np

from .mea import digest_array, write_json
from .mea_data import sha256_file
from .mea_detector import RDR_NAMES, SCALE_FLOOR
from .mea_execution import EXACT_BLOCKWISE, FULL_MATRIX


TOL = 1e-10
REPORT_EXCEPTION = {
    "mea_unrestricted_report.py": {
        "archived": "21b950b41927527bd572e143743cb7a396b9a253303d5d009e3ef69cc108a928",
        "snapshot": "893de188bd46f8cafccb289c411b3c430710c2906239ff457d22b9265be99658",
    }
}
EXACT_RATES = {"tpr", "fpr", "holdout_exceedance"}
NUMERIC = {"statistic", "p_value", "threshold", "requested_fraction", "actual_fraction", "raw_score",
           "standardized_score", "paper_standardized_score", "auroc", "ap", "ap_no_skill", "prevalence",
           "correlation", "mean_shift", "median_shift", "delta_tpr", "delta_fpr"}
IDENTITIES = ("seed", "window_size", "condition", "method", "decision", "window_id", "row_position",
              "family", "scale", "label", "family_x", "family_y")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def _compare_number(left, right, location, evidence):
    a, b = float(left), float(right)
    require(isfinite(a) and isfinite(b) and isclose(a, b, rel_tol=TOL, abs_tol=TOL),
            f"{location}: {a!r} != {b!r}")
    deviation = abs(a - b)
    evidence["max_absolute_deviation"] = max(deviation, evidence["max_absolute_deviation"])
    if max(abs(a), abs(b)):
        evidence["max_relative_deviation"] = max(deviation / max(abs(a), abs(b)),
                                                 evidence["max_relative_deviation"])


def compare_json(left, right, location, evidence):
    if isinstance(left, dict) and isinstance(right, dict):
        require(left.keys() == right.keys(), f"{location}: JSON fields differ")
        for key in left:
            compare_json(left[key], right[key], f"{location}/{key}", evidence)
    elif isinstance(left, list) and isinstance(right, list):
        require(len(left) == len(right), f"{location}: list length differs")
        for index, (a, b) in enumerate(zip(left, right)):
            compare_json(a, b, f"{location}/{index}", evidence)
    elif type(left) is float and type(right) is float and location.rsplit("/", 1)[-1] not in EXACT_RATES:
        _compare_number(left, right, location, evidence)
    else:
        require(type(left) is type(right) and left == right, f"{location}: {left!r} != {right!r}")


def compare_csv(old, new, evidence):
    with old.open(encoding="utf-8", newline="") as source, new.open(encoding="utf-8", newline="") as dest:
        before, after = csv.DictReader(source), csv.DictReader(dest)
        require(before.fieldnames == after.fieldnames and before.fieldnames, f"{old}: CSV schema differs")
        keys = [field for field in IDENTITIES if field in before.fieldnames]
        numeric = {field for field in before.fieldnames if field in NUMERIC or
                   field.endswith(("_mean", "_std", "_median", "_minimum", "_maximum")) or
                   field.startswith(("benign_q", "attack_q", "holdout_q"))}
        numeric -= EXACT_RATES
        rows = 0
        for rows, (a, b) in enumerate(zip_longest(before, after), 1):
            require(a is not None and b is not None, f"{old}: record count differs at row {rows}")
            identity = " ".join(f"{key}={a[key]}" for key in keys)
            for field in a:
                x, y = a[field], b[field]
                if field in numeric and x and y:
                    _compare_number(x, y, f"{old.name} {identity} {field}", evidence)
                else:
                    require(x == y, f"{old.name} {identity} {field}: {x!r} != {y!r}")
        evidence["records"] += rows
        return rows


def verify_control(repo, control_dir, allow_report_exception=False):
    inventory_path = control_dir / "inventory.json"
    inventory = read_json(inventory_path)
    require(inventory["strict_numerical_and_input_verification"] and inventory["study_source_verified"],
            "Control numerical or study provenance is incomplete")
    differing = inventory["baseline_source_differences"]
    if differing:
        baseline = Path(inventory["input_evidence"]["baseline"])
        require(allow_report_exception and baseline.name == "model_leeching_unrestricted_pool_v1"
                and differing == REPORT_EXCEPTION, "Historical baseline source difference is not authorized")
    for relative, expected in inventory["artifact_sha256"].items():
        path = (repo / relative).resolve()
        require(path.is_relative_to(repo) and sha256_file(path) == expected, f"Control artifact differs: {relative}")
    for relative, expected in inventory["raw_data_sha256"].items():
        path = (repo / relative).resolve()
        require(path.is_relative_to(repo) and sha256_file(path) == expected, f"Control data differs: {relative}")
    for name, expected in inventory["source_sha256"].items():
        require(Path(name).name == name and sha256_file(control_dir / "source" / "lott" / name) == expected,
                f"Control snapshot source differs: {name}")
    baseline = Path(inventory["input_evidence"]["baseline"])
    baseline_lock = read_json(baseline / "lock.json")
    require(baseline_lock.get("execution", {}).get("declared", {}).get("backend", FULL_MATRIX) == FULL_MATRIX,
            "Control backend is not full-matrix")
    source_root = control_dir / "baseline-source/lott"
    if not source_root.exists():
        source_root = control_dir / "source/lott"
    for name, expected in baseline_lock["runtime"]["source_sha256"].items():
        actual = sha256_file(source_root / name)
        require(actual == expected or differing.get(name) == {"archived": expected, "snapshot": actual},
                f"Control baseline source differs: {name}")
    return inventory


def verify_query_hashes(root, seed, fit):
    hashes = fit["score_hashes"]
    folder = root / "analysis" / f"seed_{seed}"
    for prefix, name in (("test", "query_scores.csv"), ("holdout", "holdout_scores.csv")):
        with (folder / name).open(encoding="utf-8", newline="") as source:
            values, positions = [], []
            for ordinal, row in enumerate(csv.DictReader(source)):
                slot = ordinal % len(RDR_NAMES)
                position = int(row["row_position"])
                if slot == 0:
                    positions.append(position)
                require(position == positions[-1] and row["family"] == RDR_NAMES[slot],
                        f"{root.name} seed {seed}: mismatched query order at {position}")
                values.append((float(row["raw_score"]), float(row["standardized_score"])))
        require(len(set(positions)) == len(positions), f"{root.name} seed {seed}: duplicate query position")
        matrix = np.array(values).reshape(len(positions), len(RDR_NAMES), 2)
        for i, kind in enumerate(("raw", "standardized")):
            require(digest_array(np.ascontiguousarray(matrix[:, :, i])) == hashes[f"{prefix}_{kind}"],
                    f"{root.name} seed {seed}: {prefix} {kind} score hash differs")
        if prefix == "test":
            require(digest_array(np.asarray(positions)) == hashes["test_indices"],
                    f"{root.name} seed {seed}: test positions hash differs")
    std = np.asarray(fit["calibration_std"])
    scale = (std + SCALE_FLOOR) / np.asarray(fit["paper_calibration_std"])
    require(digest_array(scale) == hashes["paper_scale"], f"{root.name} seed {seed}: paper scale hash differs")


def verify_transition(repo, control_dir, old_study, baseline, study, result, *, allow_report_exception=False):
    repo, control_dir, old_study, baseline, study, result = (
        Path(path).resolve() for path in (repo, control_dir, old_study, baseline, study, result))
    if result.exists() or any(result.is_relative_to(path) for path in (control_dir, old_study, baseline, study)):
        raise ValueError("Transition evidence requires a fresh destination outside the control and run roots")
    evidence = {"verified": False, "mismatch_count": 0, "records": 0, "max_absolute_deviation": 0.0,
                "max_relative_deviation": 0.0, "files": {}, "tolerance": TOL}
    try:
        inventory = verify_control(repo, control_dir, allow_report_exception)
        old_baseline = Path(inventory["input_evidence"]["baseline"])
        historical, candidate = (read_json(root / "lock.json") for root in (old_baseline, baseline))
        evidence["control"] = {"baseline": str(old_baseline), "study": str(old_study),
                               "inventory_sha256": sha256_file(control_dir / "inventory.json"),
                               "runtime": historical["runtime"], "report_source_exception": inventory["baseline_source_differences"]}
        evidence["candidate"] = {"baseline": str(baseline), "study": str(study),
                                 "runtime": candidate["runtime"], "execution": candidate["execution"]}
        require(candidate["execution"]["declared"]["backend"] == EXACT_BLOCKWISE, "Wrong candidate backend")
        for name in historical.keys() - {"runtime", "execution"}:
            require(historical[name] == candidate.get(name), f"Candidate baseline lock field differs: {name}")
        for name in historical["runtime"].keys() - {"seed_workers", "source_sha256"}:
            require(historical["runtime"][name] == candidate["runtime"].get(name), f"Candidate runtime differs: {name}")
        actual = {path.name: sha256_file(path) for path in Path(__file__).parent.glob("*.py")}
        require(candidate["runtime"]["source_sha256"] == actual, "Candidate baseline source inventory differs")
        changed = {"mea.py", "mea_detector.py", "mea_rdr_inputs.py", "mea_rdr_study.py"}
        for name, digest in inventory["source_sha256"].items():
            earlier_study_title = old_baseline.name == "model_leeching_unrestricted_pool_v1" and (
                name, digest, actual.get(name)) == (
                    "mea_rdr_report.py",
                    "e54c68f052b04d7cd576c9e408eedf79563322dd1afd2ec9978f0872a2d274ca",
                    "eb6671401d16fb1feaaf20c9223521bdd66041847e5b2f55decf13d9acce2035",
                )
            require(name in changed or actual.get(name) == digest or earlier_study_title,
                    f"Unrelated candidate source differs: {name}")
        expected_study_lock = read_json(old_study / "study_lock.json")
        study_lock = read_json(study / "study_lock.json")
        require(inventory["artifact_sha256"].get(str((old_study / "study_lock.json").relative_to(repo))) ==
                sha256_file(old_study / "study_lock.json"), "Historical study is not in captured evidence")
        require(expected_study_lock["settings"] == study_lock["settings"] and
                Path(study_lock["baseline"]) == baseline and
                study_lock["execution"]["declared"]["backend"] == EXACT_BLOCKWISE and
                read_json(study / "verification.json")["verified"] is True, "Candidate study identity differs")
        require(study_lock["source_sha256"] == {key: value for key, value in actual.items() if key.startswith("mea_rdr")},
                "Candidate study source inventory differs")
        old_inputs, new_inputs = (read_json(root / "verified_inputs/verification.json") for root in (old_study, study))
        for seed in map(str, historical["settings"]["seeds"]):
            require(old_inputs["seeds"][seed]["array_sha256"] == new_inputs["seeds"][seed]["array_sha256"],
                    f"Seed {seed} partition or window membership differs")
            for name in ("split_audit.json", "window_design.json"):
                require(old_inputs["seeds"][seed]["file_sha256"][name] == new_inputs["seeds"][seed]["file_sha256"][name],
                        f"Seed {seed} {name} differs")
            folder = f"seed_{seed}"
            compare_json(read_json(old_baseline / folder / "detector.json"),
                         read_json(baseline / folder / "detector.json"), f"{folder}/detector", evidence)
            compare_json(read_json(old_study / "ablation" / folder / "decisions.json"),
                         read_json(study / "ablation" / folder / "decisions.json"), f"{folder}/decisions", evidence)
            fits = [read_json(root / "ablation" / folder / "reference_fit.json") for root in (old_study, study)]
            for root, fit in zip((old_study, study), fits):
                verify_query_hashes(root, seed, fit)
                fit.pop("score_hashes")
                fit.pop("fit_and_scoring_seconds")
            compare_json(*fits, f"{folder}/reference_fit", evidence)

        baseline_files = ("scores.csv", "availability.csv", "per_seed.csv", "report/minimum_windows.csv")
        study_files = sorted(str(path.relative_to(old_study)) for path in old_study.rglob("*.csv"))
        require(read_json(old_study / "configurations.json") == read_json(study / "configurations.json") and
                len(read_json(study / "configurations.json")) == 54, "Study configurations differ")
        for left, right, files in ((old_baseline, baseline, baseline_files), (old_study, study, study_files)):
            for name in files:
                evidence["files"][f"{right.name}/{name}"] = compare_csv(left / name, right / name, evidence)
        evidence["verified"] = True
    except (KeyError, OSError, TypeError, ValueError) as error:
        evidence.update(mismatch_count=1, first_mismatch=str(error))
        raise
    finally:
        write_json(result, evidence)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "control-dir", "old-study", "baseline", "study", "result"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--allow-model-leeching-report-exception", action="store_true")
    args = parser.parse_args()
    verify_transition(args.repo, args.control_dir, args.old_study, args.baseline, args.study, args.result,
                      allow_report_exception=args.allow_model_leeching_report_exception)


if __name__ == "__main__":
    main()
