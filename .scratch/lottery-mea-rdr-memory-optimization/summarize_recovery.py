"""Join archived and recovered results while retaining dataset provenance and status."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean
import sys
from time import sleep

from capture_controls import REPO, RUNS

sys.path.insert(0, str(REPO))

from lott.mea import write_csv
from run_recovery import DATASETS, validate_stage


def records(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(recovery, output):
    historical = RUNS / "multi_dataset_rdr_v1"
    old_status = [row for part in (historical, historical / "supplementary")
                  for row in records(part / "dataset_status.csv")]
    new_status = read(recovery / "checkpoint.json")["datasets"]
    inventory = []
    verified = []
    resources = []
    for row in old_status:
        name = row["dataset"]
        latest = new_status.get(name, {})
        new_verified = latest.get("status") == "complete_verified"
        old_verified = row["status"] == "complete"
        history = Path(row["study"]) if old_verified else None
        fresh = validate_stage(latest["study"], recovery / name) if new_verified else None
        inventory.append({
            "dataset": name, "historical_status": row["status"],
            "recovery_status": latest.get("status", "pending" if name in DATASETS else ""),
            "historical_study": str(history) if history else "",
            "recovered_study": str(fresh) if fresh else "",
            "recovery_error": latest.get("error", ""),
            "historical_estimated_matrix_peak_gib": row.get("estimated_matrix_peak_gib", ""),
            "maximum_training_rows": max(latest.get("initial_admission", {}).get("training_counts", {}).values(),
                                         default=row.get("train_max", "")),
        })
        if new_verified:
            for kind in ("baseline", "study"):
                stage = validate_stage(latest[kind], recovery / name)
                measurement = stage.parent / "measurement.json"
                evidence = read(measurement)
                resources.append({
                    "dataset": name, "stage": kind, "measurement": str(measurement),
                    **{key: evidence[key] for key in (
                        "sampled_tree_peak_resident_bytes", "sampled_scratch_peak_bytes",
                        "wall_seconds", "scratch_cleaned")},
                })
        for source, path in (("historical-verified", history), ("new-exact-blockwise-verified", fresh)):
            if path is None:
                continue
            result = read(path / "verification.json")
            if result.get("verified") is not True or result.get("bounded_fixture") is not False:
                raise ValueError(f"Invalid verified result for {name}: {path}")
            verified.append((name, source, path))

    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "dataset_status.csv", inventory)
    query, windows, minima = [], [], []
    for name, source, study in verified:
        identity = {"dataset": name, "provenance": source}
        groups = defaultdict(list)
        for row in records(study / "analysis/query_metrics.csv"):
            if row["scale"] == "raw":
                groups[row["family"]].append(row)
        for family, rows in groups.items():
            query.append({**identity, "family": family, "seeds": len(rows),
                          **{key: mean(float(row[key]) for row in rows) if all(row[key] for row in rows) else None
                             for key in ("auroc", "ap", "fpr", "tpr")}})
        windows.extend({**identity, **row} for row in records(study / "aggregate.csv"))
        minima.extend({**identity, **row} for row in records(study / "minimum_windows.csv") if row["seed"] == "all")
    write_csv(output / "query_cross_dataset.csv", query)
    write_csv(output / "window_cross_dataset.csv", windows)
    write_csv(output / "minimum_windows_cross_dataset.csv", minima)
    write_csv(output / "recovery_resources.csv", resources)
    old = sum(source == "historical-verified" for _, source, _ in verified)
    new = len(verified) - old
    lines = [
        "# LOTTERY MEA capacity recovery", "",
        f"The archive contains {old} verified studies. The recovery queue verified {new} additional datasets.",
        "All results use source-overlapping reference-only evaluation. An unavailable or blocked dataset carries no rate.",
        "", "| Dataset | Historical status | Recovery status |", "| --- | --- | --- |",
    ]
    lines.extend(f"| {row['dataset']} | {row['historical_status']} | {row['recovery_status']} |"
                 for row in inventory)
    lines.extend(("", "- [Status and evidence paths](dataset_status.csv)",
                  "- [Query diagnostics](query_cross_dataset.csv)",
                  "- [Window summaries](window_cross_dataset.csv)",
                  "- [Minimum evaluated windows](minimum_windows_cross_dataset.csv)"))
    if resources:
        lines.append("- [Measured recovery resources](recovery_resources.csv)")
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recovery", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--pause-after-smaller", action="store_true",
                        help="Finish the five smaller datasets and pause before MNLI")
    args = parser.parse_args()
    root, output = args.recovery.resolve(), args.output.resolve()
    if args.wait or args.pause_after_smaller:
        terminal = {"complete_verified", "blocked_capacity", "blocked_feasibility",
                    "failed_verification", "failed"}
        selected = tuple(dataset for dataset in DATASETS
                         if not args.pause_after_smaller or not dataset.startswith("ME_BERT_mnli_"))
        stop = root / "STOP_AFTER_CURRENT"
        while True:
            states = read(root / "checkpoint.json")["datasets"]
            # The queue is serial. Once it has checkpointed the final smaller
            # dataset, the marker applies after that dataset's current attempt.
            if args.pause_after_smaller and selected[-1] in states:
                stop.touch(exist_ok=True)
            if all(states.get(dataset, {}).get("status") in terminal for dataset in selected):
                break
            sleep(30)
    summarize(root, output)


if __name__ == "__main__":
    main()
