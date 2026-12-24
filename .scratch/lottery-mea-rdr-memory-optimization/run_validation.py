"""Matched full-matrix and blockwise validation against captured archives."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from capture_controls import DATASETS, REPO, RUNS

sys.path.insert(0, str(REPO))

from lott.mea import write_json
from lott.mea_backend_parity import verify_control, verify_transition
from lott.mea_data import load_rows
from lott.mea_detector import ReferenceDetector
from lott.mea_execution import EXACT_BLOCKWISE, FULL_MATRIX, Execution
from lott.mea_full_pool_report import load_verified_aligned_bank
from lott.mea_measure import measure


def dataset_paths(dataset):
    bank, baseline, study = DATASETS[dataset]
    data = REPO / "data" / dataset
    return data / "normal/queries.jsonl", data / "attacker/queries.jsonl", RUNS / bank, RUNS / baseline, RUNS / study


def fit_benchmark(dataset, backend, scratch, output, fit_rows=512):
    torch.set_num_threads(4)
    benign, attack, bank, historical, _ = dataset_paths(dataset)
    embeddings, _ = load_verified_aligned_bank(load_rows(benign, attack), bank)
    with np.load(historical / "seed_1/membership.npz", allow_pickle=False) as members:
        train, calibration = embeddings[members["train"]], embeddings[members["calibration"]]
    started = perf_counter()
    detector = ReferenceDetector.fit(train, calibration, execution=Execution(backend, fit_rows=fit_rows, scratch=scratch))
    write_json(output, {"backend": backend, "threads": torch.get_num_threads(), "seed": 1,
                        "shape": list(train.shape), "fit_seconds": perf_counter() - started,
                        "bandwidth": detector.diagnostics["bandwidth"], "execution": detector.execution,
                        "mean_kernel": detector._rdrs[0].mean_K_xx})
    np.savez(output.with_suffix(".npz"), k_distance=detector._rdrs[1].k_dist_ref.numpy(),
             lrd=detector._rdrs[1].lrd_ref.numpy(), calibration=detector.raw_scores(calibration))


def run_stage(base, name, scratch, command):
    result = base / f"{name}.measurement.json"
    if result.is_file() and json.loads(result.read_text(encoding="utf-8"))["exit_code"] == 0:
        return
    print(f"{base.parent.name} {base.name} {name}", flush=True)
    record = measure([sys.executable, *map(str, command)], scratch)
    write_json(result, record)
    if record["exit_code"] or not record["scratch_cleaned"] or not record["sampled_tree_peak_resident_bytes"]:
        raise RuntimeError(f"Stage {name} failed or lack usable measurement: {result}")


def validate(dataset, output, controls, fit_rows=512, only_control=False, only_candidate=False,
             control_output=None):
    benign, attack, bank, _, archived_study = dataset_paths(dataset)
    control = controls / dataset
    exception = dataset == "model_leeching"
    verify_control(REPO, control, exception)
    output.mkdir(parents=True, exist_ok=True)
    backends = (FULL_MATRIX,) if only_control else (EXACT_BLOCKWISE,) if only_candidate else (EXACT_BLOCKWISE, FULL_MATRIX)
    for backend in backends:
        base = output / backend
        scratch = base / "scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        baseline, study = base / "baseline", base / "study"
        shared = ["--benign", benign, "--attack", attack, "--embedding-bank", bank,
                  "--backend", backend, "--threads", 4, "--workers", 1, "--scratch", scratch,
                  "--fit-rows", fit_rows]
        run_stage(base, "fit", scratch, [__file__, "fit", dataset, backend, scratch, base / "fit.json", fit_rows])
        run_stage(base, "baseline", scratch,
                  ["-m", "lott.mea", *shared, "--expanded", "--unrestricted-attacker-pool", "--output", baseline])
        run_stage(base, "study", scratch,
                  ["-m", "lott.mea_rdr_study", *shared, "--baseline", baseline, "--output", study])
        if backend == EXACT_BLOCKWISE:
            parity = output / "transition.json"
            if not parity.exists():
                verify_transition(REPO, control, archived_study, baseline, study, parity,
                                  allow_report_exception=exception)
            elif not json.loads(parity.read_text(encoding="utf-8"))["verified"]:
                raise RuntimeError(f"Prior backend transition failed: {parity}")
    if only_control or (only_candidate and control_output is None):
        return
    full_fit = (control_output or output) / FULL_MATRIX
    fit_records = {}
    residents = {}
    for backend in (FULL_MATRIX, EXACT_BLOCKWISE):
        folder = full_fit if backend == FULL_MATRIX else output / backend
        fit_records[backend] = json.loads((folder / "fit.json").read_text(encoding="utf-8"))
        residents[backend] = json.loads((folder / "fit.measurement.json").read_text(encoding="utf-8"))[
            "sampled_tree_peak_resident_bytes"]
    with np.load(full_fit / "fit.npz") as left, np.load(output / EXACT_BLOCKWISE / "fit.npz") as right:
        for key in left.files:
            np.testing.assert_allclose(left[key], right[key], atol=1e-10, rtol=1e-10)
    for key in ("bandwidth", "mean_kernel"):
        np.testing.assert_allclose(fit_records[FULL_MATRIX][key], fit_records[EXACT_BLOCKWISE][key],
                                   atol=1e-10, rtol=1e-10)
    reduction = residents[FULL_MATRIX] - residents[EXACT_BLOCKWISE]
    write_json(output / "benchmark.json", {"fit": fit_records, "peak_resident_bytes": residents,
                                            "reduction_bytes": reduction,
                                            "relative_reduction": reduction / residents[FULL_MATRIX],
                                            "fit_memory_improved": reduction > 0})


def main():
    if sys.argv[1:2] == ["fit"]:
        _, _, dataset, backend, scratch, output, *configuration = sys.argv
        fit_benchmark(dataset, backend, Path(scratch), Path(output), int(configuration[0]) if configuration else 512)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--dataset", choices=DATASETS, action="append")
    parser.add_argument("--fit-rows", type=int, default=512)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--only-control", action="store_true")
    stage.add_argument("--only-candidate", action="store_true")
    parser.add_argument("--control-output", type=Path)
    args = parser.parse_args()
    for dataset in args.dataset or DATASETS:
        control_output = args.control_output.resolve() / dataset if args.control_output else None
        validate(dataset, args.output.resolve() / dataset, args.controls.resolve(), args.fit_rows,
                 args.only_control, args.only_candidate, control_output)


if __name__ == "__main__":
    main()
