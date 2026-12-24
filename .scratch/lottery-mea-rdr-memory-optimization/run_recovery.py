"""Resume-safe recovery queue for the seven capacity-blocked MEA datasets."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter
import traceback

import numpy as np
import torch

from capture_controls import REPO, RUNS

sys.path.insert(0, str(REPO))

from lott.mea import EXPANDED_FRACTIONS, EXPANDED_SIZES, UNRESTRICTED_ATTACKER_PROTOCOL
from lott.mea import Experiment, digest_array, reference_plan, write_json
from lott.mea_blockwise import distance_blocks
from lott.mea_data import encode_embeddings, load_rows, sha256_file, split_reference
from lott.mea_execution import CapacityError, DEFAULT_BACKEND, EXACT_BLOCKWISE, Execution, admit_disk, admit_run, resolve_fit
from lott.mea_full_pool_report import load_verified_aligned_bank
from lott.mea_measure import measure
from lott.mea_rdr_inputs import load_verified_inputs


DATASETS = (
    "ME_BERT_sst2_random", "ME_BERT_sst2_wiki", "MODEL_EXTRACTION_BERT-BASED_APIS",
    "ME_BERT_squad_random", "ME_BERT_squad_wiki", "ME_BERT_mnli_random", "ME_BERT_mnli_wiki",
)


class VerificationError(ValueError):
    """A saved stage cannot be reused or verified."""


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    temp = path.with_suffix(".tmp")
    write_json(temp, value)
    temp.replace(path)


def data_paths(dataset):
    root = REPO / "data" / dataset
    return root / "normal/queries.jsonl", root / "attacker/queries.jsonl"


def next_attempt(root, prefix):
    for ordinal in range(1, 100_000):
        path = root / f"{prefix}-{ordinal:03d}"
        if not path.exists():
            return path
    raise RuntimeError(f"Could not allocate another {prefix} destination")


def hashes(root):
    return {str(path.relative_to(root)): sha256_file(path)
            for path in sorted(root.rglob("*")) if path.is_file()}


def validate_stage(record, destination):
    root = Path(record["path"]).resolve()
    if not root.is_relative_to(destination) or hashes(root) != record["sha256"]:
        raise VerificationError(f"Saved stage artifact identity differs at {root}")
    return root


def gate_check(path):
    gate = read(path)
    if gate.get("promoted") is not True or DEFAULT_BACKEND != EXACT_BLOCKWISE:
        raise ValueError("Capacity recovery requires the accepted blockwise default")
    current = {p.name: sha256_file(p) for p in sorted((REPO / "lott").glob("*.py"))}
    if gate["release_source_sha256"] != current:
        raise VerificationError("Recovery source differs from the tested release")
    for dataset in ("model_leeching", "Meaeq_SST-2"):
        entry = gate["datasets"][dataset]
        for key in ("transition", "benchmark"):
            artifact = Path(entry[key]["path"])
            if sha256_file(artifact) != entry[key]["sha256"]:
                raise VerificationError(f"Promotion evidence differs for {dataset}/{key}")
        if not read(Path(entry["transition"]["path"]))["verified"]:
            raise VerificationError(f"Parity gate failed for {dataset}")
        if not read(Path(entry["benchmark"]["path"]))["fit_memory_improved"]:
            raise VerificationError(f"Fit memory gate failed for {dataset}")
    return sha256_file(path)


def run_measured(base, kind, command):
    scratch = base / "scratch"
    scratch.mkdir()
    record = measure([sys.executable, str(Path(__file__).resolve()), "stage-child", kind, str(base),
                      *map(str, command), "--scratch", str(scratch)], scratch)
    write_json(base / "measurement.json", record)
    if record["exit_code"] != 0:
        fail = base / "failure.json"
        if fail.is_file() and read(fail).get("category") == "capacity":
            raise CapacityError(read(fail)["error"])
        if kind == "study" and (base / "study/verification.json").is_file():
            raise VerificationError(read(base / "study/verification.json").get("error", "Study verification failed"))
        raise RuntimeError(f"{kind} process failed with exit {record['exit_code']}; see {base}")
    if not record["scratch_cleaned"]:
        raise CapacityError(f"{kind} scratch cleanup failed at {scratch}")


def probe_large_reference(base, arguments):
    benign = Path(arguments[arguments.index("--benign") + 1])
    dataset = benign.parent.parent.name
    if not dataset.startswith("ME_BERT_mnli_"):
        return
    attack = Path(arguments[arguments.index("--attack") + 1])
    bank = Path(arguments[arguments.index("--embedding-bank") + 1])
    scratch = Path(arguments[arguments.index("--scratch") + 1])
    rows = load_rows(benign, attack)
    features, identity = load_verified_aligned_bank(rows, bank)
    splits = {seed: split_reference(rows, seed, unrestricted_attacker_pool=True)
              for seed in Experiment().seeds}
    seed = max(splits, key=lambda key: len(splits[key].train))
    split = splits[seed]
    torch.set_num_threads(int(arguments[arguments.index("--threads") + 1]))
    execution = Execution(EXACT_BLOCKWISE, scratch=scratch,
                          fit_rows=int(arguments[arguments.index("--fit-rows") + 1]))
    resolved, ram = resolve_fit(execution, len(split.train), features.shape[1], bank_bytes=features.nbytes * 3)
    n = len(split.train)
    disk = admit_disk(resolved, n * n * 8)
    reference = torch.as_tensor(features[split.train].astype(np.float64))
    started = perf_counter()
    _, block = next(distance_blocks(reference, resolved.fit_rows))
    generation = perf_counter() - started
    with tempfile.TemporaryDirectory(prefix="mea-distance-probe-", dir=scratch) as directory:
        sample = Path(directory) / "probe.f64"
        started = perf_counter()
        block.numpy().tofile(sample)
        writing = perf_counter() - started
        file_bytes = sample.stat().st_size
        with sample.open("rb") as stream:
            started = perf_counter()
            while len(np.fromfile(stream, dtype="<f8", count=resolved.selection_values)):
                pass
            reading = perf_counter() - started
    multiplier = n / len(block)
    write_json(Path(base) / "feasibility.json", {
        "dataset": dataset, "seed": seed, "reference_rows": n,
        "embedding_sha256": identity["aligned_embedding_sha256"], "probe_rows": len(block),
        "probe_bytes": file_bytes, "generation_seconds": generation, "write_seconds": writing,
        "read_seconds": reading, "ram_admission": ram, "disk_admission": disk,
        "estimated_single_median_io_and_generation_seconds": multiplier * (generation + writing + 8 * reading),
        "scope": "One complete distance row block and one buffered disk scan. No bandwidth selected in the probe.",
    })


def run_dataset(dataset, root, state, checkpoint, execution):
    config = Experiment(protocol=UNRESTRICTED_ATTACKER_PROTOCOL, sizes=EXPANDED_SIZES,
                        fractions=EXPANDED_FRACTIONS, minimum_one=True)
    paths = data_paths(dataset)
    rows = load_rows(*paths)
    sizes = {seed: len(split_reference(rows, seed, unrestricted_attacker_pool=True).train)
             for seed in config.seeds}
    disk = admit_disk(execution, 8 * max(sizes.values()) ** 2)
    _, ram = resolve_fit(execution, max(sizes.values()), 384, bank_bytes=len(rows) * 384 * 12)
    state["initial_admission"] = {"training_counts": sizes, "disk": disk, "ram": ram}
    checkpoint("admitted")
    if "bank" not in state:
        bank = next_attempt(root, "bank")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        features, identity = encode_embeddings(rows, model_path=REPO / "models/bge-small-en-v1.5", device=device)
        identity["aligned_embedding_sha256"] = digest_array(features)
        bank.mkdir()
        np.save(bank / "aligned.npy", features, allow_pickle=False)
        write_json(bank / "identity.json", identity)
        del features
        state["bank"] = {"path": str(bank), "sha256": hashes(bank)}
        checkpoint("encoded")
    bank = validate_stage(state["bank"], root)
    features, _ = load_verified_aligned_bank(rows, bank)
    plans = reference_plan(rows, config)
    _, admission = admit_run(execution, features, plans, config, root / "planned", study=True)
    state["execution_admission"] = admission
    checkpoint("planned")
    del features, plans, rows
    shared = ["--benign", paths[0], "--attack", paths[1], "--embedding-bank", bank, "--threads", 4,
              "--workers", 1, "--backend", EXACT_BLOCKWISE, "--fit-rows", execution.fit_rows,
              "--score-rows", execution.score_rows, "--selection-values", execution.selection_values]
    if execution.ram_bytes:
        shared.extend(("--ram-bytes", execution.ram_bytes))
    if execution.disk_bytes:
        shared.extend(("--disk-bytes", execution.disk_bytes))
    if "baseline" not in state:
        attempt = next_attempt(root, "baseline-attempt")
        attempt.mkdir()
        baseline = attempt / "baseline"
        checkpoint("baseline_running", active_attempt=str(attempt))
        run_measured(attempt, "baseline", [*shared, "--expanded",
                                          "--unrestricted-attacker-pool", "--output", baseline])
        try:
            load_verified_inputs(load_rows(*paths), bank, baseline)
        except (KeyError, OSError, ValueError) as error:
            raise VerificationError(f"Baseline lock or input verification failed at {baseline}: {error}") from error
        state["baseline"] = {"path": str(baseline), "sha256": hashes(baseline)}
        checkpoint("baseline_verified")
    baseline = validate_stage(state["baseline"], root)
    if "study" not in state:
        attempt = next_attempt(root, "study-attempt")
        attempt.mkdir()
        study = attempt / "study"
        checkpoint("study_running", active_attempt=str(attempt))
        run_measured(attempt, "study", [*shared, "--baseline", baseline,
                                       "--output", study])
        verification = read(study / "verification.json")
        if not verification["verified"] or verification["bounded_fixture"] or len(read(study / "configurations.json")) != 54:
            raise VerificationError(f"Study acceptance evidence incomplete at {study}")
        state["study"] = {"path": str(study), "sha256": hashes(study)}
    validate_stage(state["study"], root)
    checkpoint("complete_verified", active_attempt=None)


def main():
    if sys.argv[1:2] == ["stage-child"]:
        kind, base = sys.argv[2:4]
        if kind == "baseline":
            from lott.mea import main as run
        elif kind == "study":
            from lott.mea_rdr_study import main as run
        else:
            raise ValueError(f"Unknown stage: {kind}")
        sys.argv = [kind, *sys.argv[4:]]
        try:
            if kind == "baseline":
                probe_large_reference(base, sys.argv)
            run()
        except CapacityError as error:
            write_json(Path(base) / "failure.json", {"category": "capacity", "error": str(error)})
            raise
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--promotion-gate", type=Path, required=True)
    parser.add_argument("--ram-bytes", type=int)
    parser.add_argument("--disk-bytes", type=int)
    parser.add_argument("--stop-before-mnli", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    identity = gate_check(args.promotion_gate)
    root = args.output.resolve()
    if not root.is_relative_to(RUNS) or root.parent == RUNS:
        parser.error("Use a dedicated recovery directory beneath the new optimization run")
    root.mkdir(parents=True, exist_ok=True)
    state_path = root / "checkpoint.json"
    queue = read(state_path) if state_path.exists() else {"datasets": {}, "promotion_gate_sha256": identity}
    if queue["promotion_gate_sha256"] != identity:
        raise VerificationError("Recovery resume uses a different promotion record")
    for dataset in DATASETS:
        if args.stop_before_mnli and dataset.startswith("ME_BERT_mnli_"):
            break
        dest = root / dataset
        dest.mkdir(exist_ok=True)
        state = queue["datasets"].setdefault(dataset, {})
        if (root / "STOP_AFTER_CURRENT").is_file():
            break

        def checkpoint(status, **details):
            state.update(status=status, updated=datetime.now(timezone.utc).isoformat(), **details)
            save(state_path, queue)
            print(dataset, status, flush=True)

        try:
            if state.get("status") == "complete_verified":
                validate_stage(state["baseline"], dest)
                validate_stage(state["study"], dest)
                continue
            if state.get("status") in ("baseline_running", "study_running"):
                state.setdefault("interrupted_attempts", []).append(
                    {"status": state["status"], "path": state.get("active_attempt"), "started": state.get("updated")}
                )
                checkpoint("interrupted", active_attempt=None)
            execution = Execution(EXACT_BLOCKWISE, ram_bytes=args.ram_bytes, disk_bytes=args.disk_bytes, scratch=dest)
            run_dataset(dataset, dest, state, checkpoint, execution)
        except KeyboardInterrupt:
            checkpoint("interrupted")
            raise
        except CapacityError as error:
            checkpoint("blocked_capacity", error=str(error))
        except VerificationError as error:
            checkpoint("failed_verification", error=str(error))
        except Exception as error:
            checkpoint("failed", error=str(error))
            (dest / "failure.log").write_text(traceback.format_exc(), encoding="utf-8")


if __name__ == "__main__":
    main()
