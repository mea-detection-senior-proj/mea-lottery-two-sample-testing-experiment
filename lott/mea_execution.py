"""Execution settings and resource admission for CPU Float64 MEA fits."""
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import os
import shutil
import tempfile


FULL_MATRIX = "full-matrix"
EXACT_BLOCKWISE = "exact-blockwise"
DEFAULT_BACKEND = EXACT_BLOCKWISE
DEFAULT_FIT_ROWS = 1152
MIB = 1024 ** 2


class CapacityError(RuntimeError):
    """The requested exact execution exceeds its resource budget."""


@dataclass(frozen=True)
class Execution:
    backend: str = DEFAULT_BACKEND
    fit_rows: int = DEFAULT_FIT_ROWS
    score_rows: int = 512
    selection_values: int = 262_144
    ram_bytes: int | None = None
    disk_bytes: int | None = None
    scratch: Path | None = None

    def __post_init__(self):
        if self.backend not in (FULL_MATRIX, EXACT_BLOCKWISE):
            raise ValueError(f"Unknown MEA backend: {self.backend}")
        for name in ("fit_rows", "score_rows", "selection_values", "ram_bytes", "disk_bytes"):
            value = getattr(self, name)
            if value is None and name in ("ram_bytes", "disk_bytes"):
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.scratch is not None:
            object.__setattr__(self, "scratch", Path(self.scratch).resolve())

    @property
    def scratch_root(self):
        return self.scratch or Path(tempfile.gettempdir()).resolve()

    def record(self):
        return {**asdict(self), "scratch": str(self.scratch_root), "device": "cpu", "dtype": "float64"}


def available_ram():
    if os.name == "nt":
        import ctypes

        status = (ctypes.c_uint64 * 8)()
        status[0] = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise CapacityError("Could not measure available physical RAM")
        return int(status[2])
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError) as exc:
        raise CapacityError("Could not measure available physical RAM") from exc


def resolve_fit(execution, n, d, *, bank_bytes=0, stage_bytes=0):
    """Reserve resident state and derive independent fit, score and selection blocks."""
    if execution.backend == FULL_MATRIX:
        return execution, {}
    ram = available_ram()
    budget = min(ram, execution.ram_bytes or ram)
    # Reference conversions, duplicate checks, Torch mm operands, covariance
    # workspaces, retained LOF arrays, and allocator/native-library headroom.
    fit_fixed = 128 * MIB + bank_bytes + 8 * (12 * n * d + 16 * d * d + 8 * n * 21)
    row_bytes = 8 * (5 * n + 4 * d)
    fit_rows = min(execution.fit_rows, max(1, n - 1), (budget - fit_fixed) // row_bytes)
    score_rows = min(execution.score_rows, (budget - fit_fixed) // row_bytes)
    selection_values = min(execution.selection_values, (budget - fit_fixed) // 64)
    if min(fit_rows, score_rows, selection_values) < 1 or bank_bytes + stage_bytes > budget:
        raise CapacityError(f"MEA RAM admission failed for {n}x{d} reference: available budget {budget:,} bytes")
    estimate = {
        "available_ram_bytes": ram, "ram_budget_bytes": budget, "fit_fixed_bytes": fit_fixed,
        "fit_peak_bytes": fit_fixed + row_bytes * fit_rows,
        "score_peak_bytes": fit_fixed + row_bytes * score_rows,
        "selection_peak_bytes": fit_fixed + 64 * selection_values,
        "window_and_result_bytes": bank_bytes + stage_bytes,
    }
    return replace(execution, fit_rows=fit_rows, score_rows=score_rows,
                   selection_values=selection_values, ram_bytes=budget), estimate


def admit_disk(execution, backing_bytes, *, output_bytes=0):
    root = execution.scratch_root
    try:
        free = shutil.disk_usage(root).free
    except OSError as exc:
        raise CapacityError(f"Cannot inspect scratch filesystem at {root}") from exc
    reserve = max(64 * MIB, backing_bytes // 20)
    required = backing_bytes + output_bytes + reserve
    budget = min(free, execution.disk_bytes or free)
    if required > budget:
        raise CapacityError(f"MEA disk admission failed at {root}: {required:,} bytes required, {budget:,} available")
    return {"available_disk_bytes": free, "disk_budget_bytes": budget, "disk_required_bytes": required,
            "reserve_bytes": reserve, "output_bytes": output_bytes}


def admit_run(execution, embeddings, plans, config, output, *, study=False, workers=1):
    """Plan before publishing a run or starting independent seed workers."""
    if execution.backend == FULL_MATRIX:
        return {seed: execution for seed in plans}, {}
    if workers != 1:
        raise CapacityError("Exact blockwise runs require one seed worker to bound RAM and disk")
    n = max(len(split.train) for split, _ in plans.values())
    window_bytes = sum(cell.windows.nbytes for _, cells in plans.values() for cell in cells
                       if cell.windows is not None)
    combinations = (27 if study else len(config.methods)) * len(config.decisions)
    records = [sum(len(cell.windows) for cell in cells if cell.windows is not None) * combinations
               for _, cells in plans.values()]
    output_bytes = window_bytes * 2 + sum(records) * 512 + embeddings.shape[0] * len(plans) * 4096
    bank_bytes = 3 * embeddings.nbytes + window_bytes
    largest_window = max(config.sizes)
    working_bytes = 256 * MIB + 8 * (largest_window * config.permutations * 24 +
                                    largest_window * config.calibration_draws * 12)
    stage_bytes = (max(records) if study else sum(records)) * 1536 + working_bytes
    # Check output and scratch independently, including simultaneous use on
    # the same volume. Resolve the nearest existing parent for fresh paths.
    destination = Path(output).resolve().parent
    while not destination.exists():
        destination = destination.parent
    if shutil.disk_usage(destination).free < output_bytes + 64 * MIB:
        raise CapacityError(f"MEA output storage admission failed at {destination}")
    shared_volume = destination.stat().st_dev == execution.scratch_root.stat().st_dev
    disk = admit_disk(execution, n * n * 8, output_bytes=output_bytes if shared_volume else 0)
    resolved, evidence = {}, {}
    for seed, (split, _) in plans.items():
        resolved[seed], estimate = resolve_fit(execution, len(split.train), embeddings.shape[1],
                                               bank_bytes=bank_bytes, stage_bytes=stage_bytes)
        evidence[str(seed)] = {**resolved[seed].record(), "ram_admission": estimate,
                               "disk_admission": disk, "output_estimate_bytes": output_bytes}
    return resolved, evidence


def add_execution_arguments(parser):
    parser.add_argument("--backend", choices=(FULL_MATRIX, EXACT_BLOCKWISE))
    parser.add_argument("--fit-rows", type=int, default=DEFAULT_FIT_ROWS)
    parser.add_argument("--score-rows", type=int, default=512)
    parser.add_argument("--selection-values", type=int, default=262_144)
    parser.add_argument("--ram-bytes", type=int)
    parser.add_argument("--disk-bytes", type=int)
    parser.add_argument("--scratch", type=Path)


def execution_from_args(args, *, default=DEFAULT_BACKEND):
    return Execution(args.backend or default, args.fit_rows, args.score_rows, args.selection_values,
                     args.ram_bytes, args.disk_bytes, args.scratch)
