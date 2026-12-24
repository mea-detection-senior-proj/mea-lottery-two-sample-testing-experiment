"""Exact disk-backed bandwidth and bounded reference fitting for MEA."""
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
import torch

from .mea_execution import CapacityError, admit_disk
from .rdr import LOF_RDR, ME_RDR


SELECTION = "float64-nonnegative-radix-8-v1"


class InvalidDistances(ValueError):
    """The complete pairwise population is numerically invalid."""


def distance_blocks(reference, rows):
    # The legacy cdist uses its matrix-multiplication path if either complete
    # dimension exceeds 25. Keep that choice for every block, including tails.
    mode = ("use_mm_for_euclid_dist" if len(reference) > 25
            else "donot_use_mm_for_euclid_dist")
    for start in range(0, len(reference), rows):
        yield start, torch.cdist(reference[start:start + rows], reference, compute_mode=mode)


def pair_population(n):
    count = n * n
    return count, (count - 1) // 2


def _select(path, count, rank, chunk_values):
    """Select a nonnegative finite Float64 by rank, keeping bounded chunks.

    IEEE 754 nonnegative binary64 values sort like their unsigned bit words.
    The writer normalizes negative zero to positive zero. Each radix pass
    counts one byte among values with the already selected high-byte prefix.
    """
    if not 0 <= rank < count or path.stat().st_size != count * 8:
        raise InvalidDistances("Incomplete distance population or invalid selection rank")
    prefix = np.uint64(0)
    population = count
    with path.open("rb") as source:
        for shift in range(56, -1, -8):
            source.seek(0)
            counts = np.zeros(256, dtype=np.int64)
            remaining = count
            while remaining:
                length = min(chunk_values, remaining)
                words = np.fromfile(source, dtype="<u8", count=length)
                if len(words) != length:
                    raise InvalidDistances("Distance population changed during selection")
                if shift != 56:
                    words = words[(words >> (shift + 8)) == prefix]
                digits = ((words >> shift) & 255).astype(np.intp)
                counts += np.bincount(digits, minlength=256)
                remaining -= length
            cumulative = counts.cumsum()
            if cumulative[-1] != population:
                raise InvalidDistances("Distance selection population differs from its prefix count")
            digit = int(np.searchsorted(cumulative, rank, side="right"))
            rank -= int(cumulative[digit - 1]) if digit else 0
            population = int(counts[digit])
            prefix = (prefix << np.uint64(8)) | np.uint64(digit)
    value = np.asarray(prefix, dtype="<u8").view("<f8").item()
    if not np.isfinite(value) or value < 0 or not 0 <= rank < population:
        raise InvalidDistances("Invalid selected pairwise distance")
    return value


@torch.no_grad()
def exact_bandwidth(reference, execution):
    if reference.ndim != 2 or reference.dtype != torch.float64 or reference.device.type != "cpu" or not len(reference):
        raise ValueError("Bandwidth needs a nonempty CPU Float64 reference matrix")
    count, rank = pair_population(len(reference))
    backing_bytes = count * 8
    disk = admit_disk(execution, backing_bytes)
    start = perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix="mea-distance-", dir=execution.scratch_root) as work:
            path = Path(work) / "ordered-pairs.f64"
            written = 0
            with path.open("xb") as target:
                for _, distances in distance_blocks(reference, execution.fit_rows):
                    values = distances.numpy()
                    if not np.isfinite(values).all() or (values < 0).any():
                        raise InvalidDistances("Non-finite or negative pairwise reference distance")
                    # A sign bit on zero would order it after every positive word.
                    if np.signbit(values).any():
                        values[values == 0] = 0
                    values.astype("<f8", copy=False).tofile(target)
                    written += values.size
            if written != count:
                raise InvalidDistances("Distance writer did not produce all ordered pairs")
            generated = perf_counter()
            median = _select(path, count, rank, execution.selection_values)
    except OSError as exc:
        raise CapacityError(f"MEA distance scratch write, selection, or cleanup failed: {exc}") from exc
    return median, {
        "algorithm": SELECTION, "distance_count": count, "rank": rank, "bandwidth": median,
        "block_shape": [min(len(reference), execution.fit_rows), len(reference)],
        "peak_scratch_bytes": backing_bytes, "scratch_cleaned": True, "disk_admission": disk,
        "generation_seconds": generated - start, "selection_and_cleanup_seconds": perf_counter() - generated,
    }


class BlockwiseME(ME_RDR):
    def __init__(self, reference, bandwidth, rows):
        self.X_ref = reference
        self.bandwidth = bandwidth
        self.device = reference.device
        sums = []
        for _, distances in distance_blocks(reference, rows):
            distances.square_().div_(-2 * bandwidth ** 2).exp_()
            sums.append(distances.sum().item())
        self.mean_K_xx = sum(sums) / (len(reference) ** 2)


class BlockwiseLOF(LOF_RDR):
    def __init__(self, reference, k, rows):
        self.rows = rows
        super().__init__(reference, k)

    def _compute_reference_lrd(self):
        n = len(self.X_ref)
        values = torch.empty((n, self.k + 1), dtype=self.X_ref.dtype)
        indices = torch.empty((n, self.k + 1), dtype=torch.int64)
        for start, distances in distance_blocks(self.X_ref, self.rows):
            end = start + len(distances)
            torch.topk(distances, self.k + 1, largest=False, dim=1,
                       out=(values[start:end], indices[start:end]))
        self.k_dist_ref = values[:, -1].clone()
        reach = torch.maximum(values[:, 1:], self.k_dist_ref[indices[:, 1:]])
        self.lrd_ref = 1.0 / (reach.median(dim=1).values + 1e-10)
