# 02: Disk-backed Exact Median

**What to build:** A researcher can compute the existing MEA global bandwidth exactly from the complete benign reference pool with bounded RAM and task-owned temporary disk storage, using a controlled preliminary opt-in fitting path. The full-matrix backend remains the accepted default.

**Blocked by:** 01 (Preserve Historical Control & Provenance).

**Status:** implemented and verified on focused cases

- [x] Define a validated MEA backend/execution configuration seam that can distinguish full-matrix control from the candidate exact blockwise computation. Keep the existing default and upstream generic LOTTERY behavior unchanged at this stage.
- [x] Stream CPU Float64 Euclidean pairwise distances to disk in bounded row blocks using all n*n ordered pairs, including diagonals, both directions and duplicates. Preserve the original distance computation and existing finite-value/degeneracy checks; no forced diagonal-zero, symmetry shortcut, subsampling or precision change.
- [x] Implement disk-backed exact lower-median selection, zero-based rank floor((n*n-1)/2), with 64-bit-safe pair counts and indices. Read/partition/select through bounded working memory; never materialize or copy the whole distance file into RAM. Validate selected rank, population count, finite result and bandwidth floor. Multiple bounded scans of stored values are allowed, but no substitution of sampled median or repeated pair-generation strategy.
- [x] Record selection identity, block shape, distance count, rank, bandwidth, scratch bytes and stage timing. Respect explicit resource limits and refuse execution if the complete backing file, selection workspace, output and safety reserve cannot fit on the intended disk.
- [x] Create a fresh run-owned temporary location; handle interrupted/incomplete writes, close files before cleanup, remove only verified task-owned files, and report cleanup failures. Never reuse an incomplete distance file or touch historical data.
- [x] Integrate the exact bandwidth calculation with the existing MEA reference fitting seam as a staged opt-in path. Demonstrate that a bounded detector fixture can be fit/scored using the exact bandwidth while still supporting the legacy control. Do not claim the whole backend is memory-bounded until ME and LOF are optimized.
- [x] Test exact median against a full-matrix oracle for odd/even population size, lower-median convention, all ordered pairs/diagonal, duplicates, equal distances, partial row blocks and invalid/degenerate values. Test count/rank arithmetic beyond 32-bit range without giant allocation; test insufficient disk, bounded read sizes, interrupted writes and safe cleanup. Require exact rank selection on stored values and numerical control parity at absolute/relative 1e-10.
- [x] Produce focused test evidence and a small before/after bandwidth parity example; keep statistical formulas, score orientation and runtime precision unchanged.

Spec: LOTTERY MEA - Exact RDR Memory Optimization and Capacity Recovery.

The exact selector matched the Torch lower median on complete ordered pairs. Focused tests covered small chunks, duplicates, uneven tails, invalid values, interrupted selection, insufficient disk, and MNLI-sized count arithmetic. Full window parity and promotion are tracked by later tickets.
