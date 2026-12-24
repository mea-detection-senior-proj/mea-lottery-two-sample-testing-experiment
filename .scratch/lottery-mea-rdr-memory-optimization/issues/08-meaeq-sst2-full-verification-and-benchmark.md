# 08: MeaeQ SST-2 Full Verification & Benchmark

**What to build:** A researcher receives an independent second mandatory real-data implementation-transition validation and measured resource comparison on the existing MeaeQ SST-2 unrestricted evaluation.

**Blocked by:** 06 (Controlled Backend Parity Verification).

**Status:** complete

- [x] Verify and reuse the actual archived MeaeQ SST-2 unrestricted baseline and verified multi-dataset study, frozen row-aligned BGE bank, authentic Full Matrix source/runtime evidence and exact ordered reference/evaluation/window memberships. Select the original SST-2 study rather than its projection or regularized variants; preserve every historical run.
- [x] Produce any needed authentic Full Matrix control/diagnostic evidence in a fresh destination and verify it against the archive. Run the opt-in blockwise CPU Float64 baseline with the unchanged expanded protocol, all original methods/weights and both decisions, followed by the full 54-configuration ablation and query-level analysis.
- [x] Check all comparable numerical geometry, calibration, query diagnostics, RDR scores, statistics, weights, thresholds and p-values within absolute/relative 1e-10 and exact seed/window/record membership, ranks/rejection, counts, supported/unavailable reasons, TPR/FPR and minimum evaluated windows. Check expected full-grid counts, not just an aggregate or all-four parity.
- [x] Measure actual process-tree peak fitting and end-to-end RAM, temporary disk consumption and runtime for matched Full Matrix and blockwise executions. Match CPU/runtime, inputs, memberships, protocol and worker/thread settings; report memory improvement, time/disk cost and measurement limitations.
- [x] Preserve fresh verified output and provenance, reproducible commands, full parity report, measured benchmark evidence and any failures. Demonstrate measured fitting-memory reduction and all required parity before passing the second mandatory promotion gate; leave gate unsatisfied if mismatch persists.

Spec: LOTTERY MEA - Exact RDR Memory Optimization and Capacity Recovery.

The 1,152-row candidate matched 1,571,374 archived CSV records at zero observed numerical deviation. Sampled fitting peak resident memory dropped from 772,304,896 to 672,452,608 bytes, a 99,852,288-byte reduction (12.9%). The initial and accepted candidate runs are retained separately.
