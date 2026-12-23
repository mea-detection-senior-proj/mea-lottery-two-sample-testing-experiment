# 05: Resource-aware MEA Pipeline

**What to build:** A researcher can select the integrated exact blockwise MEA backend in both the baseline and RDR study pipelines and safely plan its execution before any large allocations. A resource-aware preflight and resumable orchestrator replace the unconditional full-matrix capacity estimate for the candidate.

**Blocked by:** 02 (Disk-backed Exact Median), 03 (Blockwise ME-RDR), 04 (Blockwise LOF-RDR).

**Status:** ready-for-agent

- [ ] Assemble the exact candidate from disk-backed bandwidth, blockwise ME, blockwise LOF and unchanged kNN/Mahalanobis behavior. Keep CPU Float64 arithmetic, all four RDRs, original score/scaling logic, statistical settings and explicit Full Matrix mode. Keep the candidate opt-in pending acceptance.
- [ ] Propagate validated backend/execution settings through normal MEA baseline, RDR analysis/ablation runner and worker entry points. Persist requested/resolved backend, fit/scoring blocks, disk algorithm, dtype/device, resource budget, seeds, threads/workers, and execution provenance separately from scientific geometry/diagnostics.
- [ ] Implement conservative stage-aware estimates using actual per-seed training/embedding shape, distance/kernel blocks, selection workspace, disk backing bytes, reference/input bank, LOF arrays, scoring/calibration/weighting, window and report storage and worker replication. Include safety reserves and output space, check real available RAM/disk before allocation, adapt fit blocks and where unavoidable scoring batches, and validate overrides. Do not conflate block size with detection window size.
- [ ] Use serial seed workers for large datasets and ensure disk workspace cannot be multiplied by uncontrolled concurrency. Preserve established scoring batches for historical validation where feasible; document and verify any resource-driven batch adjustment. Recheck admission before relevant stages, seeds and datasets.
- [ ] Safely refuse infeasible exact runs without skipping families, reducing precision, sampling references or changing the test grid. Distinguish resource and feasibility blocking from statistical unavailability, other execution failures and failed verification.
- [ ] Add checkpoint-safe orchestration with fresh destinations, validated resume, current/exact backend-aware capacity records, and explicit success/blocked/failed/interrupted status per dataset/stage. Never overwrite the previous queue or use an incomplete baseline as a valid study source; clean only owned temporary assets.
- [ ] Implement measurement support for actual process-tree peak RAM (with sampling policy/limitations), temporary scratch file/peak bytes and stage/total wall-clock time. Record run settings and distinguish observed measurements from resource estimates.
- [ ] Demonstrate normal opt-in bounded baseline execution and a bounded fresh candidate baseline-to-study pipeline on identical settings. Verify configuration resolution in both entry points, stage admission and resource estimates for MNLI shape without allocating its matrix; test insufficient RAM/disk, invalid overrides, safe worker limits, failure/cleanup/resume cases. Run existing relevant tests and retain the historical default.

Spec: LOTTERY MEA - Exact RDR Memory Optimization and Capacity Recovery.
