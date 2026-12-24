# 05: Resource-aware MEA Pipeline

**What to build:** A researcher can select the integrated exact blockwise MEA backend in both the baseline and RDR study pipelines and safely plan its execution before any large allocations. A resource-aware preflight and resumable orchestrator replace the unconditional full-matrix capacity estimate for the candidate.

**Blocked by:** 02 (Disk-backed Exact Median), 03 (Blockwise ME-RDR), 04 (Blockwise LOF-RDR).

**Status:** complete

- [x] Assemble the exact candidate from disk-backed bandwidth, blockwise ME, blockwise LOF and unchanged kNN/Mahalanobis behavior. Keep CPU Float64 arithmetic, all four RDRs, original score/scaling logic, statistical settings and explicit Full Matrix mode. Keep the candidate opt-in pending acceptance.
- [x] Propagate validated backend/execution settings through normal MEA baseline, RDR analysis/ablation runner and worker entry points. Persist requested/resolved backend, fit/scoring blocks, disk algorithm, dtype/device, resource budget, seeds, threads/workers, and execution provenance separately from scientific geometry/diagnostics.
- [x] Implement conservative stage-aware estimates using actual per-seed training/embedding shape, distance/kernel blocks, selection workspace, disk backing bytes, reference/input bank, LOF arrays, scoring/calibration/weighting, window and report storage and worker replication. Include safety reserves and output space, check real available RAM/disk before allocation, adapt fit blocks and where unavoidable scoring batches, and validate overrides. Do not conflate block size with detection window size.
- [x] Use serial seed workers for large datasets and ensure disk workspace cannot be multiplied by uncontrolled concurrency. Preserve established scoring batches for historical validation where feasible; document and verify any resource-driven batch adjustment. Recheck admission before relevant stages, seeds and datasets.
- [x] Safely refuse infeasible exact runs without skipping families, reducing precision, sampling references or changing the test grid. Distinguish resource and feasibility blocking from statistical unavailability, other execution failures and failed verification.
- [x] Add checkpoint-safe orchestration with fresh destinations, validated resume, current/exact backend-aware capacity records, and explicit success/blocked/failed/interrupted status per dataset/stage. Never overwrite the previous queue or use an incomplete baseline as a valid study source; clean only owned temporary assets.
- [x] Implement measurement support for actual process-tree peak RAM (with sampling policy/limitations), temporary scratch file/peak bytes and stage/total wall-clock time. Record run settings and distinguish observed measurements from resource estimates.
- [x] Demonstrate normal opt-in bounded baseline execution and a bounded fresh candidate baseline-to-study pipeline on identical settings. Verify configuration resolution in both entry points, stage admission and resource estimates for MNLI shape without allocating its matrix; test insufficient RAM/disk, invalid overrides, safe worker limits, failure/cleanup/resume cases. Run existing relevant tests and retain the historical default.

Spec: LOTTERY MEA - Exact RDR Memory Optimization and Capacity Recovery.

The promoted runner completed and verified both stages of ME_BERT_sst2_random using a maximum training size of 21,426 rows. Sampled baseline and study RAM peaks were 1.83 and 1.91 GiB. Both stages sampled a 3.42 GiB scratch peak, followed by successful cleanup. The new checkpoint and stage hashes were used to generate a separate summary combining this result with 11 historical verified studies.

An interrupted SQuAD random baseline was preserved in its original attempt folder. The queue rechecked the saved embedding bank and finished a fresh baseline attempt, then verified the study.
