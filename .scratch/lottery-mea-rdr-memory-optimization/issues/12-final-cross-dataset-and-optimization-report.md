# 12: Final Cross-dataset & Optimization Report

**What to build:** A researcher receives an auditable final report of what changed, verified behavior before/after, actual resource trade-offs, accepted default and the status/results of all previously blocked dataset experiments, with sufficient evidence to reproduce the work.

**Blocked by:** 10 (Recover Smaller Blocked Datasets), 11 (Recover Large MNLI Datasets).

**Status:** ready-for-agent

- [ ] Summarize before/after algorithmic behavior (Full Matrix versus exact disk-backed median/blockwise ME/LOF), preserved statistical invariants, CPU Float64 scope, theoretical matrix size versus measured process-tree memory, disk requirement, selection/fit/runtime trade-offs and why reduced RAM does not imply reduced quadratic computation time.
- [ ] Link authentic control/implementation-transition evidence, full baseline and 54-configuration comparison reports for Model Leeching and MeaeQ SST-2, numerical differences within 1e-10, exact discrete outcomes/minimum-window checks, regression/smoke results, measured matched benchmarks and actual documented default-promotion gate. If evidence is invalid or incomplete, report that rather than claiming accepted optimization.
- [ ] Consolidate status for all 18 datasets/variants in the prior batch scope: preserve the 11 historical verified studies as historical, separately identify the seven attempted recovery datasets, and distinguish new verified completion, capacity/feasibility blocking, interruption, verification failure and other failure. Record actual blocker/resources and measured progress for every remaining case.
- [ ] Produce machine-readable comparable cross-dataset query, supported-window and minimum-window summary tables only for verified completed datasets, with separate provenance/backend/dataset-variant identity and exact all-seed joint TPR >= 90% / FPR <= 5% definitions. Preserve unsupported/nonrepresentable reasons; do not impute blocked runs as zero, combine variants as independent evidence or select a new default RDR subset from test labels.
- [ ] Provide reproducible commands, per-backend and per-run lock/transition references, capacity estimates and measured profiles, temporary file cleanup status, checkpoints and explicit remaining follow-ups. Keep report and recovery outputs fresh and do not overwrite prior results.
- [ ] Update experiment documentation with accepted implementation/promotion design and reproduction details, limitations, current capacity and archived comparison procedure. State that the result is an implementation optimization on the existing reference-only exploratory protocol, not improved statistical power, matched Deep Kernel superiority or independent validation.
- [ ] Validate that report counts and summary records agree with the actually verified source artifacts and checkpoint statuses; provide a completion checklist covering every spec requirement, tests, gate decisions and any remaining blockers. Do not mark an unfinished data set or unverified stage successful.

Spec: LOTTERY MEA - Exact RDR Memory Optimization and Capacity Recovery.
