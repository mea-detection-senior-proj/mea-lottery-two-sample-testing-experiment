# 01: Implement Full-pool Attacker Evaluation

**What to build:** Add an explicit, source-group-isolated full-pool expanded evaluation mode to the existing experiment runner. A researcher can run the same generic benign and attacker inputs under a new protocol, recover every eligible unused attacker-only development group, and receive reproducible experiment artifacts without changing the historical protocol, benign membership, detector, or sampling rules.

**Blocked by:** None (can start immediately).

**Status:** complete

- [x] Expose the opt-in expanded full-pool mode with its distinct protocol identity (proposed `--expanded --full-attacker-pool` and `lottery-mea-expanded-full-attacker-v1`); reject incompatible modes and matched locks. Keep the legacy reference-only, smoke, expanded, and matched modes unchanged by default.
- [x] Reproduce the original seeded grouped allocation before expansion, preserving the exact ordered benign train, calibration, holdout, and benign test arrays and the 40:10:50 reference allocation. Preserve the existing source ID, normalized text, recognized attack context, transitive grouping, deduplication, and ambiguous cross-label handling.
- [x] Keep the ordered legacy attacker test pool as a prefix. Promote all and only whole eligible attacker-only development groups in deterministic order; remove them from their previous allocation, preserve every mixed-label development group and its unused attacker rows, and never reintroduce omitted raw rows. If no group is promotable, the attacker test pool and its order remain identical.
- [x] Verify canonical protocol-specific plans and audit retained-row conservation, unique group/key ownership, old/new and promoted attacker counts, excluded counts with reasons, moved/excluded group identities, and unchanged benign memberships. Reject tampered, incomplete, excessive, duplicated, or cross-purpose memberships rather than silently accepting any supplied plan.
- [x] Keep the expanded grid, seeds, frozen encoder and embedding normalization, four RDRs, seven method variants, two decision rules, weights, perturbation and random-stream settings, and nominal significance level unchanged. Fit and calibrate only from benign reference data. Benign-only windows reproduce the legacy seed-specific membership/order; attack-containing windows use the new eligible pool with the original random-sampling policy and are shared across LOTTERY variants.
- [x] Check exact attack counts, distinct row positions within each window, and benign/attacker, calibration, and holdout capacities separately. Preserve unsupported conditions and duplicate minimum-one conditions with the correct reasons; paper-aligned precision/sensitivity weighting cannot run at Q1500 when calibration capacity is insufficient. Do not use within-window replacement, alternate weights, or test-driven tuning.
- [x] Run a bounded full-pool experiment through the existing experiment-runner seam and emit complete protocol/selection lock, input and aligned embedding identities, ordered membership arrays, preflight and split audits, per-window scores/decisions, detector diagnostics, timing, rates, and the standard per-run report with protocol-appropriate notes. Require a fresh output directory and preserve historical runs.
- [x] Add deterministic synthetic tests with independent attack-only, mixed-label, multi-row, transitively linked, duplicate, and ambiguous groups, including full-gain and no-gain cases. Verify promotion, ordering, benign conservation, exact proportions, isolation, capacity, protocol-specific supplied-plan validation, no-overwrite behavior, and unchanged legacy/matched behavior. Verify deterministic seeded behavior and serial/worker parity under the existing runner contract.
- [x] Pass the relevant existing and new regression tests and bounded smoke run without downloading a model or requiring the full research benchmark. No favorable TPR/FPR result is required for implementation correctness.

**Spec:** [Full-pool attacker evaluation and data sufficiency](../../lottery-mea/spec-full-pool-attacker-evaluation.md), ADR 0001 and ADR 0002.

## Implementation evidence

- Implemented in `lott/mea_data.py` and `lott/mea.py`; regression coverage in `tests/test_mea_full_pool.py`.
- Full suite: 52/52 tests passed (14.408 s), including bounded legacy/full fixture runs, report generation, exact benign membership/decisions, numeric tolerance 1e-10, serial/worker parity, no-overwrite, and legacy/matched regressions.
- Real MeaeQ preflight confirmed the historical ordered benign partitions/windows and attacker prefixes, 1,536 eligible attack rows for each seed, and all expected capacity changes.

