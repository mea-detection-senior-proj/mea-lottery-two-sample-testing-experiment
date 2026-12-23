# 01: Implement Unrestricted Attacker Evaluation Protocol

**What to build:** A researcher can opt into an expanded LOTTERY evaluation that exposes every retained attacker row as a test-pool candidate, preserves the exact ordered benign partitions and reference-only detector, and produces a bounded experiment with truthful overlap, membership, capacity, and detector artifacts. Existing reference-only, source-group-isolated full-pool, and matched modes remain unchanged.

**Blocked by:** None (can start immediately).

**Status:** completed

- [x] Add the distinct opt-in protocol `lottery-mea-expanded-unrestricted-attacker-v1` with `--expanded --unrestricted-attacker-pool` and a distinct attacker-selection policy. Reject conflicting isolated-full-pool flags, incompatible smoke/historical/matched test-lock requests, and nonfresh outputs. Allow verified aligned embeddings as inputs without adopting a matched test membership lock. Preserve all existing defaults and protocol identities.
- [x] Reproduce the canonical seeded existing grouping, normalization, deduplication, ambiguous cross-label text exclusions, and grouped 80/20 allocation before expansion. Preserve every ordered benign train, calibration, holdout, and test array and the 40:10:50 reference allocation exactly. Do not regroup benign traffic separately or change its source-group isolation.
- [x] Make all and only retained attacker rows eligible irrespective of source-group allocation. Preserve the ordered legacy and, where applicable, isolated-full-pool attacker prefix; append the remaining rows deterministically. Preserve raw exclusions, maintain effective row-purpose disjointness, and prove that no attacker is used in reference fitting, calibration, or holdout.
- [x] Persist group provenance separately from effective row-purpose membership. Audit raw/retained/removed/previous-eligible/newly-eligible/unrestricted counts, row conservation, added independently recoverable versus benign-linked attacker rows, source-group and ID overlap identities, benign group isolation, and effective row disjointness. Do not assert global source disjointness or pretend that a partially evaluated mixed group has moved intact.
- [x] Verify canonical protocol-specific supplied plans, their ordered memberships, audit, and complete seeded designs. Reject omitted, extra, duplicate, mislabelled or tampered indices and audit, changed ordered benign partitions, and cross-protocol plan substitution. Keep older strict and matched verification semantics intact.
- [x] Retain the existing expanded grid (Q20/50/100/200/500/1500; 0/1/5/10/25/100%; distinct minimum-one conditions), seeds 1/20/42, frozen normalized BGE-small-en-v1.5, four RDRs, seven variants and both decisions; preserve 200 test draws, 500 permutations, 500 fixed calibration draws, 20 weight resamples, perturbation 0.01, alpha 0.05, reference-only fitting, and established seed streams. Preserve exact representable attack compositions, actual fractions, common windows across variants, and distinct retained rows within each window; allow reuse across windows. Do not tune on test outcomes.
- [x] Reproduce benign-only test windows exactly; draw attack-containing windows from the unrestricted pool. Preserve method-specific capacity and unsupported reasons, including Q1500 paper precision/sensitivity weighting when calibration size is insufficient. Do not add replacement or change reference fractions to manufacture support.
- [x] Complete a bounded experiment through the existing experiment-runner seam using synthetic aligned embeddings, with a fresh run directory, distinct lock, input and embedding provenance, preflight, effective memberships, overlap audit, window design, fit/weight/threshold diagnostics, scores, decisions, rates, timing and a basic protocol-appropriate per-run report.
- [x] Add deterministic behavioral tests for independent, mixed-label, transitive/context-linked, duplicate, ambiguous, complete-overlap and already-complete/no-gain fixtures; verify retention, order, unchanged benign windows/fit, correct composition and unavailable cells, canonical tamper rejection, no-overwrite behavior, serial/worker parity, and unchanged legacy/isolated/matched behavior. Run relevant regressions and a bounded smoke test successfully without downloading a model.
- [x] Add a scoped ADR and glossary distinction for unrestricted attacker evaluation and cross-label overlap versus source-group-isolated full-pool evaluation. Preserve the authority and interpretation of prior ADRs and matched benchmarks. Document the opt-in invocation and scope; this is paper-inspired reference-only evaluation, not an exact reproduction or unseen-source guarantee.

Spec: LOTTERY — Unrestricted Attacker Evaluation Pool.

## Validation evidence

- New unrestricted behavioral tests: 5 passed (including bounded all-variant control/unrestricted runner and serial/worker parity).
- Existing isolated/full-pool report regression: 14 passed.
- Existing data, matched and experiment regression: 19 passed.
- Actual Model Leeching preflight independently verified: 9,923 eligible retained attacks per seed; ordered benign partitions unchanged.
