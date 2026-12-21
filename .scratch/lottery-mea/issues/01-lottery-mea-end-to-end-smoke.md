# 01: Implement LOTTERY MEA End-to-End Smoke Test

**What to build:** A narrow, complete reference-only Model Extraction Detection experiment using the original four-RDR LOTTERY implementation. A researcher can supply existing traffic records or a deterministic embedding fixture, run a small grouped experiment, and receive an audited split, per-window scores and decisions, and a TPR/FPR summary. This establishes the reusable experiment-runner seam without prematurely running the full benchmark.

**Blocked by:** None (can start immediately).

**Status:** ready-for-agent

- [ ] Read the `model_leeching` benign and attacker JSONL schema (`id`, `index`, `query`); reject invalid input explicitly. Dataset label is used only to construct/evaluate experimental windows, not as a detector feature. Keep the original LOTTERY experiments working.
- [ ] Support the frozen BGE-small-en-v1.5 query embedding representation and verified cached/locked embeddings; validate identity, normalization, row order, and input integrity before reuse. Provide a small no-download embedding fixture for routine testing.
- [ ] Implement seeded grouped 80/20 development/test allocation using ID, normalized text, and available attacker context, with the existing MEA deduplication/ambiguity policy. Report actual group and row counts, and audit disjointness.
- [ ] Allocate all eligible development-side benign traffic into intact reference train/calibration/holdout groups targeting 40:10:50. Do not use development-side attacker traffic or held-out test traffic for RDR fitting, standardization, weights, or reference calibration. Verify isolation on fixtures with shared IDs, normalized text, source contexts, and cross-label ambiguity.
- [ ] Construct deterministic benign and mixed detection windows with distinct queries within each window; record requested/actual attacker counts and fractions, and fail or mark unsupported conditions when capacity is insufficient. Repeated draws may reuse records across windows, but are identified as dependent finite-pool draws.
- [ ] Fit the four upstream RDRs (ME, Mahalanobis, kNN, LOF), using declared upstream default parameters and benign-only score standardization. Preserve the upstream unweighted `LoTT` aggregation identity; do not silently replace it with the paper's squared-mean formulation. Report invalid/degenerate numerical conditions and explicit safeguards.
- [ ] Produce a pooled-permutation decision with plus-one p-value, original strict p < 0.05 rule, and configurable permutation count (500 for the research benchmark). Include the holdout and observed window in the permutation pool, not in RDR fitting. Test statistic and tie behavior on deterministic fixtures.
- [ ] Run an end-to-end synthetic fixture and a bounded, single-seed smoke experiment on the existing dataset/verified embeddings if available. Emit split and capacity audits, method identity, resolved configuration, per-window scores/rejects, measured TPR/FPR, and run provenance. Do not present the smoke run as the full benchmark or as proof of superior detection.
- [ ] Include reproducibility, leakage, numerical stability, and insufficient-data tests at the highest practical experiment-runner seam; verify the existing upstream API/experiments are not broken.

Spec: LOTTERY for Model Extraction Detection — Experiment Specification (Phase 1A).
