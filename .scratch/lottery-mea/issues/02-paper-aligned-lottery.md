# 02: Implement Paper-Aligned LOTTERY

**What to build:** Extend the established smoke experiment with an explicitly named paper-aligned, four-RDR, equal-weight LOTTERY detector. A researcher can run official-code and paper-aligned detectors on the same benign and mixed windows and observe independent scores, decisions and formula diagnostics without conflating their statistical formulations.

**Blocked by:** 01 — Implement LOTTERY MEA End-to-End Smoke Test.

**Status:** complete

- [x] Reuse the same frozen input embedding representation, reference-only fitting, group-disjoint pools, RDR defaults and test windows produced by the experiment runner.
- [x] Standardize each RDR using benign reference calibration statistics, then implement paper Section 4.3 squared-mean aggregation: sum the squared means of standardized per-query RDR scores, with equal weights across the four families.
- [x] Preserve the original official-code unweighted mean-of-summed-scores statistic as a separate named method, not a synonym for the paper-aligned variant.
- [x] Implement the paper-aligned pooled-permutation threshold using the observed statistic and 500 null draws at the full experiment setting; record plus-one p-value as well as the explicit quantile/strict-rejection/tie rule.
- [x] Reuse fitted reference geometry across window sizes and attack fractions; no method selects parameters using the true incoming attacker fraction or test labels.
- [x] Use small hand-computable fixtures where mean, squared mean, and mean of squares differ to validate exact formula identities and permutation decisions. Check constant/near-zero calibration scales and non-finite scores through the experiment seam.
- [x] Run a paired smoke comparison with both equal-weight detector identities on the same windows and report per-method scores, decisions, TPR/FPR, configuration and provenance. The upstream detector remains runnable without modification of its formula.

Spec: Phase 1A, four-RDR model and variant identities; paper Sections 4.3–4.4.
