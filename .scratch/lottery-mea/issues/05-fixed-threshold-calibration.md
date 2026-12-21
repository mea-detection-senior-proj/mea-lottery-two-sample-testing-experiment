# 05: Implement Fixed Threshold Calibration

**What to build:** Evaluate a LOTTERY Adapted fixed-percentile decision rule beside pooled permutation across the already implemented official and paper-aligned variants. A researcher can compare how the decision rule affects false positives and detection power while holding the four-RDR statistic, weights, and evaluation windows fixed.

**Blocked by:** 03 — Implement Official LOTTERY Weighting Experiments; 04 — Implement Paper-Aligned Weighting Experiments.

**Status:** ready-for-agent

- [ ] Provide a separate method/decision identity for empirical benign 95th-percentile thresholding, without altering the official or paper-aligned pooled-permutation variants.
- [ ] Generate benign-only calibration windows from the independent reference holdout, with distinct queries within each draw; use 500 calibration windows for each supported research-benchmark size, and allow smaller deterministic smoke settings.
- [ ] For each detector variant, seed and known window size, compute the chosen aggregate statistic on the benign calibration windows and freeze the threshold before test evaluation. Keep the percentile and strict rejection convention explicit and consistent with the declared comparison policy.
- [ ] Reuse the same RDR fit, standardization and weighting semantics when switching between pooled-permutation and fixed threshold. No attack example, held-out benign evaluation row, test outcome, or true attack fraction may determine calibration or threshold.
- [ ] Preflight holdout capacity; record unsupported conditions and the reason rather than generating within-window duplicate queries. Report the empirical calibration exceedance and held-out measured FPR separately from the 5% nominal target.
- [ ] Test deterministic percentile and tie behavior, threshold freezing, data isolation, and p-value/threshold decision distinctions with fixtures across official and paper-aligned variants.
- [ ] Produce a bounded end-to-end comparison for all implemented weighting/statistic identities on the same test windows, with per-window output, measured TPR/FPR, fixed thresholds or p-values, and run protocol provenance. Do not claim stream-level or population-level FPR control from these results.

Spec: Phase 1A, calibration and evaluation decisions.
