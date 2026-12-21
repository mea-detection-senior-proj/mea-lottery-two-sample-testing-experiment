# 03: Implement Official LOTTERY Weighting Experiments

**What to build:** Expose the upstream four-family weighted LOTTERY detector and run an apples-to-apples weighting experiment under its original mean-of-squares aggregation. A researcher can inspect the equal, precision and sensitivity-aware control outcomes on the same test windows while retaining the legacy unweighted official statistic as a distinct method.

**Blocked by:** 01 — Implement LOTTERY MEA End-to-End Smoke Test.

**Status:** ready-for-agent

- [ ] Adapt the upstream weighted/selection implementation to exactly ME, Mahalanobis, kNN and LOF; disable landmark expansion. Do not introduce top-N selection as an additional uncontrolled experimental factor.
- [ ] Expose three distinct named four-RDR variants: equal weights, precision weights and sensitivity-aware weights, all with the same upstream weighted mean-of-squares aggregation. Retain the original upstream unweighted statistic separately; comparisons against it are not interpreted as a pure weighting ablation.
- [ ] Preserve official raw-score, half-calibration-subset resampling logic and upstream default settings (20 resamples, Gaussian perturbation scale 0.01 where applicable). Record score variance/weight convention, perturbation parameters, random state, and each final RDR weight.
- [ ] Fit weights only on benign calibration embeddings; ensure no test data or true attacker fraction informs weights. Do not silently introduce paper-style window-specific resampling into this variant.
- [ ] Handle near-zero variance, constant scores, invalid sensitivity values or non-finite weights with documented checks; explicitly report unsupported configurations rather than bypassing the formula.
- [ ] Verify using deterministic fixtures that equal/precision/sensitivity weights do not change the aggregation family, and validate output scores and weight invariants against the declared official computation.
- [ ] Run a bounded three-weight smoke evaluation with pooled permutation for shared benign/mixed test windows and emit each method's per-window outputs, measured rates, weights and provenance. Preserve compatibility with Ticket 02's independent paper-aligned work.

Spec: Phase 1A, official-code weighting ablation.
