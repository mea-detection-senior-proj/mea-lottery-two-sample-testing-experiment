# 04: Implement Paper-Aligned Weighting Experiments

**What to build:** Add inverse-uncertainty precision and sensitivity-aware weights to the paper-aligned squared-mean detector, comparing them with its equal-weight control. Researchers can evaluate whether reference-only uncertainty-guided weighting helps without changing the test statistic family or fitting to attacker examples.

**Blocked by:** 02 — Implement Paper-Aligned LOTTERY.

**Status:** ready-for-agent

- [ ] Resample size-m subsets without replacement from benign reference calibration data and estimate each RDR's uncertainty from variance of resampled standardized-score means, rather than raw scores or fixed half-calibration subsets.
- [ ] Implement distinct paper-aligned equal, inverse-uncertainty precision, and sensitivity/uncertainty weighting options using the paper's stated sensitivity definition on mildly perturbed benign calibration embeddings. Use the declared initial 20 resamples and perturbation scale 0.01 as defaults where relevant, and identify them as project defaults.
- [ ] Reuse the four fitted RDRs across window sizes; compute paper-aligned weights separately by known window size, never by attack fraction. Record uncertainty, sensitivity, scale, random streams, and final weights.
- [ ] Preflight that calibration capacity exceeds the requested subset size m. Mark unsupported size-m weighting when this is not feasible or numerically meaningful; do not change the sample size, duplicate queries within a subset, or silently switch to equal weights.
- [ ] Retain paper-aligned weighted squared-mean aggregation with the identical four RDRs and standardization for each weighting scheme. Use a consistent declared variance and sensitivity convention and ensure all numerical guards are explicit.
- [ ] Validate on hand-computable and deterministic cases that weights depend only on reference calibration data, that weighting responds to the declared window size, and that constant/degenerate RDR outcomes are handled with auditable diagnostics. Test pooled-permutation decisions using the resulting frozen weights.
- [ ] Run a bounded paired equal/precision/sensitivity smoke evaluation at two feasible window sizes on shared benign/mixed windows. Report score, decision, weight, calibration-capacity and configuration diagnostics with a separate method identity for each case.

Spec: Phase 1A, paper Sections 4.3–5, window-specific uncertainty-guided weighting.
