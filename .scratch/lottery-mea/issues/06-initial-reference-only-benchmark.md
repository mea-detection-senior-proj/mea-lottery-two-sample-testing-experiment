# 06: Run Initial Reference-Only LOTTERY Benchmark

**What to build:** Execute the first reference-only LOTTERY benchmark on `model_leeching` after correctness and smoke tests pass. Researchers receive reproducible, complete results for the agreed initial grid, official and paper-aligned statistic identities, the three weighting schemes, and both decision rules, including unfavorable or unsupported outcomes.

**Blocked by:** 05 — Implement Fixed Threshold Calibration.

**Status:** ready-for-agent

- [ ] Lock the input identity, frozen BGE embeddings, grouping policy, reference split, method/statistic/weight/decision identities, sampling and random streams, numerical settings, and availability audit before full evaluation; preserve upstream default RDR settings rather than tuning on results.
- [ ] Run seeds 1, 20, and 42; grouped 80/20 development/test with benign-only 40:10:50 reference split; detection windows 200 and 500; attack fractions 0%, 5%, 10%. Use 200 test draws per supported condition, 500 permutations for pooled tests, 500 benign calibration windows for fixed thresholds, and the declared weighting defaults.
- [ ] Use identical test windows within each seed/condition across LOTTERY variants. Check realized attack counts, within-window uniqueness, purpose-separated group membership, and paper-aligned calibration capacity; retain failed/unsupported conditions with reasons.
- [ ] Run the original official unweighted identity, official four-RDR mean-of-squares equal/precision/sensitivity variants, and paper-aligned squared-mean equal/precision/sensitivity variants, with both decision rules as applicable. Distinguish the original unweighted statistic from the equal-weight weighting control.
- [ ] Persist per-window scores, rejects, p-values or thresholds, per-RDR and weighting diagnostics, elapsed time, resolved configuration, input identity, protocol/version identities and capacity reports. Capture enough provenance to reproduce the run without changing locked test data.
- [ ] Summarize per-seed TPR and measured benign FPR, descriptive three-seed mean/standard deviation, passing-seed counts and minimum effective evaluated window at TPR >= 90% and FPR <= 5% separately by attacker fraction. Report not reached/unavailable rather than extrapolating. Separate implementation correctness from empirical target attainment.
- [ ] Create comparison tables/plots and a concise experimental report covering exact variants, weight and calibration ablations, nominal-vs-measured FPR, caveats about dependent repeated draws/development-exposed traffic, and all outcomes. Do not claim unseen attack-family detection or source-population guarantees from these data.
- [ ] Verify correctness/smoke tests and artifact completeness; document failed conditions transparently and do not silently adapt thresholds or hyperparameters using test outcomes. The reference-only protocol and outputs remain identified separately from the later matched MMD comparison.

Spec: Phase 1A — initial research benchmark. Failure to reach the research TPR/FPR target is a valid result, not by itself an implementation failure.
