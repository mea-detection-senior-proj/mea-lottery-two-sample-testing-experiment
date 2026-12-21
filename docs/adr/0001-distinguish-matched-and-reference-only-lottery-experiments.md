---
status: accepted
---

# Distinguish the matched benchmark, reference-only data-efficiency experiment, and LOTTERY formulations

Evaluate LOTTERY as a reference-only two-sample detector without fitting from attacker examples. Maintain a primary comparison against the existing MMD detectors on matched held-out test traffic and a separate experiment investigating the data-efficiency benefit of reference-only learning. Results from different test protocols must retain their identities rather than be interpreted as matched comparisons.

Sequence the implementation and experimentation by investigating reference-only LOTTERY according to the paper first, then benchmarking against the existing grouped 80/20 MMD comparison protocol on shared test windows.

Start with a single grouped 80/20 split per experimental seed for the reference-only pipeline; no attacker queries on the development side are used to fit LOTTERY. Keep source groups intact and reserve test-side benign and attacker traffic for evaluation. Grouped 5-fold cross-testing is a deferred research item, not part of initial implementation: investigate whether out-of-fold test eligibility across all attacker groups improves the data-efficiency evaluation without breaking source-group isolation, and quantify the increased fitting cost and limitations before adopting it.

The initial study uses the local `model_leeching` data and the existing frozen BGE-small query embedding, without response features or additional distance features. Begin with the four base RDR families (ME, Mahalanobis, kNN, LOF). Implement and report the official-code and paper-aligned statistical formulations separately; additional landmark RDRs, MMD, and pseudo-energy are not part of the initial four-RDR comparison. Evaluate random-sampled windows first and sequential detection subsequently.

Use all eligible benign development queries as the reference pool (never include held-out benign test queries). Compare pooled permutation testing with an explicitly identified benign-calibrated percentile-threshold variant. Compare equal, precision, and sensitivity-aware weights, controlling the aggregation formula within weighting ablations. Begin with the existing 200- and 500-query benchmark window sizes; expand to 20, 50, 100, 200, 500, and 1,500 after confirming pipeline correctness. Actual attacker counts and unsupported grid cells must be identified.

Calibrate the fixed 95th-percentile threshold using benign windows drawn from the independent reference holdout, never from the benign evaluation test pool. Preserve the upstream weighting procedure in the official-code variant; paper-aligned uncertainty weighting is window-size-specific while reusing the fitted RDRs. No weight or threshold may use the true attacker fraction. Begin with upstream RDR hyperparameters and numerical checks, deferring tuning to a separately identified follow-up. Use seeds 1, 20, and 42; 500 permutations, 500 fixed-threshold calibration windows and 200 test-window draws per supported condition, a nominal FPR target of 5%, and an empirical TPR target of 90%. For small windows, evaluate exactly representable requested attacker fractions and report the minimum-one-attacker condition separately, with its actual fraction; do not label duplicate or rounded conditions as exact 1% attacks.

Use the upstream initial reference split of 40% training, 10% calibration, and 50% holdout by intact development-side groups. Audit the actual counts before executing. Revisit that allocation if window-size-specific calibration cannot support the expanded grid; a revised split requires a fresh locked protocol and rerunning the relevant comparison grid rather than combining incompatible results. Test at the highest practical experiment-runner seam with focused mathematical and leakage/capacity checks.

## Rationale

Reference-only learning removes the need to spend attacker data on detector fitting, but a different allocation of test traffic confounds a direct comparison with an attack-informed MMD detector. Maintaining separate evaluation protocols preserves the interpretation of each research question. The upstream source and paper also contain different aggregation and weighting formulas; keeping separately identified variants avoids attributing an implementation difference to the published formulation.

## Follow-up decisions

Expanded-grid reference capacity, hyperparameter tuning, grouped 5-fold cross-testing, and the deferred sequential alarm protocol remain follow-up research decisions. The initial study is specified separately. This ADR records the confirmed design, not a completed experiment or implementation.
