# LOTTERY for Model Extraction Detection — Experiment Specification

Status: ready-for-agent

Scope: Initial reference-only LOTTERY experiment and subsequent matched MMD benchmark; expanded-grid and streaming research explicitly separated. No implementation tickets have been created.

Follow-up: [Full-pool attacker evaluation and data sufficiency](spec-full-pool-attacker-evaluation.md) is a separate ready-for-agent spec under ADR 0002. It leaves this historical protocol, its completed tickets, and its experiment outputs unchanged.

## Problem Statement

The existing Model Extraction Detection project learns an attack-informed deep kernel from benign and attacker query embeddings and compares detection windows with benign reference traffic using MMD. Small detection windows and scarce attack queries motivate a reference-only alternative. The project has both historical benign traffic and labeled experimental attack traffic, but the incoming window is not labeled at detection time. A detector must identify statistical departures from benign traffic without claiming that every unusual query is a proven extraction attack.

LOTTERY (Tian et al., ICML 2026) is designed for asymmetric two-sample testing: learn representations exclusively from reference data and reserve incoming samples for testing. The project needs to determine empirically whether this approach improves low-query detection or data efficiency relative to existing MMD detectors. Existing LOTTERY source formulas differ in important ways from the paper, and `model_leeching` has shared source IDs across its benign and attacker records. Both issues must be handled explicitly rather than silently conflating methods or allowing source-group leakage.

## Solution

Adapt LOTTERY to the existing frozen BGE query embeddings while retaining its four base Reference-Dependent Representation (RDR) families. Fit representations, score standardization, and weights using benign reference traffic only. Score whole detection windows, not individual attacker identities. Evaluate official-code and paper-aligned formulations as separately named methods, compare equal, precision, and sensitivity-aware weights within controlled aggregation formulas, and compare pooled permutation with a benign-calibrated fixed threshold.

First validate and evaluate the reference-only LOTTERY pipeline on `model_leeching`, using one grouped 80/20 split per seed. Then perform a matched comparison against the existing RBF and Deep Kernel MMD benchmark on the same test memberships and windows. Keep the reference-only data-efficiency study and matched benchmark protocol identities separate even if some test windows coincide. Do not infer independent confirmation from reused development-exposed data.

## User Stories

1. As a researcher, I want to load the existing benign and attacker query records, so that I can evaluate LOTTERY without recreating datasets.
2. As a researcher, I want the same frozen BGE encoder and normalization as the MMD benchmark, so that differences are attributable to detection methods rather than embedding changes.
3. As a researcher, I want to reuse verified embeddings, so that I avoid repeated expensive encoding and preserve comparator identity.
4. As a researcher, I want ID, normalized-text, and recognized source-context grouping, so that paired or duplicate source traffic does not cross partitions.
5. As a researcher, I want to audit eligible data counts and group membership, so that I know which experiments are feasible.
6. As a researcher, I want all eligible development-side benign traffic available to the reference-only method, so that I do not waste benign data.
7. As a researcher, I want distinct reference training, calibration, and holdout subsets, so that fitting, standardization, and testing use their intended data.
8. As a researcher, I want zero attacker samples used for fitting, weight estimation, standardization, and threshold calibration, so that the detector genuinely learns from benign references only.
9. As a researcher, I want held-out benign and attacker test pools, so that measured FPR and TPR are based on evaluation windows rather than fitting samples.
10. As a researcher, I want the four original RDR families available individually, so that I can inspect each family's contribution and implement the original collection faithfully.
11. As a researcher, I want official-code and paper-aligned formulations named separately, so that discrepancies are transparent and reproducible.
12. As a researcher, I want equal, precision, and sensitivity-aware weighting variants, so that the benefit of uncertainty-guided aggregation can be evaluated.
13. As a researcher, I want controlled aggregation formulas within weighting ablations, so that a formula change is not mistaken for a weighting effect.
14. As a researcher, I want score standardization estimated solely on benign calibration data, so that heterogeneous RDR scales are comparable without attack information.
15. As a researcher, I want a pooled permutation decision rule, so that I can study the LOTTERY paper's testing procedure.
16. As a researcher, I want a separately identified fixed percentile threshold, so that I can compare it with the calibration strategy of the existing MEA detector.
17. As a researcher, I want parameter and numerical diagnostics, so that unstable covariance, constant scores, invalid bandwidths, or degenerate weights do not silently invalidate results.
18. As a researcher, I want reusable fitted RDRs for each seed, so that different window sizes and attack fractions do not unnecessarily relearn the reference geometry.
19. As a researcher, I want paper-aligned weights computed for each evaluated window size, so that uncertainty estimation follows the specified batch size.
20. As a researcher, I want deterministic benign, mixed, and pure-attack window generation, so that each supported condition is reproducible.
21. As a researcher, I want exact realized attacker counts and fractions, so that one attacker in a small window is not mislabeled as a nominal 1% condition.
22. As a researcher, I want unsupported conditions and their capacity reasons reported, so that evidence is not manufactured by duplicate queries within a window.
23. As a researcher, I want initial window sizes 200 and 500, so that I validate the pipeline against the existing calibration benchmark conditions before extending the grid.
24. As a researcher, I want the existing MMD comparator's exact test indices and embeddings reused, so that the primary comparison is genuinely paired.
25. As a researcher, I want separate result identities for reference-only and matched studies, so that different evaluation protocols are never presented as the same experiment.
26. As a researcher, I want per-window statistics, decisions, and calibration information, so that I can audit disagreements between methods.
27. As a researcher, I want per-seed and three-seed descriptive TPR/FPR outcomes, so that high-performing seeds cannot conceal failures.
28. As a researcher, I want minimum effective window size and attack-fraction-specific outcomes, so that I can assess the low-query objective where the tested grid supports it.
29. As a researcher, I want timing, implementation/version identities, and saved resolved configurations, so that experiments can be repeated and computational cost compared.
30. As a researcher, I want complete results regardless of performance, so that a failed target is a valid experimental finding rather than a reason to discard runs.
31. As a researcher, I want an explicitly scoped expanded-grid follow-up, so that I can test smaller windows without changing the initial benchmark silently.
32. As a researcher, I want grouped 5-fold cross-testing recorded as deferred research, so that we can investigate using all attack groups out-of-fold without postponing the first implementation.

## Implementation Decisions

### Study scope and sequencing

- Phase 1A: reference-only LOTTERY adaptation and validation on `model_leeching`; random-sampled detection windows; one grouped 80/20 split per seed. Evaluate without requiring that the existing MMD baselines be rerun first.
- Phase 1B: matched comparison using the existing grouped 80/20, separate-resampled Calibration B rerun. The verified comparator contains RBF and Deep Kernel MMD, seeds 1, 20, 42, window sizes 200 and 500, and attacker fractions 0%, 5%, and 10%. Reuse the locked test windows and encoding identity, not just matching seeds. If the comparator cannot be loaded and verified, stop the matched claim and produce a new locked shared benchmark rather than substituting historical aggregates.
- Phase 2: expand the random-window grid to 20, 50, 100, 200, 500, and 1,500 and requested fractions 0%, 1%, 5%, 10%, 25%, and 100%. This is a planned follow-up once initial results and capacity have been checked. If reference allocation changes, rerun relevant conditions under the new lock; do not merge incompatible protocols.
- Sequential/streaming detection, all-attacker-group evaluation via grouped 5-fold cross-testing, landmark RDRs, other metrics, and hyperparameter tuning are deferred and do not block Phase 1.

### Traffic, splits, and features

- Read explicit `id`, `index`, and `query` fields from the local JSONL dataset. There is no response field in the inspected files. Labels represent dataset pool membership only; they are not detector inputs.
- Use the frozen `BAAI/bge-small-en-v1.5` query representation with the same encoder identity, normalization, and query prefix as the existing benchmark. Reuse cache/locked embeddings only after checking data, index alignment, encoder identity and integrity; a changed encoder or data version requires a distinct run.
- Perform seeded 80/20 allocation of intact source groups, using the existing MEA grouping policy based on shared ID, normalized text and recognized attacker context. Remove/handle ambiguous cross-label text according to the existing policy and record deduplication. Match the existing test partition exactly for the paired benchmark.
- Within the development-side groups, use all eligible benign queries as the reference pool. Allocate intact development groups to reference train, calibration and holdout, targeting 40:10:50 respectively. Ratios describe targets, not guaranteed row counts. Use benign rows only in these reference partitions; ignore development-side attacker rows for all LOTTERY learning and calibration.
- Benign and attacker test rows come only from test-side groups. Audit disjointness by group, ID, normalized text and available source context. No complete source-user or campaign-level independence is proven by these identifiers; record the limitation.
- Fitting may use all eligible benign development data through its three purpose-separated partitions, but never benign test data. In the matched benchmark, the comparator's attacker-development access is part of the method difference, and the common held-out test set is the fairness boundary.
- Preflight actual counts and minimum requirements after grouping/deduplication. For paper-aligned weighting with size-m calibration subsets sampled without replacement, require calibration capacity exceeding m to avoid a degenerate single-subset resampling problem. If the original 40:10:50 allocation cannot support an expanded size, flag it and resolve a larger calibration allocation before running that expansion.

### Four-RDR model and variant identities

- Four base families only: ME-RDR, Mahalanobis-RDR, kNN-RDR, LOF-RDR. Fit a set of reference geometry and calibration scores per dataset and seed, independent of attack fraction. Use upstream default bandwidth median heuristic, kNN k=5, LOF k=20, and regularized covariance pseudo-inverse (upstream diagonal regularizer 1e-6). Initial numerical settings are documented and checked rather than tuned on test results.
- Keep official-code LOTTERY's unweighted and selected/weighted implementation identities. The upstream unweighted `LoTT` statistic is a mean of summed standardized scores; `LoTTWithSelection` uses weighted mean of squared standardized scores. These are distinct formulas, not simply different weights. Disable optional landmark RDRs for the four-family scope; do not silently change upstream statistical formulas. Record exact class/variant, selected family set and settings for every result.
- Include a four-family equal-weight control using the same aggregation as the official weighted variant, so precision and sensitivity weights can be compared without changing the statistic. Preserve the legacy upstream unweighted variant as a separately labeled method rather than interpreting it as that control.
- Paper-aligned LOTTERY standardizes each per-query RDR score using benign calibration mean and standard deviation, then aggregates the weighted squared means of the standardized RDR scores across each query window, equivalent to paper Sections 4.3 and 5. Keep equal, inverse-uncertainty precision, and sensitivity-aware (sensitivity divided by uncertainty variance) schemes separate. Only the statistic/formula and associated calibration/weighting differ; keep features and four base families controlled.
- Official weighting follows the upstream calibration resampling logic, using raw RDR scores and half-calibration subsets; paper-aligned weighting uses resampled means of standardized scores from calibration subsets of size m, with sensitivity measured on mildly perturbed benign calibration embeddings. Fit RDR geometry once per seed; re-estimate paper-aligned weights by known window size and never by attack fraction. Official weights follow the upstream procedure rather than being silently modified to depend on m.
- Default initial weighting settings use the upstream 20 resamples and Gaussian perturbation scale 0.01 where applicable; these are explicit initial defaults, not a claim that they reproduce every experimental choice in the paper. Record the exact random streams, variance convention, perturbation setting, and final weights. Keep tuning deferred.
- Guard invalid or near-zero scales, covariance singularity, non-finite scores/weights and degenerate sensitivity/variance. Preserve original formula identity; clearly report invalid or unsupported configurations instead of silently converting them into a different method. Explicitly identify any numerical safeguards and validate them with synthetic fixtures; no test-result-driven hyperparameter adjustment.

### Calibration and evaluation decisions

- Pooled permutation: score the observed test window, combine it with the reference holdout, resample 500 size-m pseudo-windows without replacement within each draw from the pooled scores, and recompute the identical test statistic. The frozen fit and weights cannot use the tested window or its label; the permutation null distribution legitimately uses its pooled scores. Record p-value with the plus-one Monte Carlo correction. Keep the original code's strict p < 0.05. For the paper-aligned variant, use the paper's empirical null quantile including the observed statistic (ascending order statistic at rank ceil((1-alpha)(B+1)), with strict rejection above the threshold). Retain ties conservatively and record both the decision and p-value.
- Fixed threshold: as a separate method, draw 500 benign-only size-m calibration windows from reference holdout, score using the frozen statistic, and freeze a method/seed/window-size threshold at the empirical 95th percentile before evaluating held-out windows. Neither its calibration windows nor the RDR score calibration partition may include evaluation test rows.
- For both decisions, report empirical test FPR on benign-only windows, and TPR by attack fraction on mixed or pure attack windows. A 5% nominal calibration target or permutation significance does not guarantee measured 5% FPR, stream-level FPR, or novel-source error control. Pool exchangeability assumptions may fail when traffic is dependent or shifted.
- Initial seed grid is 1, 20, 42. The initial 200/500 grid uses 0%, 5%, and 10% attack fraction to align with the locked Calibration B run. Draw 200 test windows for each supported condition with the same windows across methods. Sampling within each window is without replacement; reuse across repeated draws is permitted and reported, not treated as independent source traffic.
- In expanded small-window experiments, include exactly representable nominal ratios only, plus an explicit minimum-one-attacker condition where distinct. Record actual attacker count, actual fraction, requested condition, and any unsupported/duplicate cells rather than mislabeling approximations as exact fractions. Do not fabricate windows when there is insufficient distinct traffic.
- Report measured TPR and FPR, per seed and descriptive mean/standard deviation across all seeds. If supported across comparable window sizes, identify each seed's minimum effective evaluated window satisfying TPR >= 90% and FPR <= 5%, independently for each attacker fraction; report the number of seeds passing each cell and the smallest window passing in all three seeds where available. Report not reached/unavailable where appropriate; do not extrapolate or claim population-level guarantees. Performance targets are research endpoints, not requirements that experimental results must be favorable.
- Provide per-window scores, reject flags, p-values or fixed thresholds as appropriate; selected RDR identities, weights, standardization and calibration diagnostics; split/availability audit, resolved settings, input identity, timing, seed, protocol lock and method variant. Produce comparison tables and plots that retain separate method/protocol identities. No reporting claim of unseen-attack-family generalization on development-exposed `model_leeching`.

## Testing Decisions

- Use the accepted high-level experiment-runner seam: a supplied dataset or verified embedding fixture plus declared protocol produces a split audit, fitted reference-only detector artifacts, per-window results, and summary outcomes. Tests assert externally observable behavior and output contracts, not internal module layout.
- Use small deterministic synthetic data and JSONL fixtures for smoke tests; use verified existing protocol artifacts as prior art for a matched-check smoke test. Do not require the full research benchmark or downloaded model for routine tests.
- Grouping/leakage: deliberately pair a source ID across classes, repeat normalized text, and share source contexts; assert no group crosses reference train/calibration/holdout/test boundaries. Confirm development-side attack rows cannot affect fitting, weights or percentile calibration.
- Reference capacity: assert requested allocation and actual counts are audited; insufficient distinct calibration/test/holdout capacity is reported, no within-window replacement is used, and unsupported paper-aligned weighting sizes do not run as if valid.
- Formula correctness: hand-computable fixtures distinguish the official unweighted statistic, official weighted mean-of-squares statistic, and paper squared-mean statistic. Test equal and unequal weights while holding the aggregation formula constant. Validate score means, variance/scale handling, and sensitivity-aware weight behavior on explicit reference fixtures.
- Permutation and fixed threshold: verify pooled pseudo-windows of expected shape, correct rank/tie convention and valid plus-one p-values; test frozen thresholds on held-out data and no test-dependent re-calibration. Verify deterministic seeded behavior under a declared runtime; avoid claiming all GPU/platform operations are bitwise identical.
- Numeric stability: reject or explicitly handle degenerate constant scores, duplicates, invalid bandwidth, and near-singular covariance with auditable diagnostics. Assertions focus on finite outputs or clear supported/unsupported status.
- Window construction: verify actual benign and attack counts, absence of duplicate rows within each window, exact and minimum-one conditions, and safe omission of unsupported cells. Distinguish repeated draws from distinct source windows.
- Matched comparison: assert exact test index arrays and labels from the verified locked protocol; confirm embedding identity/order and the same test windows for all LOTTERY and MMD methods before computing paired comparison results. An incompatible lock must fail closed rather than produce a mislabeled matched report.
- Reporting/repeatability: run a small complete experiment on multiple seeds and verify per-window records, counts, FPR/TPR denominators, all-seed reporting, minimum-effective-window behavior, protocol provenance and that unsuccessful performance outcomes remain valid artifacts.
- Acceptance of implementation requires passing correctness, leakage, capacity, reproducibility and smoke checks, producing complete outputs for supported conditions, and documenting any unsupported runs. Research acceptance evaluates TPR/FPR and query efficiency; failure to hit the research target is not an implementation defect by itself.

## Out of Scope

- Query-response-pair embeddings, extra distance features, jointly learned embeddings, and attack-informed LOTTERY fitting.
- Additional RDR/metrics: landmark RDRs, MMD as an added statistic and pseudo-energy. These require separate aggregation research, especially for batch-level metrics.
- Hyperparameter tuning, architecture search, and use of held-out attack labels for method selection; later tuning requires a declared development protocol.
- **Deferred research: grouped 5-fold cross-testing.** Investigate source-group isolation, out-of-fold attacker eligibility, independently fitted benign reference per fold, per-fold window capacity, reproducibility and cost. Do not imply all attacker rows receive a score merely because their groups become eligible. Not required for Phase 1.
- **Deferred research: sequential/streaming detection.** Decide window scheduling, dependence/repeated testing, alarm-level FPR and detection latency separately; window-level FPR is not an end-to-end alarm guarantee.
- Additional datasets beyond `model_leeching` for the initial study; unseen-family evaluation; independent population-level or service-transfer claims.
- Implementation tickets, Linear issue creation, and production deployment. This document is intended to be transformed into tickets later.

## Further Notes

- Paper: Tian, Zhou, Peng, and Liu (2026), *LOTTERY: Learning from Reference-Only Samples in Two-Sample Testing under Size Asymmetry*, ICML. https://proceedings.mlr.press/v306/tian26n.html . Relevant paper sections: 4.2–4.4, 5, and 6; arXiv:2606.08460.
- Upstream repository: https://github.com/yeager20001118/lottery-two-sample-testing-paper . Retain upstream implementation provenance and distinguish every adaptation.
- Domain language: repository `CONTEXT.md`; accepted decision record: ADR 0001. The related MEA project's existing ADRs and grouped Calibration B protocol are prior art; their historic results must retain original identities.
- Verified local source dataset contains 10,062 benign and 10,062 attacker rows before deduplication. There are 9,962 shared distinct IDs across pools; grouping is a deliberate evaluation protection, not itself a proof of independence.
- The existing matched comparator artifact is `model_leeching_calibration_80_20_b_rerun_v1`, protocol `locked-grouped-separate-resampled-80-v1`. It has locked embeddings, per-seed pool and split manifests, and the test indices for the 200- and 500-query conditions. Verification of exact hash/index alignment remains a runtime requirement, not a claim that LOTTERY implementation has run.
- Implementation planning uses the existing MEA project's local-Markdown issue-tracker convention: this spec is ready for future decomposition into implementation tickets. No tickets or external tracker changes have been made.
