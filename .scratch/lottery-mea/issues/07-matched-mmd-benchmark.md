# 07: Benchmark LOTTERY Against RBF and Deep Kernel MMD

**What to build:** Run a genuinely matched, held-out test comparison of LOTTERY and the existing RBF/Deep Kernel MMD baselines. Researchers can attribute differences to the methods rather than changed test traffic or embeddings, while recognizing the methods have different permitted training data and calibration rules.

**Blocked by:** 06 — Run Initial Reference-Only LOTTERY Benchmark.

**Status:** ready-for-agent

- [ ] Locate the existing `model_leeching_calibration_80_20_b_rerun_v1` Comparator B artifacts and validate protocol `locked-grouped-separate-resampled-80-v1`, including data/embedding identity, row-index mapping, source-group test partition, exact test-window indices and labels, grid, and baseline method/result provenance.
- [ ] Reuse the locked common test partition and exact test windows for seeds 1, 20, 42; sizes 200 and 500; fractions 0%, 5%, 10%; reuse verified frozen BGE embeddings. Matching settings/seeds alone are not sufficient. Add a deterministic matched-lock verification smoke test.
- [ ] Form LOTTERY-specific benign reference train/calibration/holdout from eligible development-side groups only, targeting 40:10:50; use no attacker development data for fitting. Preserve the RBF and learned-kernel comparator methods and identities, noting each method's data access and calibration rule. Never alter historical baseline results to force comparability.
- [ ] If any required lock, mapping, embedding identity, or baseline result cannot be verified, stop the matched claim. Document the incompatibility and generate a fresh common locked benchmark with rerun baseline methods and LOTTERY before making matched comparisons; never substitute historical unpaired aggregates.
- [ ] Evaluate the agreed LOTTERY statistic/weight/decision variants on the verified shared windows and retain separate protocol identity from Phase 1A. Validate that each matched condition shares the exact realized attack counts and test-window membership.
- [ ] Report paired per-window decisions/scores where available, TPR/FPR and differences, per-seed and all-seed summaries, pass counts, minimum effective evaluated window (or not reached), timing and provenance. Compare at measured FPR as well as nominal 5% target and preserve unfavorable results.
- [ ] Produce a matched benchmark report distinguishing data-efficiency/research conclusions from statistically stronger claims not supported by resampled, development-exposed traffic. Record baseline and LOTTERY procedure differences and limitations explicitly.

Spec: Phase 1B — matched benchmark, not an independent confirmation study.
