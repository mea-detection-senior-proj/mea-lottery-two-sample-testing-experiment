# 08: Evaluate LOTTERY Under Extended Query Budgets

**What to build:** After the initial and matched experiments have been checked, extend random-window evaluation to the agreed small and large window sizes, emphasize few-shot detection, and provide an explicit capacity and protocol review before drawing query-efficiency conclusions.

**Blocked by:** 07 — Benchmark LOTTERY Against RBF and Deep Kernel MMD.

**Status:** ready-for-agent

- [ ] Review Phase 1 results and lock the expanded grid of window sizes 20, 50, 100, 200, 500, 1,500 and nominal fractions 0%, 1%, 5%, 10%, 25%, 100% with the declared seeds and evaluation settings. Keep scope limited to `model_leeching` and random windows.
- [ ] Preflight per-seed source-group disjointness and distinct-data capacity for reference train/calibration/holdout, benign and attacker test pools, and calibration/permutation draws. Explicitly audit whether the accepted initial 40:10:50 split permits paper-aligned size-m calibration (capacity > m), especially at 1,500.
- [ ] If a new reference allocation is required, document the trade-off, obtain the revised allocation decision before running the affected experiment, lock a fresh protocol, and rerun the relevant comparison grid under that allocation. Retain historical results under their original protocol; do not splice incompatible split results into a claimed single grid.
- [ ] Only run exactly realizable nominal attack fractions for each integer window size. Add distinct minimum-one-attacker conditions where needed, with actual count/fraction and explicit identity. Report unrepresentable, duplicate, and insufficient-data conditions without rounding them into mislabeled 1% cases or sampling duplicates within a window.
- [ ] Use the agreed official and paper-aligned formula/weight variants and pooled/fixed decision rules with shared test windows per seed/condition; preserve frozen fits by seed and paper-aligned window-specific weights. Do not tune on expanded evaluation outcomes.
- [ ] Persist all supported per-window output, method/weight/decision identities, measured per-condition FPR/TPR, actual counts, timing and provenance. Report all seeds, pass counts and minimum effective evaluated window per fraction and across all three seeds without extrapolating unsupported sizes.
- [ ] Provide small-window and minimum-one-attacker comparison tables/plots, with explicit measured-FPR qualification and capacity limitations; report unmatched historical baselines as such or rerun on shared locked expanded windows if presenting matched comparisons.
- [ ] Keep grouped 5-fold cross-testing, sequential/streaming alarm procedures, extra metrics/RDRs, other datasets and hyperparameter tuning as deferred research. They are not prerequisites for completing this expanded random-window ticket.

Spec: Phase 2 — expanded random-window grid; follow-up after Phase 1 evidence review.
