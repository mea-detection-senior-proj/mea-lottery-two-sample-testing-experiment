# LOTTERY on model extraction detection traffic

The detector scores whole windows for departures from a benign reference distribution. The dataset labels define evaluation conditions and provide the denominators for measured false positive and true positive rates.

## Reproduce the reference-only study

Use Python 3.10 or later and install the repository requirements. The MEA runner also requires NumPy 1.22 or later. Reporting uses Matplotlib. If using the verified comparator embedding bank, the run needs no model download. For fresh embeddings, install `sentence-transformers` and supply the benchmark's verified local snapshot with `--encoder` or an explicit immutable BGE model revision with `--revision`. Fresh encodings have their own input identities.

Run these commands from the repository root with the existing MEA checkout at `../mmd-llm-mea-detection`. Substitute paths if the dataset and comparator files are elsewhere. Each run requires a new output directory.

```sh
python -m pip install -r requirements.txt "numpy>=1.22" "matplotlib>=3.6"
python -m unittest discover -s tests

python -m lott.mea \
  --benign ../mmd-llm-mea-detection/data/model_leeching/normal/queries.jsonl \
  --attack ../mmd-llm-mea-detection/data/model_leeching/attacker/queries.jsonl \
  --embedding-lock ../mmd-llm-mea-detection/artifacts/model_leeching_calibration_80_20_b_rerun_v1/protocol \
  --output .scratch/lottery-mea/runs/phase-1a

python -m lott.mea_report .scratch/lottery-mea/runs/phase-1a
```

Add `--smoke` and use a different output directory for a single-seed bounded run. Phase 1A uses seeds 1, 20, and 42, window sizes 200 and 500, and attacker fractions 0%, 5%, and 10%. Each condition has 200 test draws. Each pooled decision has 500 permutations, and each fixed threshold has 500 benign calibration draws.

Source IDs, normalized text, and recognized attacker contexts define the groups. The 80/20 group boundary separates development and test. Reference training, calibration, and holdout target 40:10:50 shares of eligible development-side benign rows. The audit records actual counts, deduplication, and group membership. The runner checks the locked BGE embedding shape, normalization, identity, integrity, and literal text alignment. All fitted geometry, score standardization, weights, and fixed thresholds use benign reference traffic.

## Statistic and decision identities

| Method | Window statistic | Weighting |
| --- | --- | --- |
| `official-lott-unweighted` | Mean of summed standardized scores | Implicit unit coefficients |
| `official-lott-weighted-*` | Weighted sum of mean squared standardized scores | Equal, precision, or sensitivity |
| `paper-lottery-*` | Weighted sum of squared means of standardized scores | Equal, precision, or sensitivity |

All methods use ME, LOF, kNN, and Mahalanobis geometry with kNN k=5, LOF k=20, the upstream median bandwidth, and covariance regularization of 1e-6. Official versions use population calibration standard deviation plus 1e-10 and use raw half-calibration subsets for learned weights. Paper-aligned versions use sample calibration standard deviation and learn weights from exact-size subsets of standardized calibration scores. The weight estimates use 20 resamples. Sensitivity adds Gaussian noise of scale 0.01 to benign calibration embeddings. The detector diagnostics record the differences in variance and sensitivity conventions. [LOTTERY paper](https://proceedings.mlr.press/v306/tian26n.html)

Official pooled decisions use strict `p < 0.05` with plus-one Monte Carlo p-values. Paper-aligned pooled decisions also record those p-values and reject strictly above the empirical order statistic that includes the observed score. Fixed decisions use the higher empirical 95th percentile on benign holdout draws and reject strictly above it. Test window membership is shared across methods. Fixed thresholds are frozen before held-out scoring.

Each run saves the resolved lock and preflight capacity audit, membership arrays, per-seed detector diagnostics, per-window scores and decisions, per-seed rates, and timing. Reports retain unsupported conditions and report the number of qualifying seeds at each evaluated size. The research endpoint couples measured TPR of at least 90% with measured FPR of at most 5% on the benign condition of the same seed and size.

Windows are sampled without replacement within each draw. Repeated draws reuse finite test pools. The measured rates describe this development-exposed dataset under the declared protocol. Source-user or campaign independence, unseen-family generalization, and stream-level false alarm rates require different evidence. Streaming, grouped five-fold cross-testing, additional metrics or RDRs, other datasets, and tuning remain deferred.

## Phase 1A result

The reference-only run completed all 252 method, seed, and condition cells and emitted 50,400 decisions. No method and decision rule reached the joint 90% TPR and 5% FPR target on all three seeds at 200 or 500 queries. The full report includes per-seed rates, descriptive sample standard deviations, pass counts, and every evaluated condition.

At 500 queries and 10% attacker traffic, official sensitivity weighting with pooled permutation averaged 99.0% TPR and 9.0% measured FPR, with two seeds meeting the joint target. Its equal-weight control averaged 43.3% TPR and 16.7% measured FPR. Under the paper-aligned statistic, pooled sensitivity weighting averaged 80.7% TPR and 2.0% measured FPR, with two passing seeds. The corresponding fixed-threshold method averaged 82.2% TPR and 3.7% measured FPR, with one passing seed. Across the full grid, 18 attacker-containing cells met the joint target at the seed level.

[Cell rates](results/lottery-mea/phase-1a/cells.csv) · [Minimum effective windows](results/lottery-mea/phase-1a/minimum_windows.csv) · [Measured FPR](results/lottery-mea/phase-1a/measured_fpr.png) · [Measured TPR](results/lottery-mea/phase-1a/measured_tpr.png)
