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

[Cell rates](results/lottery-mea/phase-1a/cells.csv) · [Per-seed rates](results/lottery-mea/phase-1a/per_seed.csv) · [Minimum effective windows](results/lottery-mea/phase-1a/minimum_windows.csv) · [Measured FPR](results/lottery-mea/phase-1a/measured_fpr.png) · [Measured TPR](results/lottery-mea/phase-1a/measured_tpr.png)

## Reproduce the paired MMD study

```sh
python -m lott.mea_matched \
  --benign ../mmd-llm-mea-detection/data/model_leeching/normal/queries.jsonl \
  --attack ../mmd-llm-mea-detection/data/model_leeching/attacker/queries.jsonl \
  --comparator ../mmd-llm-mea-detection/artifacts/model_leeching_calibration_80_20_b_rerun_v1 \
  --replay-source ../mmd-llm-mea-detection \
  --output .scratch/lottery-mea/runs/phase-1b
```

This run reuses the exact Calibration B test partition, test-window indices, and frozen embedding bank. LOTTERY fits its own benign reference partitions. The archived RBF MMD uses a benign-training bandwidth, and Deep Kernel MMD learns from both development pools. The baselines use their original separate resampled calibration, including their own reference batches. LOTTERY uses its independently partitioned reference holdout. The report presents measured FPR with TPR and preserves the baseline procedure identities.

If comparator verification fails, run a fresh common benchmark from the sibling MEA checkout. Use the original Calibration B `config.json` as the template. It specifies a fresh protocol and the agreed 200/500 grid. Use a new output and cache directory. The command below has been checked in dry-run mode. Remove `--dry-run` to prepare the new lock and rerun both baselines, then pass the new run directory to `--comparator`.

```sh
python -m mea_detection run \
  --config artifacts/model_leeching_calibration_80_20_b_rerun_v1/config.json \
  --device cpu \
  --output ../lottery-two-sample-testing-paper/.scratch/lottery-mea/runs/new-comparator \
  --cache-dir ../lottery-two-sample-testing-paper/.scratch/lottery-mea/runs/new-comparator-cache \
  --dry-run
```

## Phase 1B result

The paired run verified 50,400 LOTTERY decisions and 7,200 archived MMD decisions. The archive replay used the saved checkpoints and reproduced 144 representative calibration and test scores on CPU with a maximum absolute difference of 2.56e-16. The paired output contains 100,800 LOTTERY-to-baseline comparisons, all linked to the exact test-window membership. The LOTTERY run took 58.6 seconds on CPU after the archive checks. The historical MMD timing includes training and scoring on its recorded CUDA environment.

At 500 queries and 10% attacker traffic, the paired comparison produced the following three-seed means. No method and decision rule met both targets at a common evaluated window size across all three seeds.

| Method and decision | TPR | Measured FPR | Seeds meeting both targets |
| --- | ---: | ---: | ---: |
| RBF MMD, archived fixed threshold | 93.8% | 27.3% | 0/3 |
| Deep Kernel MMD, archived fixed threshold | 100.0% | 17.5% | 1/3 |
| Official sensitivity-weighted LOTTERY, pooled | 99.2% | 9.0% | 2/3 |
| Paper-aligned sensitivity-weighted LOTTERY, pooled | 80.0% | 2.3% | 1/3 |

These are paired descriptive results on development-exposed traffic. Each method is shown at its own measured FPR. Several LOTTERY variants fit without attacker examples, while the Deep Kernel baseline uses both development labels. The results quantify that comparison on the shared windows and leave independent confirmation to a new dataset or evaluation protocol.

[Cell rates](results/lottery-mea/phase-1b/cells.csv) · [Paired differences](results/lottery-mea/phase-1b/paired_overall.csv) · [Per-seed paired differences](results/lottery-mea/phase-1b/paired_per_seed.csv) · [Minimum effective windows](results/lottery-mea/phase-1b/minimum_windows.csv) · [Measured FPR](results/lottery-mea/phase-1b/measured_fpr.png) · [Measured TPR](results/lottery-mea/phase-1b/measured_tpr.png)

## Reproduce the expanded reference-only study

```sh
python -m lott.mea \
  --benign ../mmd-llm-mea-detection/data/model_leeching/normal/queries.jsonl \
  --attack ../mmd-llm-mea-detection/data/model_leeching/attacker/queries.jsonl \
  --embedding-lock ../mmd-llm-mea-detection/artifacts/model_leeching_calibration_80_20_b_rerun_v1/protocol \
  --output .scratch/lottery-mea/runs/phase-2 --expanded --workers 3 --threads 4
```

The expanded study uses windows of 20, 50, 100, 200, 500, and 1,500 queries with requested attacker fractions of 0%, 1%, 5%, 10%, 25%, and 100%. It adds a one-attacker window when that count is distinct from every exact nominal condition. The audit lists nonrepresentable fractions and duplicate one-attacker conditions with a reason. At 20 queries, one attacker is already the exact 5% condition. At 50 queries, the separate one-attacker condition realizes 2%.

The retained 40:10:50 split provided 798, 791, and 787 benign calibration rows for seeds 1, 20, and 42. Paper-aligned precision and sensitivity weighting require more calibration rows than the window size. Those methods are unavailable at 1,500 queries. Paper-aligned equal weights and the official variants remain eligible. The independent seed workers use the same sampling streams and preserve the output order of a serial run. Omit `--workers` for serial evaluation. The reports for this protocol contain LOTTERY results on its own windows.

## Phase 2 result

The expanded run emitted 285,600 decisions across 1,428 supported cells. The remaining 336 cells comprise 168 unrepresentable fractions, 84 duplicate one-attacker cells, and 84 paper weighting cells that exceeded calibration capacity. Ten method, decision rule, and attacker-condition combinations met the joint target at a common window size on all three seeds.

| Paper-aligned equal weights | Decision rule | Smallest common window | Mean TPR | Mean measured FPR |
| --- | --- | ---: | ---: | ---: |
| 100% attacker traffic | Fixed threshold | 20 | 100.0% | 3.5% |
| 25% attacker traffic | Fixed threshold | 100 | 98.3% | 3.3% |
| 10% attacker traffic | Pooled permutation | 1,500 | 100.0% | 1.3% |

No method and decision rule met both targets across all three seeds at 1% or 5%, or for any distinct one-attacker condition. The minimum-window table records the smallest supported window that passed in each seed and across all seeds. The 200- and 500-query conditions that overlap Phase 1A reuse its window membership and produced identical scores and decisions. These are measured results on the tested grid and finite pools.

[Cell rates](results/lottery-mea/phase-2/cells.csv) · [Per-seed rates and availability](results/lottery-mea/phase-2/per_seed.csv) · [Minimum effective windows](results/lottery-mea/phase-2/minimum_windows.csv) · [Measured FPR](results/lottery-mea/phase-2/measured_fpr.png) · [Measured TPR](results/lottery-mea/phase-2/measured_tpr.png)
