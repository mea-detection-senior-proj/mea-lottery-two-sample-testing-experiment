# LOTTERY on model extraction detection traffic

The detector scores whole windows for departures from a benign reference distribution. The dataset labels define evaluation conditions and provide the denominators for measured false positive and true positive rates.

## Reproduce the reference-only study

Use Python 3.10 or later and install the repository requirements. The MEA runner also requires NumPy 1.22 or later. Reporting uses Matplotlib. If using the verified comparator embedding bank, the run needs no model download. For fresh embeddings, install `sentence-transformers` and supply the benchmark's verified local snapshot with `--encoder` or an explicit immutable BGE model revision with `--revision`. Fresh encodings have their own input identities.

The local snapshot can be stored at `models/bge-small-en-v1.5` (ignored by Git). Use `--encoder models/bge-small-en-v1.5 --encoder-device cuda` to accelerate fresh embeddings with a CUDA-enabled PyTorch environment. On this workstation, the sibling MEA `.venv/Scripts/python.exe` already has CUDA-enabled PyTorch. The default `--encoder-device cpu` preserves the previous behavior; the selected encoding device is recorded in the input lock. LOTTERY geometry, scoring, and permutation testing still run on CPU, and locked embedding runs have no encoding step. GPU and CPU fresh encodings are not assumed to be bitwise identical.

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

## Full-pool attacker evaluation (MeaeQ SST-2)

The opt-in `lottery-mea-expanded-full-attacker-v1` protocol reproduces the legacy `lottery-mea-expanded-reference-only-v1` grouped allocation first, preserves all four ordered benign partitions, and appends intact eligible attacker-only development groups to the ordered legacy attacker test pool. Mixed-label development groups stay on the reference side. The matched protocol and `--embedding-lock` cannot be used with `--full-attacker-pool`. This is a capacity study, not a change to LOTTERY's geometry, weighting, thresholds or permutation rules.

From the repository root (PowerShell), choose fresh output names for every reproduction:

```powershell
$python = "..\mmd-llm-mea-detection\.venv\Scripts\python.exe"
& $python -m unittest discover -s tests
& $python -m lott.mea `
  --benign data/Meaeq_SST-2/normal/queries.jsonl `
  --attack data/Meaeq_SST-2/attacker/queries.jsonl `
  --encoder models/bge-small-en-v1.5 --encoder-device cuda `
  --expanded --full-attacker-pool --threads 4 --workers 1 `
  --output .scratch/lottery-mea/runs/meaeq_full_pool_reproduction_v1
& $python -m lott.mea_full_pool_report `
  .scratch/lottery-mea/runs/meaeq_expanded_cuda_v1 `
  .scratch/lottery-mea/runs/meaeq_full_pool_reproduction_v1 `
  --output .scratch/lottery-mea/runs/meaeq_full_pool_reproduction_v1/comparison
```

The comparison refuses controlled status when the ordered row manifest, aligned embedding identity, encoder, settings, runtime, core detector source hashes, benign memberships, reference diagnostics or benign scores/decisions do not match. Float64 diagnostics and scores use relative and absolute tolerance `1e-10`; window positions and decisions must agree exactly. Fresh CUDA encoding is not assumed to match an archived run.

For the first study, the aligned bank was saved in `.scratch/lottery-mea/runs/meaeq_aligned_bank_full_pool_v1` (`aligned.npy`, `identity.json`) and verified bit-for-bit against the historical control's recorded aligned embedding SHA-256 (`8f327fc7e0760abc3a9dc82cd2f9ee1434c568e5e23acab4c00eec9b8db8cd5d`) and dataset-row SHA-256 (`4686ff715f01debc5ca8c686fd70fca4499c99d7ef3f07f92e5eb142f69ac3d2`). Reuse this verified bank without a second encoding via the existing runner seam (Python, with the repository root on the module path):

```python
from pathlib import Path
import torch
from lott.mea import Experiment, EXPANDED_SIZES, EXPANDED_FRACTIONS, FULL_ATTACKER_PROTOCOL, run_experiment
from lott.mea_data import load_rows
from lott.mea_full_pool_report import load_verified_aligned_bank, compare_runs

root = Path('.scratch/lottery-mea/runs')
rows = load_rows('data/Meaeq_SST-2/normal/queries.jsonl', 'data/Meaeq_SST-2/attacker/queries.jsonl')
embeddings, identity = load_verified_aligned_bank(rows, root/'meaeq_aligned_bank_full_pool_v1')
torch.set_num_threads(4)
config = Experiment(protocol=FULL_ATTACKER_PROTOCOL, sizes=EXPANDED_SIZES, fractions=EXPANDED_FRACTIONS, minimum_one=True)
follow = root/'meaeq_full_pool_bank_reproduction_v1'
run_experiment(rows, embeddings, identity, config, follow, workers=1)
compare_runs(root/'meaeq_expanded_cuda_v1', follow, output=follow/'comparison')
```

If the historical run cannot be verified, preserve it and create a fresh pair using a single validated aligned bank. To prepare a new bank, encode once using `encode_embeddings(rows, model_path='models/bge-small-en-v1.5', device='cuda')` from `lott.mea_data`, save the returned matrix as `aligned.npy` (NumPy `save(..., allow_pickle=False)`) and identity as `identity.json` (add `aligned_embedding_sha256 = digest_array(embeddings)` from `lott.mea`). Save these in a fresh directory. Then run this fallback with fresh control/follow-up/comparison destinations:

```powershell
& $python -m lott.mea_full_pool_report fresh-pair `
  --benign data/Meaeq_SST-2/normal/queries.jsonl `
  --attack data/Meaeq_SST-2/attacker/queries.jsonl `
  --embedding-bank .scratch/lottery-mea/runs/meaeq_aligned_bank_full_pool_v1 `
  --control .scratch/lottery-mea/runs/meaeq_fresh_legacy_v1 `
  --follow-up .scratch/lottery-mea/runs/meaeq_fresh_full_pool_v1 `
  --output .scratch/lottery-mea/runs/meaeq_fresh_pair_comparison_v1 `
  --threads 4 --workers 1
```

The report retains all eligible and ineligible cells, exact composition counts, independently measured benign FPR, attack-window TPR, and each seed's and all-seed minimum evaluated sizes under the joint 90% TPR / 5% FPR endpoint. Compare TPR changes only across mutually supported cells; newly enabled cells have no historical TPR. Attack-containing windows are resampled; the comparison is not a paired mixed-window contrast, matched Deep Kernel benchmark, independent validation or stream error-control study.

### Model Leeching policy limitation

Historical `model_leeching_expanded_cuda_v1` group audits show zero eligible attacker-only development groups in each seed. The historical attacker test pools (1,899 / 1,984 / 1,963 rows) would remain the same under this policy; 8,024 / 7,939 / 7,960 retained development-side attacker rows are linked to benign reference groups. This is an audit-based expectation, not a newly run benchmark, and must be rechecked if the inputs change. Full-pool eligibility is not necessarily 100% of raw attacks. Alternative reference allocations, bootstrap calibration, within-window replacement, grouped cross-testing, new datasets and streaming remain deferred.

### MeaeQ full-pool result (2026-12-22)

The run `meaeq_full_pool_cuda_v1` completed with all 1,428 supported cells (285,600 decisions), versus 1,326 supported cells (265,200 decisions) in the verified historical control `meaeq_expanded_cuda_v1`. The 102 gained cells comprise Q500 with 100% attacker traffic (42 cells), Q1500 with 25% (30 cells), and Q1500 with 100% (30 cells). No cells lost support. Of the 336 unavailable cells, 168 have nonrepresentable nominal fractions, 84 duplicate minimum-one conditions, and 84 lack paper precision/sensitivity calibration capacity. The calibration rows remain 799 / 796 / 800; within-window replacement was never used.

| Seed | Legacy eligible attack | Promoted | Full eligible attack | Benign test (unchanged) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 298 | 1,238 | 1,536 | 2,010 |
| 20 | 274 | 1,262 | 1,536 | 2,034 |
| 42 | 309 | 1,227 | 1,536 | 1,999 |

There are zero linked, deduplicated or ambiguous attacker exclusions for these exact inputs. The reference partitions, all benign-only membership arrays, all detector diagnostics, and the 48,000 benign-only decision records verified against the historical control; numeric tolerance 1e-10, exact decisions and FPR. The full scoring run took 488.87 s (about 8 min 9 s) on CPU with four threads and one seed worker, compared with 320.65 s in the historical run. Encoding used a previously verified CUDA-aligned bank; these times describe the runs rather than a controlled speed benchmark.

All 102 newly supported cells achieved 100% TPR on the finite resampled windows, but only 61 met the joint TPR/FPR criteria. On the 1,086 mutually supported attack-containing seed cells, passes changed from 262 to 257; the full run reached 318/1,188 passing attack-containing cells after including new conditions. All-seed method/decision/attack-condition combinations with an effective evaluated size changed from 21/84 to 22/84, while the common evaluated grid remained 21/84 for both. The only newly reached combination is paper-aligned sensitivity weighting + pooled permutation at 100% attacks, Q500: TPR 100% on every seed and FPR 2.0%, 4.5%, 2.5% (mean 3.0%). Its historical Q500 pure-attack result is unavailable, not zero.

At 1% and distinct minimum-one attack conditions, no method/decision met both targets in every seed. For paper-aligned equal pooled scoring, Q1500 with 1% attack TPR changed 12.0% to 12.33% (mean benign FPR 0.33% unchanged); at 5% and Q500, TPR changed 75.67% to 73.67% (FPR 3.5%), while Q1500 remained 99.83% TPR with 0.33% mean FPR and 3/3 passing seeds. Paper-aligned equal fixed threshold with 10% attacks at Q200 changed 94.33% to 93.17% TPR, FPR 3.83% unchanged, with 3/3 passing seeds in both protocols. This is increased evaluation capacity, not a general detection-power improvement or proof of performance at smaller unevaluated query budgets.

The authoritative comparison is in `.scratch/lottery-mea/runs/meaeq_full_pool_cuda_v1/comparison_release/REPORT.md`, supported by `verification.json`, `pool_counts.csv`, `per_seed_comparison.csv`, `coverage_and_rates.csv`, `newly_supported.csv`, `minimum_windows.csv`, `minimum_common_windows.csv`, and three plots. The per-run `report/REPORT.md`, input lock, audits, membership arrays and full score/rate artifacts remain within the run directory. Earlier comparison drafts are not authoritative; the release report fixes a Markdown seed-table display bug and improves plot readability without changing any scored result.

## Unrestricted attacker evaluation

The opt-in `lottery-mea-expanded-unrestricted-attacker-v1` protocol preserves the canonical ordered benign train, calibration, holdout and test arrays. It preserves the attacker-only whole-group promotion prefix, then appends the remaining retained attacker rows linked to benign reference groups in original reference-partition, group and row order. Every retained attacker row becomes eligible; normalization, same-label duplicate removal and ambiguous cross-label text exclusion remain unchanged. The audit records original group provenance, effective distinct row purposes, and permitted cross-label source overlaps separately. This is a **source-overlapping reference-only data-efficiency experiment**, not unseen-source validation, independent final validation, exact reproduction of the MMD paper, or a matched Deep Kernel comparison.

Reuse a verified frozen row-aligned bank with the `--embedding-bank` input mode (no historical matched test lock). Example from the repository root, using fresh destination paths:

```powershell
$python = "..\mmd-llm-mea-detection\.venv\Scripts\python.exe"
& $python -m lott.mea `
  --benign data/model_leeching/normal/queries.jsonl `
  --attack data/model_leeching/attacker/queries.jsonl `
  --embedding-bank .scratch/lottery-mea/runs/model_leeching_aligned_bank_full_pool_v1 `
  --expanded --unrestricted-attacker-pool --threads 4 --workers 3 `
  --output .scratch/lottery-mea/runs/model_leeching_unrestricted_pool_reproduction_v1
& $python -m lott.mea_unrestricted_report `
  .scratch/lottery-mea/runs/model_leeching_full_pool_rerun_v1 `
  .scratch/lottery-mea/runs/model_leeching_unrestricted_pool_reproduction_v1 `
  --benign data/model_leeching/normal/queries.jsonl `
  --attack data/model_leeching/attacker/queries.jsonl `
  --embedding-bank .scratch/lottery-mea/runs/model_leeching_aligned_bank_full_pool_v1 `
  --output .scratch/lottery-mea/runs/model_leeching_unrestricted_pool_reproduction_v1/comparison
```

The new flag is incompatible with `--full-attacker-pool`, `--smoke`, and historical `--embedding-lock` requests. Fresh encoding with the same frozen BGE snapshot remains supported. Do not change the ordered 40:10:50 benign allocation or established expanded settings for this controlled study; the larger attacker pool does not cure the Q1500 benign calibration limitation. All attack windows continue to use randomly sampled distinct retained rows, with reuse between windows allowed. See ADR 0003 for the scoped decision.

The comparison recomputes the row manifest, frozen aligned bank hashes, canonical splits and seeded windows, verifies identical reference diagnostics and benign scores with absolute/relative tolerance 1e-10, and requires exact benign decisions and FPR counts. It records planned and actually evaluated distinct attacker participation using each protocol's own eligible denominator, even when multiple methods score the same window. If historical identity or numerical verification fails, preserve both runs and investigate; a fresh pair can be produced from the same verified bank using fresh destinations:

```powershell
& $python -m lott.mea_unrestricted_report fresh-pair `
  --benign data/model_leeching/normal/queries.jsonl `
  --attack data/model_leeching/attacker/queries.jsonl `
  --embedding-bank .scratch/lottery-mea/runs/model_leeching_aligned_bank_full_pool_v1 `
  --control .scratch/lottery-mea/runs/model_leeching_fresh_isolated_v1 `
  --follow-up .scratch/lottery-mea/runs/model_leeching_fresh_unrestricted_v1 `
  --output .scratch/lottery-mea/runs/model_leeching_fresh_unrestricted_v1/comparison `
  --threads 4 --workers 3
```

### Model Leeching unrestricted result (2026-12-22)

The full unrestricted run `model_leeching_unrestricted_pool_v1` completed in 178.06 seconds (three seed workers, four CPU threads per worker) using the verified historical CUDA-aligned BGE bank `model_leeching_aligned_bank_full_pool_v1`. The isolated control `model_leeching_full_pool_rerun_v1` completed in 170.08 seconds. The aligned-array SHA-256 is `d4a9577dff4724690fb06642411b62779828f40bbcdcf0c4d75083a085ec8518`; the ordered row-manifest SHA-256 is `2354e0584d2db2c878b8cdb2fc324984ce0bf6eec64af09fa15bcca093568271`. The comparison verified both locks, current inputs, canonical memberships and preflight, reference diagnostics and 48,000 benign-only score records at 1e-10 tolerance, with exact benign window order, rejection decisions and FPR counts.

| Seed | Isolated eligible/evaluated | Unrestricted eligible/evaluated | Added linked attack rows | Benign test | Calibration |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,899 | 9,923 | 8,024 | 1,894 | 798 |
| 20 | 1,984 | 9,923 | 7,939 | 1,980 | 791 |
| 42 | 1,963 | 9,923 | 7,960 | 1,962 | 787 |

Each seed retains 9,923 of 10,062 raw attacker rows after 139 same-label duplicates and zero ambiguous cross-label attacker removals. Actual coverage across the 30 supported attack-containing conditions (6,000 shared windows per seed) was 100% of each protocol's eligible pool; every retained attacker position was evaluated at least once in the unrestricted run. This does not imply exhaustive coverage per condition: for Q100 at 1% attack traffic, only 197/199/196 distinct attacker positions were evaluated under the unrestricted policy (about 2% of its pool). All added rows were linked to benign reference groups (1,477 mixed reference groups per seed); the result is source-overlapping and development-exposed.

Both protocols supported the same 1,428 grid cells (285,600 decisions) and retained 336 unavailable cells: 168 nonrepresentable fractions, 84 duplicate minimum-one conditions, and 84 Q1500 paper precision/sensitivity weighting cells lacking calibration capacity. No grid cells were gained or lost. Across the 1,188 mutually supported attack-containing seed cells, joint target passes changed from 248 to 246. The all-seed minimum effective evaluated windows were identical for all 84 method/decision/attack-condition combinations: 10 reached and 74 not reached in each protocol. None reached at 1%, 5% or distinct minimum-one conditions. Only the evaluated grid, not an extrapolated lower query budget, is reported.

Example: paper-aligned equal weighting with pooled permutation (mean over the same three seeds):

| Window | Attack fraction | Isolated TPR | Unrestricted TPR | Unchanged FPR |
| ---: | ---: | ---: | ---: | ---: |
| 500 | 5% | 22.67% | 20.83% | 2.00% |
| 1,500 | 1% | 4.33% | 4.00% | 1.33% |
| 1,500 | 5% | 40.33% | 37.00% | 1.33% |
| 1,500 | 10% | 100.00% | 100.00% | 1.33% |

Thus whole-retained-pool eligibility and actual coverage improved markedly, but there was no improvement in the all-seed minimum effective window endpoint. On the 396 common supported three-seed attack-condition/method/decision summaries, mean TPR increased in 129, decreased in 123, and was unchanged in 144. These are descriptive results on newly resampled, dependent finite-pool mixed windows, not paired outcomes or evidence of improved test power.

The authoritative evidence is `.scratch/lottery-mea/runs/model_leeching_unrestricted_pool_v1/comparison/REPORT.md`, with `verification.json` (`controlled: true`, `report_complete: true`), `pool_counts.csv`, `per_seed_comparison.csv`, `coverage_and_rates.csv`, `attacker_coverage_by_condition.csv`, `minimum_windows.csv`, `minimum_common_windows.csv`, and plots. The original run contains `lock.json`, `preflight.json`, `scores.csv`, `per_seed.csv`, seed audits/memberships and `report/REPORT.md`. The final regression suite passed 73 tests; the pre-benchmark full suite and bounded tests also passed.

## RDR score analysis and ablation (2026-12-23)

This opt-in study keeps the unrestricted Model Leeching reference-only protocol, frozen aligned BGE bank, ordered row partitions, saved detection windows and original draw streams. It fits the four RDRs once per seed and scores all eligible test rows (including any absent from sampled windows). No detector defaults, geometry, splits, learned weights or operational score orientation are changed.

Experiment A reports raw/official/paper-standardized score distributions and directional AUROC, AP (stepwise average precision, not trapezoidal PR-AUC), actual positive prevalence, strictly greater-than benign holdout quantile operating points, and within-class Pearson/Spearman correlations. Query-level metrics are diagnostic, not extraction detection or evidence of malicious intent.

Experiment B uses nine predetermined unit-coefficient subsets, three original formula/scaling identities and both original decision rules (54 configurations). It recalibrates each subset and checks the archived all-four controls before publishing a controlled report. The run refuses stale/mismatched rows, embeddings, protocol, runtime or ordered memberships, as well as reused or overlapping output directories.

Reproduce with the original Python 3.14.4 / NumPy 2.5.5 / PyTorch 2.11.0+cu128 environment and four torch threads per worker:

```powershell
$python = "..\mmd-llm-mea-detection\.venv\Scripts\python.exe"
& $python -m lott.mea_rdr_study `
  --benign data/model_leeching/normal/queries.jsonl `
  --attack data/model_leeching/attacker/queries.jsonl `
  --embedding-bank .scratch/lottery-mea/runs/model_leeching_aligned_bank_full_pool_v1 `
  --baseline .scratch/lottery-mea/runs/model_leeching_unrestricted_pool_v1 `
  --output .scratch/lottery-mea/runs/model_leeching_rdr_analysis_ablation_reproduction_v1 `
  --threads 4 --workers 3
```

Use a fresh destination; no re-encoding is needed. The study lock and copied verified membership evidence are in the run root and verified_inputs/. Experiment A is in analysis/ (including separate scored test/holdout rows, metrics, plots, correlation matrices and summary). Experiment B is in ablation/seed_N/ (full scores/availability, fixed and permutation draw hashes, reference diagnostics and seed parity checks). The root contains paired.csv, per_seed.csv, aggregate.csv, minimum_windows.csv, sparse_focus.csv, formula heatmaps, timing.json and REPORT.md. Only verification.json with verified=true establishes completed controlled comparison.

Regression command: `& $python -m unittest discover -s tests -v`. The integrated bounded test uses a synthetic baseline, without downloading embeddings. The study is exploratory and source-overlapping, with dependent finite-pool resampling and development-exposed data; it does not establish independent validation, unseen-source robustness, matched superiority over Deep Kernel MMD or stream-level false-alarm control. A later study must validate any data-informed method choice independently.

### Verified Model Leeching result (2026-12-23)

The run model_leeching_rdr_analysis_ablation_v1 completed in 135.70 seconds (three workers, four CPU threads per worker). The complete regression suite passed 91 tests (50.34 s); the focused RDR suite passed all 18 tests after code-review fixes (12.20 s), including the integrated bounded baseline/analysis/ablation/report smoke test. Regression logs are retained in the run root.

- Current inputs, frozen bank, canonical audit and exact ordered partitions/windows verified; seed 1/20/42 benign test counts 1,894/1,980/1,962, and 9,923 attacker rows each. Experiment A scored all 35,605 eligible seed-row pairs (142,420 family score records) exactly once. All eligible rows happened to occur in the baseline sampled-window union; there was no re-encoding.
- Experiment B accounted for 6,804 cells: 5,832 supported and 972 unavailable (648 nonrepresentable fractions, 324 duplicate minimum-one cells). All 1,166,400 supported decisions were written; no Q1500 equal-weight restriction or numerical failure occurred.
- Archived all-four parity passed for 129,600 windows (43,200 per seed) with 756 availability and 756 rate records, using 1e-10 absolute/relative numeric tolerance and exact discrete decisions/ranks. Fixed draw membership hashes and fitting diagnostics matched. Root verification.json confirms the full comparison; verified_inputs/verification.json is the earlier input-only preflight.

| RDR | Directional AUROC | AP | Mean standardized shift (attack - benign) |
|---|---:|---:|---:|
| ME | 0.0650 | 0.6596 | -2.1866 |
| LOF | 0.4366 | 0.8061 | -0.2289 |
| kNN | 0.4800 | 0.7932 | -0.0237 |
| Mahalanobis | 0.6302 | 0.8365 | +0.2705 |

The eligible query pool has mean attack prevalence 83.61%, which is the AP no-skill reference, not a mixed-window attack fraction. ME has a strong *lower* score signal (no orientation change was fitted). Its one-sided query threshold had mean TPR 0.09% and FPR 5.34%; that does not imply absence of a two-sided distribution shift.

Example paired contrasts using the original mean-of-squares statistic and pooled permutation:

| Attack fraction | Window | All-four mean TPR / FPR | ME-only mean TPR / FPR | ME-only passing seeds |
|---|---:|---:|---:|---:|
| 5% | 500 | 30.50% / 16.67% | 96.33% / 1.50% | 3/3 |
| 10% | 200 | 28.17% / 10.33% | 99.33% / 3.00% | 3/3 |
| 1% | 1500 | 32.00% / 30.83% | 6.33% / 0.00% | 0/3 |

ME-only mean-of-squares with pooled permutation reaches the all-seed endpoint at Q500 (5%) and Q200 (10%); its matched all-four mean-of-squares control reaches neither condition. The original paper-aligned all-four pooled control reaches Q1500 at 10%, but not at 5%. No subset reached the all-seed endpoint at 1% or distinct minimum-one. Nine sparse-condition subset contrasts improved the joint endpoint. This supports investigating redundancy/weighting and the strong signed ME signal before changing aggregation; it does not establish a causal mechanism or justify automatically selecting ME-only. The strongest within-class correlation was benign kNN/Mahalanobis Pearson 0.719 (seed 42), which alone does not establish redundancy.

Authoritative reports: .scratch/lottery-mea/runs/model_leeching_rdr_analysis_ablation_v1/REPORT.md and analysis/REPORT.md. All complete grid results, adverse/null outcomes, query inventories and source-overlap limitations are retained in the run.

## Exact blockwise MEA

The MEA baseline defaults to `--backend exact-blockwise` for CPU Float64 fitting with a 1,152-row fit cap. Use `--backend full-matrix` for an explicit control. The dataset, expanded grid, ordered reference and evaluation memberships, calibration and permutation streams, and four RDR definitions are the same for both fits.

The candidate stages all ordered pair distances in a task-owned temporary file. It selects the lower median by streaming radix counts and removes the file after selection. ME reduces kernel sums by row block. LOF selects the original `k+1` neighbors from the complete reference row and retains the original drop-first rule. The study reads its baseline's backend identity and verifies the original scoring and calibration evidence.

Use `--fit-rows`, `--score-rows` and `--selection-values` to cap working blocks, `--ram-bytes` and `--disk-bytes` to cap resource budgets, and `--scratch` to select an existing scratch directory. Blockwise runs use `--workers 1`. The raw median file alone takes `8*n*n` bytes for `n` training rows. Admission also accounts for estimated workspace, safety reserve and run outputs. The recorded measurements distinguish sampled process-tree resident RAM from resource estimates.

The [historical control inventory](../.scratch/lottery-mea-rdr-memory-optimization/control-provenance.md) documents the authorized Model Leeching report-source exception. The original strict verifier remains the normal path. `python -m lott.mea_backend_parity --help` describes the separate comparison. The [validation results](../.scratch/lottery-mea-rdr-memory-optimization/validation-results.md) record the parity and fitting-memory evidence used to promote the MEA default.
