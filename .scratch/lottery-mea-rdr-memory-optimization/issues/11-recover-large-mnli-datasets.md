# 11: Recover Large MNLI Datasets

**What to build:** A researcher can safely assess and, where feasible, recover both previously capacity-blocked MNLI evaluations under the unchanged exact CPU Float64 detector, despite the much larger reference pool and disk-backed median burden.

**Blocked by:** 09 (Default Backend Promotion), 10 (Recover Smaller Blocked Datasets).

**Status:** paused before MNLI at the researcher’s request

- [ ] Account separately for ME_BERT_mnli_random and ME_BERT_mnli_wiki. Use actual current row/embedding manifests, per-seed benign training counts and current measured resources; historical estimates near 125,668 reference rows imply about 117.66 GiB of raw Float64 distance backing data per seed, excluding selection workspace, results and reserve.
- [ ] Use preceding bounded and smaller-dataset benchmark results, stage-aware RAM/disk estimates, adaptive block size with validated bounds and a bounded feasibility probe to assess whether exact serial computation can safely proceed. Reserve space for scratch, working state and output; recheck per seed/stage. Do not treat theoretical RAM reduction as proof of practical completion, exhaust the disk or assume sufficient runtime throughput.
- [ ] For each safely admitted MNLI dataset, reuse a verified aligned BGE bank or generate a fresh bank under the established settings. Run the full expanded unrestricted baseline and complete 54-configuration query analysis/ablation, same seeds, grid, reference allocation, weights/decision rules and accepted backend. Keep CPU Float64 RDR geometry and all reference pairs exact.
- [ ] Fit large seeds serially and safely release owned temporary backing files between fits. Record actual fitting/end-to-end peak RAM, scratch usage, runtime/stage progress and resolved resource settings. Checkpoint validated stages and preserve interruption/failure evidence; never use incomplete distance files or baselines as verified controls.
- [ ] Verify successful dataset artifacts, input/lock/backend identity, exact memberships and all-four baseline control parity with full configuration/record accounting. When exact execution remains infeasible, record the specific measured/probed capacity or feasibility blocker, respect stop conditions and preserve resume information. No sampled median, unsupported precision, approximate nearest neighbors, reference subsampling or truncated statistical grid.
- [ ] Deliver a status and evidence for both MNLI datasets, continuing to the other case if feasible. Neither a guaranteed MNLI completion nor improved detection is an acceptance requirement; honest blocked results are not zero TPR or successful evaluations.

Spec: LOTTERY MEA - Exact RDR Memory Optimization and Capacity Recovery.
