# 10: Recover Smaller Blocked Datasets

**What to build:** A researcher can recover five previously capacity-blocked dataset evaluations using the accepted exact default backend, preserving the original multi-dataset experiment and checkpointing each genuinely verified or safely blocked outcome before proceeding to MNLI.

**Blocked by:** 09 (Default Backend Promotion).

**Status:** complete

- [x] Process ME_BERT_sst2_random, ME_BERT_sst2_wiki, ME_BERT_squad_random, ME_BERT_squad_wiki and supplementary MODEL_EXTRACTION_BERT-BASED_APIS as distinct datasets. Use a fresh recovery root/checkpoint; keep all old 11 completed studies and previous queue/status artifacts untouched.
- [x] Check current corpus/manifest identity, reference train counts, aligned bank/encoder, live RAM/disk, temporary/output storage, adaptive fit/scoring block settings and stage feasibility for each dataset. Use the existing verified bank when available or generate a fresh bank under the same frozen BGE encoding settings. Serialize large seed workers and start smaller feasible cases first.
- [x] For each safely admitted dataset, run the full expanded unrestricted reference-only CPU Float64 baseline with the accepted exact backend and unchanged methods, grid, seeds, draw counts, threshold/weighting rules and source-overlap interpretation. Follow it with the complete 54-configuration analysis/ablation against its own verified baseline using matching backend and protocol settings.
- [x] Verify baseline lock/input/membership identity, all-four control reproduction, unique query analysis, all 54 configurations and expected counts/availability; preserve reproducible outputs, true peak RAM/disk/runtime evidence and result summary. Do not claim historical full-matrix parity for these formerly unexecuted data sets.
- [x] Apply resume-safe state management: checkpoint verified completed stages, handle failures/incomplete outputs without overwriting, and resume only compatible validated stages. Distinguish completed verified, blocked capacity/feasibility, failed verification, interruption and other failure. Report exact remaining blocker and continue other feasible cases; no approximate fallback, downsampling, reduced grid or skipped RDR.
- [x] Account for each of the five datasets with a verified result or substantive documented blocker. This ticket may finish with genuine resource-blocked status for particular datasets, without relabeling them as completed detection experiments; preserve evidence to inform the MNLI feasibility assessment.

Spec: LOTTERY MEA - Exact RDR Memory Optimization and Capacity Recovery.

All five previously blocked datasets now have verified expanded baselines and 54-configuration studies. The studies reproduced 648,000 all-four baseline window records. Across the measured recovery stages, sampled peak process-tree RAM reached 2.79 GiB and scratch reached 5.82 GiB. All completed stages cleaned their scratch directories. The pause summary and updated checkpoint are in the optimization run root. Execution paused before either MNLI variant started.
