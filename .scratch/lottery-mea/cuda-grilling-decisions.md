# LOTTERY MEA CUDA optimization — design decisions

Status: all grilling decisions confirmed; ready for to-spec. Not an implementation authorization.

## Round 1 — confirmed

1. Hybrid CUDA: accelerate RDR fitting/scoring, window statistic aggregation and permutation statistic calculations; retain CPU/SSD median selection and CPU data handling/reporting. Weight calculation is subject to profiling.
2. Float64 first; investigate Float32 separately after numerical parity has been established.
3. Keep strict CPU-to-CUDA parity initially: identical sampling and discrete decisions/rates, with the existing 1e-10 absolute/relative numerical tolerance.
4. Scope is the MEA adaptation; preserve unrelated original LOTTERY experiment behavior.
5. CUDA is opt-in until it passes parity and resource/runtime benchmarking; retain the accepted CPU exact-blockwise control.
6. Optimize execution time, peak host RAM and feasible dataset capacity without changing the statistical detector.

The existing protocol, ordered splits, frozen embedding bank, RDR definitions and sampling streams remain the scientific control. Pending: resource admission, execution/transfer strategy, failure handling, benchmark and promotion details.

## Round 2 — user selections

7. Independent encoder, RDR and statistics device configuration.
8. Port the existing operations first; optimize shared distance computations only after direct-migration parity passes.
9. Adaptive block sizes derived from available VRAM and conservative headroom, alongside existing RAM/disk admission.
10. Bounded retries with smaller blocks on CUDA OOM; stop with capacity evidence if retries fail, without silent CPU fallback.
11. User selected GPU permutation sampling and calculation. **Pending reconciliation** with Round 1 strict parity: existing sampling uses NumPy PCG64/SeedSequence; PyTorch CUDA RNG cannot be assumed to reproduce those indices.
12. Move all weight arithmetic to GPU (both official-code and paper-aligned methods); exact perturbation and resampling RNG policy depends on resolving item 11.
13. Validation datasets: Model Leeching, MeaeQ SST-2 and ME_BERT_sst2_wiki.
14. Promotion requires strict parity plus evidenced runtime, memory or capacity benefit without unacceptable regression; concrete gate still to be defined.

## Round 3 — confirmed

15. Use the legacy NumPy RNG and identical sampled indices/perturbation draws for the strict-parity CUDA implementation. Native PyTorch CUDA RNG is a separate follow-up experiment, not a substitute for the parity control.
16. If a CUDA stage cannot pass strict parity, allow an explicitly selected CPU stage with fresh full verification; never silently fall back or claim that the failing all-CUDA configuration passed.
17. Benchmark four matched configurations: CPU control, CUDA RDR only, CUDA statistics/weight arithmetic only, and both CUDA stages. Reuse one locked embedding bank in each comparison.
18. At least three comparable repetitions per benchmark configuration; report median runtime and observed peak RAM, VRAM and scratch storage with warm-up, synchronization and measurement policy documented.
19. After acceptance, attempt resource-blocked dataset recovery, retaining verified controls and documenting any remaining capacity or numerical blockers.

The strict-parity implementation uses the historical random streams. Native GPU RNG and Float32 are separate numerical experiments. See final-round decisions below.

## Final round — confirmed

20. Promotion is evidence-based rather than tied to an arbitrary speedup threshold. Review strict parity, matched benchmark results, runtime, peak RAM/VRAM and disk use, and capacity trade-offs before explicit approval.
21. Promote verified, beneficial device choices per stage. Keep explicit CPU/CUDA overrides and the CPU control; do not silently promote a failing GPU stage or change the detector.
22. Native GPU RNG and Float32/mixed precision are separate follow-up experiments, out of scope of the strict-parity CUDA optimization spec.

## Scope closure

All 22 design decisions are confirmed. The implementation specification must preserve the CPU scientific control and historical artifacts; use locked embeddings, unchanged random streams, statistical methods and decisions; introduce bounded opt-in CUDA execution and compare each configuration; and attempt remaining capacity-blocked datasets after acceptance. No code changes or backend promotion are authorized by this grilling record.
