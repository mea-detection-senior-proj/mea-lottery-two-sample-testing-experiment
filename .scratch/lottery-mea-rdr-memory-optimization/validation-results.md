# Exact blockwise validation

Both validation datasets passed the complete baseline and 54-configuration study comparison at a resolved fit block of 1,152 rows. The execution setting was chosen by matching reference geometry on the six historical seed fits. The first Model Leeching attempt at 512 rows is retained with the Spearman mismatch that caused it to fail.

| Dataset | Compared CSV records | Maximum absolute difference | Full-matrix fitting peak | Blockwise fitting peak | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Model Leeching | 1,670,994 | 0 | 792.51 MiB | 655.13 MiB | 137.38 MiB (17.3%) |
| MeaeQ SST-2 | 1,571,374 | 0 | 736.53 MiB | 641.30 MiB | 95.23 MiB (12.9%) |

| Dataset and stage | Full-matrix peak RAM | Blockwise peak RAM | Full-matrix wall time | Blockwise wall time | Blockwise scratch peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| Model Leeching fit | 792.51 MiB | 655.13 MiB | 6.03 s | 9.66 s | 78.52 MiB |
| Model Leeching baseline | 1,259.32 MiB | 1,066.63 MiB | 692.08 s | 702.39 s | 78.52 MiB |
| Model Leeching study | 1,363.18 MiB | 1,165.21 MiB | 525.79 s | 527.74 s | 78.52 MiB |
| MeaeQ SST-2 fit | 736.53 MiB | 641.30 MiB | 6.13 s | 9.04 s | 77.93 MiB |
| MeaeQ SST-2 baseline | 1,188.64 MiB | 988.18 MiB | 748.72 s | 723.65 s | 78.17 MiB |
| MeaeQ SST-2 study | 1,314.02 MiB | 1,125.02 MiB | 473.38 s | 510.75 s | 78.17 MiB |

Measurements use process-tree resident RAM samples at 100 ms intervals. Shared pages can be counted more than once, and transient peaks between samples can be missed. Each run used one seed worker and four Torch threads on the same workstation. Some validation processes overlapped on the workstation, so wall times describe the observed runs. The full-matrix measurements used zero median scratch space. Scratch cleanup was verified in both modes.

The output root is `.scratch/lottery-mea/runs/rdr_memory_optimization_v1`. The accepted candidate comparisons and measurement summaries are in `validation_1152/<dataset>/transition.json` and `benchmark.json`. The matched full-matrix runs are under `validation/model_leeching/full-matrix` and `validation_sst2/Meaeq_SST-2/full-matrix`. The baseline and study locks and sampled measurement records are alongside each run. The pre-promotion regression evidence is `regression-with-parity.log`, which records 100 passing tests.

Recheck the Model Leeching transition from its captured candidate source. The command uses absolute input paths and a fresh verification destination.

```powershell
$repo = (Get-Location).Path
$python = (Resolve-Path '../mmd-llm-mea-detection/.venv/Scripts/python.exe').Path
$runs = Join-Path $repo '.scratch/lottery-mea/runs'
$root = Join-Path $runs 'rdr_memory_optimization_v1'
$candidate = Join-Path $root 'validation_1152/model_leeching/exact-blockwise'
Push-Location (Join-Path $root 'validation/candidate_source')
try {
    & $python -m lott.mea_backend_parity --repo $repo `
        --control-dir "$root/controls_replay/model_leeching" `
        --old-study "$runs/model_leeching_rdr_analysis_ablation_v1" `
        --baseline "$candidate/baseline" --study "$candidate/study" `
        --allow-model-leeching-report-exception --result "$root/model-leeching-recheck.json"
} finally {
    Pop-Location
}
```

For MeaeQ SST-2, use `validation_1152/Meaeq_SST-2/exact-blockwise`, the `controls_replay/Meaeq_SST-2` inventory, and the archived study at `multi_dataset_rdr_v1/Meaeq_SST-2/ablation`. Run that comparison without the Model Leeching report-source option.

## Promotion and capacity recovery

`promotion-eligible.json` records the two real-data transitions and both matched full-matrix replays. `promotion.json` pins the promoted source, the post-promotion regression log with 100 passing tests, and the 1,152-row fit cap. The recovery queue validates that record before it admits a dataset. It checkpoints locked banks and verified baseline and study stages. A retry starts in a fresh attempt directory.

```powershell
$python = Resolve-Path '../mmd-llm-mea-detection/.venv/Scripts/python.exe'
$root = '.scratch/lottery-mea/runs/rdr_memory_optimization_v1'
& $python '.scratch/lottery-mea-rdr-memory-optimization/run_recovery.py' "$root/recovery" `
    --promotion-gate "$root/promotion.json"
```

`recovery/checkpoint.json` distinguishes admitted, encoding complete, baseline or study running, verified, blocked and failed states. The linked reports carry numerical results after the corresponding study is verified.
