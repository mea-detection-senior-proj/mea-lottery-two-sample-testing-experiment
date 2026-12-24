# Historical full-matrix controls

The researcher authorized continuation with one documented gap in Model Leeching's baseline source inventory. The historical lock records the following SHA-256 for `lott/mea_unrestricted_report.py`.

```text
21b950b41927527bd572e143743cb7a396b9a253303d5d009e3ef69cc108a928
```

The available source has SHA-256 `893de188bd46f8cafccb289c411b3c430710c2906239ff457d22b9265be99658`. That hash agrees with the later Model Leeching before/after comparison record and the MeaeQ SST-2 baseline lock. The working tree, Git history and local snapshots did not yield the earlier revision. The historical baseline recorded the file in the complete package source inventory. The existing strict numerical verifier passed, and the capture command returned an incomplete-provenance status for the package inventory.

The baseline runner does not import this module when it fits the detector, calibrates, scores windows, or writes the baseline report. It inventories the file along with other package sources. The study imports the module's input-verification helpers. The later snapshot validated the archived membership, score records and draw hashes, and the full-matrix replay reproduced the archived study scores. The exception applies only to this filename and this pair of recorded hashes for the Model Leeching baseline. The historical lock and default strict numerical verification are preserved.

| Control evidence | Model Leeching | MeaeQ SST-2 |
| --- | ---: | ---: |
| Baseline source entries matching archived lock | 14 of 15 | 20 of 20 |
| Study source entries matching archived lock | 5 of 5 | 5 of 5 |
| Baseline method/decision cells checked | 1,764 | 1,764 |
| Archived ablation configurations inventoried | 54 | 54 |
| Archived ablation window records checked for coverage | 1,166,400 | 1,166,400 |
| Replayed query and holdout score records | 190,136 | 90,516 |
| Maximum absolute replay difference in raw or standardized query scores | 0 | 0 |

Both archives passed the existing strict checks for numerical source, runtime, input hashes, normalized aligned arrays, canonical partitions and ordered windows. Every available fixed-calibration draw hash was reproduced. The full-matrix reference fits reproduced the archived query score tables on all three seeds. A bounded baseline and study integration test passed from each captured source snapshot.

The exact Model Leeching study report source was recovered by reversing the recorded report-title change and extra terminating newline from the later study invocation. Its bytes match the original Model Leeching study lock. MeaeQ SST-2 needed no source reconstruction.

The source snapshots and artifact inventories are under `.scratch/lottery-mea/runs/rdr_memory_optimization_v1/controls_replay`, with a separate `inventory.json` for each dataset. The inventories include the interpreter and dependencies, lock and artifact hashes, ordered membership hashes, calibration draw identities and reference score replay evidence. Window-level numerical replay, full benchmark resource measurements and candidate comparisons are still pending.

## Reproduction

Run from the repository root with a fresh output path. The archived interpreter is Python 3.14.4 with PyTorch 2.11.0+cu128 and NumPy 2.5.5. Reference fitting and scoring use CPU Float64 with four Torch threads.

```powershell
$python = Resolve-Path '../mmd-llm-mea-detection/.venv/Scripts/python.exe'
$capture = '.scratch/lottery-mea-rdr-memory-optimization/capture_controls.py'
$dest = '.scratch/lottery-mea/runs/rdr_memory_optimization_v1/control_reproduction'
$source = '.scratch/lottery-mea/runs/rdr_memory_optimization_v1/controls_replay'
& $python $capture $dest --source-root $source --allow-model-leeching-report-exception
```

The optional `--model-leeching-report-source` argument accepts the original file after checking its bytes against the historical baseline lock. The capture stores that baseline package separately from the source for the later study.

To rerun either bounded integration test, run this command from the respective snapshot's `source` directory with the same interpreter.

```powershell
& $python -m unittest discover -s tests -p test_mea_rdr_study.py
```
