# Full-pool implementation review

Review fixed point: the existing HEAD and working-tree changes (including new untracked implementation/test files). Git metadata is read-only in this execution environment; no separate branch/worktree or PR was created.

## Standards review

- Fixed: fresh-pair destination ancestry validation now rejects incompatible overlapping paths before expensive evaluations; regression tests cover rejection.
- Deferred (nonblocking maintainability suggestions): shared capacity helper and decomposition of comparison verification/presentation. The capacity cross-check is intentionally independent of the experiment's scoring path, and a broader refactor would not serve this frozen-protocol experiment.
- No documented coding-standard violations or identified benchmark arithmetic error.

## Spec review

- Fixed: report verification checks raw exclusion positions against the retained complement, reason totals and attacker labels when source-row ordering is inferable, and group-count/membership consistency.
- Fixed: otherwise feasible unsupported cells require a corresponding recorded diagnostic or recognized bounded-window evaluation failure; arbitrary unavailable reasons are rejected.
- No blocking defect in allocation, source-group isolation, sampling, detector configuration or historical-control behavior.

Final review-fix regression: 60/60 tests passed (26.464 s). The review fixes modify comparison/report code only; they do not change detector fitting, statistic, sampling, or decision rules. The final report is verified separately on the completed run with this hardened verifier.
