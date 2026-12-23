# 02: Measure Actual Attacker Coverage

**What to build:** A completed unrestricted experiment tells the researcher exactly how many eligible attacker rows were planned for sampling and actually evaluated, both per seed/condition and across conditions, without changing the random sampling design or miscounting windows shared by different LOTTERY variants.

**Blocked by:** 01 — Implement Unrestricted Attacker Evaluation Protocol.

**Status:** completed

- [x] Derive coverage from verified attacker test membership and ordered sampled window row positions, using actual scoring evidence to determine whether a sampled window was evaluated by at least one method/decision. Keep planned participation and actual evaluated participation distinguishable where capacity or numerical failures prevent scoring.
- [x] For each seed and attack-containing condition (window size and actual condition identity), count distinct retained attacker row positions present in planned windows and in evaluated windows. Divide by the entire eligible retained attacker pool for that seed; retain both numerators and denominator, distinguish unavailable/not-evaluated conditions from supported zero coverage, and do not assign coverage to an unsupported condition as if it had been evaluated.
- [x] Compute the union across evaluated attack-containing conditions per seed, including eligible rows never evaluated. Count each shared window and each unique attacker row position once in the appropriate union, not once per variant, decision, draw, or overlapping condition. Do not confuse raw row count, retained eligibility, actual coverage, or a pure-attack fraction with one another.
- [x] Preserve the current random-window sampling distribution, draw counts, seed streams, exact compositions, and within-window no-replacement behavior. Do not force exhaustive coverage, reshuffle memberships, or increase draws to satisfy a coverage target.
- [x] Persist machine-readable planned and evaluated unique-coverage results and include a readable summary in the standard unrestricted experiment report, with explicit limitations on dependent finite-pool resampling. Include coverage for the isolated control when the necessary artifacts are verified; use the appropriate per-protocol eligible denominator when reporting a coverage percentage, and disclose any unavailable evidence.
- [x] Verify the coverage artifact and report through bounded end-to-end runs and small known-membership fixtures: repeated rows across windows and shared scores are not double-counted; conditions with partial, failed or unsupported scoring are handled correctly; eligible never-sampled rows remain visible; unions and denominators agree with the underlying membership and scores.
- [x] Confirm that adding coverage reporting does not alter detector scores, decisions, TPR/FPR, capacity, or behavior of prior protocols. Run relevant regression tests.

Spec: LOTTERY — Unrestricted Attacker Evaluation Pool.

Implementation evidence: `lott/mea_coverage.py`, `lott/mea_report.py`, `tests/test_mea_coverage.py`. The read-only `measure_coverage` API supports the historical isolated control; the unrestricted per-run report persists JSON and seed/condition CSVs. New coverage tests: 3/3 passed (bounded actual experiments, overlap/partial scoring/unsupported fixture, tamper rejection). Focused pool and comparison regressions: 19/19 passed. Report regressions: 3/3 passed.
