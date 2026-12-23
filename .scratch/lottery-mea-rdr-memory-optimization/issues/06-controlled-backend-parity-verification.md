# 06: Controlled Backend Parity Verification

**What to build:** A researcher can compare an authentic historical Full Matrix control with an explicitly identified blockwise candidate, verifying scientific equivalence through the complete MEA baseline and 54-configuration RDR study without disabling existing source/lock verification.

**Blocked by:** 01 (Preserve Historical Control & Provenance), 05 (Resource-aware MEA Pipeline).

**Status:** ready-for-agent

- [ ] Provide a deliberately scoped implementation-transition verification path using verified original source/runtime evidence, candidate identity, explicit backend settings, archived artifact hashes and current input/row/embedding identity. Recheck unchanged protocol, partitions, ordered windows, calibration/permutation streams and draw hashes. Record both identities and the transition; fail closed for unrelated drift, tampering, mismatched inputs or incomplete evidence.
- [ ] Preserve strict same-source historical verification as the default behavior outside this explicit transition. Do not mutate the original locks, suppress core hash checks generally, accept arbitrary source differences or equate newly added operational metadata with changed scientific geometry.
- [ ] Compare baseline methods/decisions including supported precision/sensitivity weights and the full RDR study (nine subsets × three formula identities × two decisions), all supported/unavailable seed/window/condition records and query diagnostic populations. Verify unique row/window/configuration identities, coverage, counts and exact membership—not only aggregate CSVs or all-four subsets.
- [ ] Compare bandwidth, kernel/LOF derived quantities where captured, calibration and geometry diagnostics, raw/standardized/paper scores, query operating points/AUROC/AP/correlations, learned weights, statistics, thresholds and p-values within absolute/relative 1e-10. Verify each score array's own hash but compare numeric values between backends rather than demanding byte-identical score hashes.
- [ ] Require exact discrete rank, rejection flags, availability/reason semantics, counts and denominators, seed-level rates and minimum evaluated-window/status parity. Undefined quantities remain unavailable. A numerically small discrepancy which changes a decision or endpoint is a failure; a missing or duplicated record is a failure. Report maximum deviations and concrete first mismatching identities, not silent tolerance widening.
- [ ] Run paired bounded end-to-end control/candidate baseline and RDR study tests on locked synthetic/representative fixtures, including all 54 configurations, the original strict decision/tie conventions, held-out query labels not affecting fit, and end-to-end numerical/discrete comparison. Cover source/runtime/input/lock/membership tampering, wrong backend, unsupported/missing records, tolerance failures and within-tolerance discrete mismatch.
- [ ] Produce the reusable transition report and manifest, verification commands, complete test evidence and full release-gate checklist. Run the complete regression suite plus focused/bounded integrated tests before authorizing full real validation. Leave default promotion pending both mandatory datasets.

Spec: LOTTERY MEA - Exact RDR Memory Optimization and Capacity Recovery.
