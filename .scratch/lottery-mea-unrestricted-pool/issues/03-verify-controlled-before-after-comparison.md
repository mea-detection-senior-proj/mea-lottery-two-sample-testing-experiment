# 03: Verify Controlled Before/After Comparison

**What to build:** A researcher can compare a verified source-group-isolated full-pool control to the new unrestricted attacker evaluation, demonstrate that benign fitting and evaluation remain unchanged, and obtain complete coverage and detection-performance comparisons without misrepresenting newly sampled mixed windows as paired trials.

**Blocked by:** 02 — Measure Actual Attacker Coverage.

**Status:** complete

- [x] Provide a protocol-aware comparison workflow from the isolated-full-pool control to the unrestricted follow-up, without weakening the older whole-group promotion or matched-comparison validators. Verify protocol/selection identities, canonical ordered row memberships, data conservation, effective disjointness and permitted cross-label overlaps; verify the entire retained attacker pool and the control-prefix/additions relationship.
- [x] Verify current input/row manifest, frozen encoder, aligned embedding data and hashes, identical expanded settings and compatible deterministic numerical/runtime settings, rather than trusting filenames or a declared bank identity. Support verification/reuse of a saved aligned embedding bank.
- [x] Show that all four ordered benign membership arrays and benign-only window designs are exactly equal. Check reference-dependent geometry, standardization, weights, thresholds and benign-only numerical scores within a documented appropriate tolerance; rejection decisions and measured FPR counts must agree exactly under the same deterministic numerical settings.
- [x] Mark any failed input, membership, numerical or decision invariant as unverified; investigate and withhold claims of a controlled pool effect. Provide a fresh-control fallback using the same verified aligned bank and settings as the unrestricted follow-up, with fresh paths and no modification to historical outputs.
- [x] Report raw/retained/prior/new attacker counts and removals, actual unique participation, source overlaps, and newly supported, mutually supported, and still unsupported conditions. Preserve per-seed rates and denominators, descriptive across-seed means and standard deviations, passing-seed counts, and TPR deltas on common supported conditions. Identify separately coverage gains that do not add feasible grid cells.
- [x] Compute per-seed and all-three-seed minimum effective evaluated windows using TPR >= 90% and measured FPR <= 5% at the same evaluated size. Distinguish not reached, unavailable, newly supported and common-grid endpoints; never treat unsupported outcomes as zero or extrapolate performance.
- [x] Explicitly state that attack-containing windows are resampled, repeated finite-pool windows are not independent source-population observations, and results are a source-overlapping reference-only data-efficiency comparison rather than paired mixed-window, unseen-source, independent final-validation, stream-level false-alarm or matched Deep Kernel performance claims.
- [x] Emit machine-readable verification, per-seed/method/decision/condition comparison and coverage/availability evidence, with a readable before/after report and appropriate plots. Preserve negative and null empirical findings. Detection improvement is not an implementation acceptance requirement.
- [x] Test using miniature actual experiment artifacts and tampered/invalid inputs: correct verification and fresh-control decisions, overlap and coverage conservation, benign-only invariant failures, method-specific unavailability, common versus full-grid endpoints, missing rates, denominators and all-seed pass criteria. Verify existing isolated and matched reports still work and cannot accept unrestricted inputs as equivalent protocols.

Spec: LOTTERY — Unrestricted Attacker Evaluation Pool.

Implementation evidence: `lott/mea_unrestricted_report.py`; `tests/test_mea_unrestricted_report.py` (4 tests passed, including three-seed miniature runs, tampered membership/audit/lock/diagnostics/scores/rates, and actual fresh-pair fallback). Historical canonical control audit and preflight replay matched all three seeds. Model Leeching full expanded run remains Ticket 04.

