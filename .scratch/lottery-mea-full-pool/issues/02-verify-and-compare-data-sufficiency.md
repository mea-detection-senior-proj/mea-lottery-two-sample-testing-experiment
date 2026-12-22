# 02: Verify and Compare Data Sufficiency

**What to build:** Provide a verified before/after comparison of the legacy expanded and full-pool expanded protocols. A researcher can establish that only attacker eligibility changed under a controlled experiment, see which conditions gained capacity, and compare observed detector performance without treating newly sampled mixed windows as paired observations or assigning results to unavailable cells.

**Blocked by:** 01 - Implement Full-pool Attacker Evaluation.

**Status:** complete

- [x] Validate the control and follow-up protocol identities, identical dataset/ordered row manifest and aligned embedding identities, encoder and relevant numerical/runtime settings, exact ordered benign reference and evaluation memberships, unchanged configuration and seed streams, and exact benign-only window membership/order before labeling the comparison controlled.
- [x] On a deterministic paired fixture, verify unchanged reference geometry, standardization, weights, fixed thresholds, and benign-only decisions; compare numeric scores and diagnostics with a documented appropriate tolerance. Ignore timing and other non-deterministic metadata. Preserve original results and refuse controlled-comparison claims if required identities/invariants differ.
- [x] Support the documented fallback: if the historical expanded run cannot be verified against the current aligned embeddings or settings, generate a fresh legacy expanded control and full-pool expanded run on the same verified immutable aligned embeddings/configuration; do not assume repeated CUDA encoding is identical, silently substitute historical aggregates, or overwrite past runs.
- [x] Produce explicit per-seed before/after raw/retained/eligible test pool counts, promoted groups/rows, linked and deduplicated/excluded rows and reasons, and unchanged benign partition counts. Make both positive-gain and no-gain outcomes understandable.
- [x] Report old/new capacity and support per seed, size, condition, variant and decision. Separate newly supported, still unavailable, and mutually supported cells with clear reasons and actual attacker counts. Do not equate newly data-feasible compositions with universally runnable variants or fabricate a baseline TPR/FPR where a cell was unavailable.
- [x] Produce per-seed and descriptive across-seed TPR/FPR (mean/sample SD, denominators and comparable seeds), passing-seed counts under TPR >= 90% and FPR <= 5%, and each seed's and all-seed minimum effective evaluated sizes by method/decision/attacker condition. Distinguish not reached from unavailable, and compare metrics only on mutually supported conditions. Show all variants and decisions and newly supported results separately with readable tables/plots.
- [x] Identify identical benign-only windows and newly sampled attack-containing windows explicitly. Comparisons are descriptive for a development-exposed dataset; neither a paired mixed-window contrast nor a matched MMD benchmark, independent-user/campaign claim, unseen-attack-family guarantee, or streaming error-control claim is supported.
- [x] Validate the comparison and reporting behavior with reduced deterministic experiment fixtures, including matched control, mismatched identity, no-gain groups, newly feasible composition, remaining weighting-capacity limits, missing rates/denominators, and all-seed endpoint logic. Demonstrate the end-to-end comparison and verified reporting outputs on a bounded experiment before a full run.

**Spec:** [Full-pool attacker evaluation and data sufficiency](../../lottery-mea/spec-full-pool-attacker-evaluation.md), ADR 0001 and ADR 0002.

## Implementation evidence

- Comparison CLI: `python -m lott.mea_full_pool_report CONTROL FOLLOWUP --output FRESH_DIR`. Includes fresh-pair fallback on the same verified aligned bank.
- Implementation: `lott/mea_full_pool_report.py`; regression coverage: `tests/test_mea_full_pool_report.py` (4 bounded tests passed).
- Historical MeaeQ validation: all 1,764 declared cells, 48,000 benign score records and seeded memberships verified. Re-encoded BGE float32 aligned bank has identical input/embedding hashes to the historical run.
- Full suite after Ticket 02: 56/56 tests passed (19.492 s); controlled fixture reports generated successfully.

- Post-review verifier hardening: reject incompatible nested fresh-pair output paths before evaluation; verify raw omission lists; require supported detector/weight/threshold/runtime reasons for unavailable otherwise-feasible cells. All 60/60 unit tests passed after fixes (26.464 s).
- No scoring changes after the real benchmark was launched. Structural refactoring suggestions (shared capacity helper and presentation decomposition) are deferred to avoid changing the frozen experiment implementation.
