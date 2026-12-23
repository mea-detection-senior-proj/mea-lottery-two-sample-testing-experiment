---
status: accepted
---

# Permit cross-label source overlap in a separate unrestricted attacker evaluation

LOTTERY fits its RDR geometry, standardization, weights and fixed thresholds exclusively from benign historical queries. The source-group-isolated full-pool evaluation in ADR 0002 intentionally excludes attacker rows in mixed groups allocated to benign reference purposes. For datasets such as Model Leeching this prevents a coverage gain even though no attacker row is used for fitting.

Add the opt-in protocol `lottery-mea-expanded-unrestricted-attacker-v1`. First recreate the canonical legacy grouped allocation and its isolated full-pool expansion. Preserve all four ordered benign partitions and append the remaining retained attacker rows in reference-partition, group and row order after the isolated attacker prefix. Every retained attacker is eligible regardless of source relationship; same-label normalized duplicate and ambiguous cross-label text removals remain mandatory. Retain original group provenance separately from effective row roles. Audit mixed-group links, row conservation and benign group isolation, never claiming that crossing a source-group boundary is independent source validation.

## Consequences

- Use the existing 40:10:50 benign split, expanded grid, seeded random-window streams, reference-only fitting, weighting and decision rules; benign-only windows remain identical. Sampling is without replacement within each window and allows reuse across windows. No exhaustive coverage is required.
- This paper-inspired protocol permits distinct but related queries to participate in separate purposes. It does not prove unseen-source generalization, independent final validation, or improved test power. Identical texts remain excluded, and source IDs are not detector features.
- Compare with the isolated full-pool control on a verified aligned embedding bank. Attack-containing windows are resampled, so mixed-window changes are descriptive rather than paired observations. Method capacity limitations, including paper weighting at Q1500, remain independent of attacker eligibility.
- This decision applies only to unrestricted reference-only data-efficiency evaluation. ADR 0001 and ADR 0002 remain authoritative for matched and source-group-isolated protocols, respectively; historical controls shall not be overwritten or reinterpreted.
