---
status: accepted
---

# Expand the eligible attacker test pool without changing benign membership

The existing grouped 80/20 split reserves approximately 80% of attacker queries even though LOTTERY learns only from benign reference traffic. Add a separately identified full-pool attacker evaluation protocol: reproduce the existing ordered benign reference and test partitions, then transfer only intact, eligible attacker-only development groups into the attacker test pool. Retain all mixed-label development groups on the reference side to preserve source-group isolation; their attacker rows remain ineligible for both fitting and evaluation. Keep the original grouped protocol and matched MMD benchmark unchanged.

## Rationale and consequences

- This controlled change measures the capacity benefit of reference-only learning without changing benign membership, the 40:10:50 reference allocation, detector formulas, or the benign-only evaluation windows. Attack-containing windows are drawn anew from the expanded pool; comparisons are descriptive rather than paired at the mixed-window level.
- Full-pool means all eligible attacker rows, not necessarily all raw rows. Shared source groups and deduplication can limit the attainable gain, including cases with no gain. Never sacrifice source-group isolation to attain 100%.
- Retain distinct rows within every detection window and the original capacity checks. Defer alternative reference allocations (including 40:25:35), bootstrap calibration, within-window sampling with replacement, and grouped five-fold cross-testing. Unsupported conditions remain visible rather than being forced to run.
- Begin with MeaeQ SST-2; implement the policy generically for the existing dataset interface. This is a development-exposed data-efficiency experiment, not independent final validation or a matched comparison with attack-informed Deep Kernel MMD.

ADR 0001 remains authoritative for the historical and matched protocols. This decision extends only the new full-pool protocol.
