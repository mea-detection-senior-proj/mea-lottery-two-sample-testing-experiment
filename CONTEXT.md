# LOTTERY Model Extraction Detection

Reference-only two-sample testing for detecting suspicious model extraction traffic under limited incoming query budgets.

## Language

**Benign reference traffic**:
Historical legitimate queries defining the expected traffic distribution.
_Avoid_: Attacker reference, benign test traffic

**Detection window**:
A group of incoming queries tested together for a departure from the benign reference distribution.
_Avoid_: Single-query classification, attack-query count

**Attacker fraction**:
The proportion of attacker queries in a detection window, known for experimental evaluation but not assumed known at detection time.
_Avoid_: Window size, query budget

**Pure-attack detection window**:
A detection window with attacker fraction equal to one.
_Avoid_: Using the entire attacker dataset for testing

**Attacker test pool**:
Attacker queries eligible for forming evaluation windows under a particular test protocol.
_Avoid_: All queries in every detection window, attack training examples

**Reference-only learning**:
Learning reference-dependent representations, standardization, and weights from benign data without attacker examples.
_Avoid_: Supervised attack classification, attack-informed kernel learning

**Primary benchmark**:
A comparison of LOTTERY and the existing MMD detectors using a common held-out test protocol.
_Avoid_: Comparing results from different test splits as matched results

**Reference-only data-efficiency experiment**:
A separate experiment investigating the data-capacity benefit of not requiring attacker examples for learning.
_Avoid_: Combining its results with the matched primary benchmark

**Full-pool attacker evaluation**:
Source-group-isolated evaluation that appends all eligible attacker-only development groups for constructing detection windows, without fitting on attackers. Mixed groups linked to benign reference rows remain ineligible. This is distinct from independent final validation and does not imply every raw attacker row is eligible or that every window contains the entire pool.
_Avoid_: Pure-attack detection window, independent final validation

**Unrestricted attacker evaluation**:
An opt-in reference-only study making every retained attacker row eligible, preserving the ordered benign reference and test partitions while permitting cross-label source overlap. Normalized duplicate and ambiguous cross-label text exclusions stay in force. Eligibility is not actual sampled or evaluated coverage.
_Avoid_: Source-disjoint evaluation, independent final validation, matched MMD benchmark

**Cross-label source overlap**:
Retained attacker evaluation rows sharing an audited source ID or transitive source group with retained benign reference rows. Effective row purposes remain disjoint even when a source group spans those purposes. It does not establish attacker influence on reference-only fitting.
_Avoid_: Identical cross-label text (excluded), duplicate row assignment, unseen-source validation

**Source-group isolation**:
Separation of reference and evaluation traffic so that queries linked by audited source identifiers or content remain on the same side of the boundary. This does not establish independence of real-world users or attack campaigns.
_Avoid_: Independent-user guarantee, unrestricted full-pool evaluation

**Suspicious detection window**:
A window that produces statistical evidence of a departure from benign traffic; this is not proof of extraction intent.
_Avoid_: Confirmed attacker, identified malicious query

**Official-code LOTTERY**:
The upstream implementation's version of the detector, retaining its statistical formula and explicitly documenting experimental settings.
_Avoid_: Assuming it is identical to the paper's mathematical statistic

**Paper-aligned LOTTERY**:
A separately identified detector implementing the mathematical formulation described in the LOTTERY paper.
_Avoid_: Silently replacing the official-code variant
