# 03: Blockwise ME-RDR

**What to build:** A researcher can fit and score the ME representation of the candidate CPU Float64 detector without constructing the entire reference kernel matrix in RAM, preserving its exact reference geometry and the legacy control.

**Blocked by:** 02 (Disk-backed Exact Median).

**Status:** ready-for-agent

- [ ] Reuse the agreed exact median and complete ordered benign reference training pool. Preserve the existing Euclidean/RBF kernel and ME scoring/scaling formula; do not replace the kernel, orientation, bandwidth estimator or reference rows.
- [ ] Compute the full-reference kernel in bounded row blocks and accumulate the Float64 sum and count before dividing by n*n. Account for every pair and retain only necessary working blocks and scalar reduction state, never a full n*n kernel or distance matrix in RAM.
- [ ] Expose the behavior through the staged MEA candidate fitting path, with the original Full Matrix implementation still selectable and unchanged for historical/upstream controls. Reuse the existing raw and standardized score interfaces and existing finite-value/unsupported policies.
- [ ] Respect validated block size and resource budget, record the actual block shape and relevant fit timing; support uneven tails and refuse unsafe configuration rather than silently performing full-matrix allocation.
- [ ] Demonstrate a bounded fit/score comparison against the authentic Full Matrix calculation, including bandwidth, reference kernel mean, calibration mean/std, raw and standardized ME scores, and downstream statistical outputs within the existing absolute/relative 1e-10 tolerance and exact consequences where applicable.
- [ ] Add behavior tests for known values, realistic Float64 embeddings, duplicate/degenerate cases, block size one, uneven blocks and final one-row tails. Check that other RDR scores and generic upstream behavior have not been changed and that evaluation data does not influence fitting.
- [ ] Retain legacy default and record focused regression/parity evidence; no claims of bitwise identity, accepted whole-backend parity or measured overall RAM improvement before later validation.

Spec: LOTTERY MEA - Exact RDR Memory Optimization and Capacity Recovery.
