# 04: Blockwise LOF-RDR

**What to build:** A researcher can fit and score LOF from complete benign reference traffic using row-block nearest-neighbor computations rather than materializing every reference-pair distance at once, with behavior preserved against the historical control.

**Blocked by:** 02 (Disk-backed Exact Median).

**Status:** ready-for-agent

- [ ] Compute each row block against the complete ordered reference neighbor universe, preserving CPU Float64 distance calculation, original k=20, k+1 selection and drop-first convention. Do not silently introduce self-index masking, changed tie ordering or approximate nearest-neighbor search.
- [ ] Retain only necessary neighbor distances and indices plus bounded temporary working blocks; once the reference k-distances are available, use the unchanged reachability-distance, median LRD and query scoring formulas. Preserve duplicate/equal-distance and tiny diagonal behavior instead of redefining LOF.
- [ ] Convey resolved block size through the staged MEA candidate path and expose the existing raw and standardized score interface. Preserve the explicit Full Matrix control and generic upstream public behavior; do not alter kNN or Mahalanobis geometry.
- [ ] Compare reference k-distances, neighbor-derived quantities, LRD, calibration statistics and raw/standardized LOF scores to faithful Full Matrix control calculations at absolute/relative 1e-10 and check downstream decisions. Record numerical/tie discrepancies rather than masking them as successful parity.
- [ ] Add focused tests for distinct distances, equal-distance neighbors, duplicate embeddings, self/tiny-diagonal artifacts, realistic BGE-shaped Float64 embeddings, multiple block sizes and uneven final blocks. Exercise original degenerate/unsupported behavior and verify evaluation data cannot affect reference fitting.
- [ ] Test unsafe configuration/resource handling and demonstrate bounded row working storage plus O(nk) retained neighbor results rather than O(n²) storage. Preserve legacy default, run relevant regression tests and document any still-open parity/tie risk.

Spec: LOTTERY MEA - Exact RDR Memory Optimization and Capacity Recovery.
