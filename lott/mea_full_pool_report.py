"""Verify and compare expanded LOTTERY results differing only in attacker eligibility."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import mean, stdev
import sys

import numpy as np

from .mea import (
    EXPANDED_FRACTIONS, EXPANDED_PROTOCOL, EXPANDED_SIZES, FIXED,
    FULL_ATTACKER_PROTOCOL, POOLED, Experiment, cell_metadata, digest_array,
    run_experiment, write_csv, write_json,
)
from .mea_data import (
    FULL_ATTACK_SELECTION, LEGACY_ATTACK_SELECTION, Split, draw_windows,
    BGE_MODEL, COMPARATOR_BGE_SHA256, _verify_bge_matrix, load_rows, row_fingerprint,
)
from .mea_report import (
    _availability, _csv, _json, _md_table, _rate, _relative_link,
    generate_report, summarize_rates,
)
from .mea_statistics import passes_target


# Float64 scoring may differ slightly if a larger test pool changes batch shapes.
# Memberships, decisions, permutations, hashes and integer counts are exact.
RTOL = ATOL = 1e-10
BENIGN_PARTS = ("train", "calibration", "holdout", "benign_test")
PARTS = (*BENIGN_PARTS, "attack_test")
CORE_SOURCES = ("mea_detector.py", "mea_statistics.py", "mea_weights.py",
                "mea_threshold.py", "rdr.py", "lott.py", "wrapper.py")
KEY_FIELDS = ("seed", "window_size", "condition", "method", "decision")
DESIGN_FIELDS = ("seed", "window_size", "condition", "requested_fraction", "attack_count", "actual_fraction")


def _require(test, message):
    if not test:
        raise ValueError(f"Not a verified controlled comparison: {message}")


def _numeric_equal(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_numeric_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_numeric_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=RTOL, abs_tol=ATOL)
    return type(a) is type(b) and a == b


def _key(row, fields=KEY_FIELDS):
    return tuple(row[name] for name in fields)


def _validate_destinations(control, follow_up, output, *, fresh_pair=False):
    """Protect the control and reject impossible nested run paths before computation."""
    control, follow_up, output = (Path(p).resolve() for p in (control, follow_up, output))
    _require(not control.is_relative_to(follow_up) and not follow_up.is_relative_to(control),
             "control and follow-up must be distinct, non-nested directories")
    _require(not output.is_relative_to(control) and not control.is_relative_to(output),
             "comparison cannot write into the historical control or an ancestor of it")
    _require(not follow_up.is_relative_to(output), "comparison cannot be the follow-up or its ancestor")
    if fresh_pair:
        _require(not any(p.exists() for p in (control, follow_up, output)),
                 "fresh control, follow-up and comparison paths must not exist")
    return control, follow_up, output


def _verify_lock(old, new):
    for lock, protocol, policy in ((old, EXPANDED_PROTOCOL, LEGACY_ATTACK_SELECTION),
                                   (new, FULL_ATTACKER_PROTOCOL, FULL_ATTACK_SELECTION)):
        _require(lock["settings"]["protocol"] == protocol, f"expected protocol {protocol}")
        # Authentic historical controls predate the explicit selection field.
        _require(lock.get("attacker_selection_policy", LEGACY_ATTACK_SELECTION) == policy,
                 f"wrong selection policy for {protocol}")
        for name in ("row_manifest_sha256", "aligned_embedding_sha256"):
            value = lock["inputs"].get(name)
            _require(isinstance(value, str) and len(value) == 64, f"missing {name}")
        _require("encoder" in lock["inputs"], "missing encoder identity")
    _require(old["inputs"] == new["inputs"], "dataset, ordered row manifest, encoder or embedding identity differs")
    _require({k: v for k, v in old["settings"].items() if k != "protocol"} ==
             {k: v for k, v in new["settings"].items() if k != "protocol"}, "experiment settings differ")
    for name in ("methods", "rdr_geometry", "random_streams", "decision_rules", "research_endpoint", "draw_policy"):
        _require(old[name] == new[name], f"{name} differs")
    for name in ("python", "numpy", "torch", "torch_threads_per_worker", "seed_workers", "platform"):
        _require(name in old["runtime"] and old["runtime"][name] == new["runtime"].get(name), f"runtime {name} differs")
    for name in CORE_SOURCES:
        identity = old["runtime"]["source_sha256"].get(name)
        _require(identity is not None and identity == new["runtime"]["source_sha256"].get(name), f"core source {name} differs")


def _plan(run, seed, config, preflight):
    directory = run / f"seed_{seed}"
    audit = _json(directory / "split_audit.json")
    design = _json(directory / "window_design.json")
    diagnostic = _json(directory / "detector.json")
    with np.load(directory / "membership.npz", allow_pickle=False) as bank:
        arrays = {name: bank[name] for name in bank.files}
    for name in PARTS:
        a = arrays[name]
        _require(a.ndim == 1 and a.dtype.kind in "iu" and (a >= 0).all() and len(np.unique(a)) == len(a),
                 f"seed {seed}: invalid {name}")
        _require(audit["rows"][name] == len(a), f"seed {seed}: {name} audit count differs")
        _require(preflight[str(seed)][f"{name}_rows"] == len(a), f"seed {seed}: {name} preflight count differs")
    positions = np.concatenate([arrays[name] for name in PARTS])
    _require(len(np.unique(positions)) == len(positions), f"seed {seed}: row purposes overlap")
    groups = audit["group_membership"]
    _require(set(groups) == {"train", "calibration", "holdout", "test"}, "invalid group purposes")
    _require(all(isinstance(members, list) and all(isinstance(group, list) and group for group in members)
                 for members in groups.values()), "invalid or empty retained groups")
    _require(audit["group_counts"] == {name: len(group) for name, group in groups.items()} and
             audit["total_groups"] == sum(len(group) for group in groups.values()), "incorrect group counts")
    raw_counts = audit["input_row_counts"]
    _require(set(raw_counts) == {"benign", "attack"} and all(type(n) is int and n >= 0 for n in raw_counts.values()),
             "invalid raw row counts")
    raw_count = sum(raw_counts.values())
    retained = [i for members in groups.values() for group in members for i in group]
    _require(audit["group_audit_disjoint"] is True and len(retained) == len(set(retained)) and
             all(type(i) is int and 0 <= i < raw_count for i in retained), "invalid grouped membership")
    _require(len(retained) + audit["cross_label_rows_removed"] + audit["same_label_duplicates_removed"] == raw_count,
             "raw/retained grouped row count disagrees")
    for name in ("train", "calibration", "holdout"):
        purpose = {i for group in groups[name] for i in group}
        _require(set(arrays[name]) <= purpose, f"seed {seed}: {name} rows outside group purpose")
    _require(set(np.r_[arrays["attack_test"], arrays["benign_test"]]) ==
             {i for group in groups["test"] for i in group}, f"seed {seed}: test purpose differs")
    split = Split(*(arrays[name] for name in PARTS), audit)
    expected = [cell for size in config.sizes for cell in draw_windows(
        split, seed, size, config.fractions, config.test_draws, minimum_one=config.minimum_one)]
    _require(len(design) == len(expected), "window grid incomplete")
    cells = {}
    for item, expected_cell in zip(design, expected):
        meta = cell_metadata(seed, expected_cell)
        _require(all(item[name] == meta[name] for name in DESIGN_FIELDS) and item["reason"] == expected_cell.reason,
                 f"seed {seed}: window design differs from seeded composition")
        if expected_cell.windows is None:
            _require("array" not in item and "sha256" not in item, "unavailable condition has saved windows")
        else:
            windows = arrays[item["array"]]
            _require(digest_array(windows) == item["sha256"] and np.array_equal(windows, expected_cell.windows),
                     f"seed {seed}: changed window hash or ordered seeded memberships")
        cells[(seed, item["window_size"], item["condition"])] = item
    _require(set(arrays) == set(PARTS) | {c["array"] for c in design if "array" in c}, "unexpected membership arrays")
    capacity = preflight[str(seed)]
    for size in config.sizes:
        _require(capacity["sizes"][str(size)] == {"paper_weight_capacity": len(split.calibration) > size,
                 "fixed_threshold_capacity": len(split.holdout) >= size, "pooled_permutation_capacity": len(split.holdout) > 0},
                 f"seed {seed}: incorrect method preflight capacity")
    if "conditions" in capacity:
        _require(len(capacity["conditions"]) == len(expected), "incomplete preflight condition coverage")
        for detail, cell in zip(capacity["conditions"], expected):
            count = cell.attack_count
            _require(detail == {**cell_metadata(None, cell), "reason": cell.reason,
                     "benign_test_capacity": None if count is None else len(split.benign_test) >= cell.size - count,
                     "attacker_test_capacity": None if count is None else len(split.attack_test) >= count,
                     "paper_weight_capacity": len(split.calibration) > cell.size,
                     "fixed_threshold_capacity": len(split.holdout) >= cell.size,
                     "pooled_permutation_capacity": len(split.holdout) > 0}, "preflight condition capacity differs")
    elif config.protocol == FULL_ATTACKER_PROTOCOL:
        _require(False, "full-pool preflight lacks separate condition capacities")
    return split, arrays, cells, diagnostic


def _verify_expansion(seed, old, new):
    a, old_arrays, old_cells, old_diag = old
    b, new_arrays, new_cells, new_diag = new
    for name in BENIGN_PARTS:
        _require(np.array_equal(old_arrays[name], new_arrays[name]), f"seed {seed}: ordered benign {name} changed")
    _require(old_cells.keys() == new_cells.keys(), "design grid keys differ")
    _require(_numeric_equal(old_diag, new_diag), f"seed {seed}: reference fit/standardization/weights/threshold diagnostics differ")
    for field in ("raw_attack_rows", "retained_attack_rows", "legacy_test_attack_rows", "promoted_attack_rows",
                  "eligible_test_attack_rows", "excluded_linked_attack_rows", "excluded_raw_attack_rows"):
        _require(type(b.audit["attacker_pool_expansion"][field]) is int, f"invalid expansion count {field}")
    expansion = b.audit["attacker_pool_expansion"]
    old_groups, new_groups = a.audit["group_membership"], b.audit["group_membership"]
    for name in ("input_row_counts", "grouping_policy", "cross_label_unique_texts_removed", "cross_label_rows_removed",
                 "same_label_duplicates_removed", "reference_targets", "eligible_development_benign",
                 "total_groups", "group_targets", "reference_split_stream", "group_split_seed"):
        _require(a.audit[name] == b.audit[name], f"seed {seed}: grouped reference audit {name} differs")
    _require(expansion["legacy_group_membership"] == old_groups and expansion["legacy_group_counts"] == a.audit["group_counts"],
             "expansion does not start from control ownership")
    promoted, linked = [], []
    expected_groups = {}
    for p in ("train", "calibration", "holdout"):
        retained_benign = set(old_arrays[p])
        expected_groups[p] = []
        for group in old_groups[p]:
            attackers = [i for i in group if i not in retained_benign]
            if attackers and len(attackers) == len(group):
                promoted.append({"from": p, "group": group, "attack_rows": attackers})
            else:
                expected_groups[p].append(group)
                if attackers:
                    linked.append({"partition": p, "group": group, "attack_rows": attackers})
    expected_groups["test"] = [*old_groups["test"], *(g["group"] for g in promoted)]
    added = [i for g in promoted for i in g["attack_rows"]]
    excluded = [i for g in linked for i in g["attack_rows"]]
    _require(expected_groups == new_groups and promoted == expansion["promoted_groups"], "incorrect whole-group promotion")
    _require(linked == [{k: v for k, v in g.items() if k != "reason"} for g in expansion["excluded_linked_groups"]]
             and all(g.get("reason") for g in expansion["excluded_linked_groups"]), "incorrect linked-group exclusions")
    _require(np.array_equal(new_arrays["attack_test"], np.r_[old_arrays["attack_test"], added]), "attacker test prefix/additions differ")
    raw_attack = a.audit["input_row_counts"]["attack"]
    old_eligible, new_eligible = len(a.attack_test), len(b.attack_test)
    retained_attack = new_eligible + len(excluded)
    reasons = expansion["excluded_attack_rows_by_reason"]
    removed = expansion["removed_raw_row_positions"]
    _require(set(removed) == {"cross_label_ambiguous", "same_label_duplicate"} and
             set(reasons) == set(removed) | {"linked_benign_reference"}, "incorrect raw-removal reasons")
    raw_count = sum(b.audit["input_row_counts"].values())
    _require(all(isinstance(positions, list) and all(type(i) is int and 0 <= i < raw_count for i in positions)
                 for positions in removed.values()), "invalid raw-removal positions")
    removed_positions = [i for positions in removed.values() for i in positions]
    retained_positions = {i for groups in new_groups.values() for group in groups for i in group}
    _require(len(removed_positions) == len(set(removed_positions)) and set(removed_positions).isdisjoint(retained_positions) and
             set(removed_positions) | retained_positions == set(range(raw_count)) and
             len(removed["cross_label_ambiguous"]) == b.audit["cross_label_rows_removed"] and
             len(removed["same_label_duplicate"]) == b.audit["same_label_duplicates_removed"] and
             all(type(reasons[k]) is int and 0 <= reasons[k] <= len(removed[k]) for k in removed), "incorrect raw-removal audit")
    # CLI loader preserves raw benign then attacker order. Generic fixture/API
    # inputs can instead be interleaved, in which case discarded labels cannot
    # be recovered from membership files alone; validate the aggregate below.
    benign_boundary = b.audit["input_row_counts"]["benign"]
    retained_benign = {i for part in BENIGN_PARTS for i in new_arrays[part]}
    retained_attack_positions = retained_positions - retained_benign
    _require(len(retained_benign) <= benign_boundary and len(retained_attack_positions) == retained_attack,
             "incorrect retained label counts")
    if all(i < benign_boundary for i in retained_benign) and all(i >= benign_boundary for i in retained_attack_positions):
        _require(all(reasons[reason] == sum(i >= benign_boundary for i in positions) for reason, positions in removed.items()),
                 "raw-removal attacker counts disagree with benign/attacker row order")
    _require(expansion["raw_attack_rows"] == raw_attack and expansion["retained_attack_rows"] == retained_attack and
             expansion["legacy_test_attack_rows"] == old_eligible and expansion["eligible_test_attack_rows"] == new_eligible and
             expansion["promoted_attack_rows"] == len(added) and expansion["promoted_group_count"] == len(promoted) and
             expansion["excluded_linked_attack_rows"] == len(excluded) and expansion["excluded_linked_group_count"] == len(linked) and
             expansion["excluded_raw_attack_rows"] == raw_attack - retained_attack and
             reasons["cross_label_ambiguous"] + reasons["same_label_duplicate"] == raw_attack - retained_attack and
             reasons["linked_benign_reference"] == len(excluded) and expansion["no_expansion"] == (not added) and
             a.audit["ignored_development_attack"] == len(added) + len(excluded) and
             b.audit["ignored_development_attack"] == len(excluded), "inconsistent expansion count/reason audit")
    for key, before in old_cells.items():
        after = new_cells[key]
        _require(all(before[k] == after[k] for k in DESIGN_FIELDS), "condition metadata changed")
        if before["attack_count"] == 0 or not added:
            # Benign-only insufficiency messages include the available attack
            # count; its text may change while benign capacity stays identical.
            _require((bool(before["reason"]) == bool(after["reason"])) and (("array" in before) == ("array" in after)) and
                     (bool(added) or before["reason"] == after["reason"]), "unchanged window capacity differs")
            if "array" in before:
                _require(np.array_equal(old_arrays[before["array"]], new_arrays[after["array"]]), "unchanged window membership/order differs")
    return {"seed": seed, "raw_attack_rows": raw_attack, "retained_attack_rows": retained_attack,
            "legacy_attack_test_rows": old_eligible, "full_attack_test_rows": new_eligible,
            "promoted_attack_rows": len(added), "promoted_group_count": len(promoted),
            "linked_development_attack_rows": len(excluded), "linked_group_count": len(linked),
            "deduplicated_attack_rows": reasons["same_label_duplicate"], "ambiguous_attack_rows": reasons["cross_label_ambiguous"],
            "excluded_total_attack_rows": raw_attack - new_eligible, "no_expansion": not added,
            **{f"unchanged_{name}_rows": len(old_arrays[name]) for name in BENIGN_PARTS}}


# The runner drops all partial window scores on these explicit numerical
# failures. It records the exact offending window ID and exception message in
# availability (rather than a second diagnostic file for each window).
WINDOW_FAILURES = frozenset({
    "scoring embeddings must be a nonempty-feature matrix",
    "scoring embeddings have the wrong feature dimension",
    "scoring embeddings contain non-finite values",
    "non-finite raw RDR scores", "non-finite standardized RDR scores",
    "non-finite standardized scores", "paper standardization multipliers must be finite and positive",
    "non-finite LOTTERY statistic", "statistic needs finite, nonnegative RDR weights with positive mass",
    "non-finite pooled permutation statistic", "non-finite evaluation window statistic",
})


def _declared_cell_failure(cell, diagnostic, size, method, decision, *, paper):
    """Mirror the runner's diagnostic failure precedence, not the scoring calculation."""
    reason = cell["reason"] or diagnostic.get("reason")
    if reason:
        return reason
    weight = diagnostic.get("methods", {}).get(method)
    _require(isinstance(weight, dict), f"missing recorded weight diagnostics for {method}")
    if paper:
        weight = weight.get(str(size))
        _require(isinstance(weight, dict), f"missing recorded weight diagnostics for {method} Q{size}")
    if weight.get("reason"):
        return weight["reason"]
    if decision == FIXED:
        item = diagnostic.get("fixed_calibration", {}).get(str(size))
        _require(isinstance(item, dict), f"missing fixed calibration diagnostics for Q{size}")
        if item.get("reason"):
            return item["reason"]
        detail = item.get("methods", {}).get(method)
        _require(isinstance(detail, dict) and (detail.get("reason") or "threshold" in detail),
                 f"missing fixed threshold or failure diagnostics for {method} Q{size}")
        return detail.get("reason")
    return None


def _verify_cell_support(rate, expected_reason, test_draws):
    """Check support against pre-window diagnostics or explicit per-window errors."""
    reason = rate["reason"]
    if expected_reason:
        _require(not rate["supported"] and reason == expected_reason, "cell support/reason differs from recorded detector diagnostics")
    elif rate["supported"]:
        _require(not reason, "supported cell includes a failure reason")
    else:
        match = re.fullmatch(r"Window (0|[1-9][0-9]*): (.+)", reason)
        _require(match is not None and int(match[1]) < test_draws and match[2] in WINDOW_FAILURES,
                 "feasible cell marked unsupported without a recognized diagnostic or window failure")


def _read_run_rates(run, lock, plans, no_gain_seeds):
    config = lock["settings"]
    protocol = config["protocol"]
    designs = {key: item for _, _, cells, _ in plans.values() for key, item in cells.items()}
    availability = [_availability(row) for row in _csv(run / "availability.csv")]
    raw_rates = _csv(run / "per_seed.csv")
    rates = [_rate(row) for row in raw_rates]
    _require(availability == [_availability(row) for row in raw_rates], "availability and rates differ")
    for raw, rate in zip(raw_rates, rates):
        passed = passes_target(rate["tpr"], rate["fpr"])
        _require(raw["passed_target"] == ("" if passed is None else str(passed)), "incorrect joint target")
    expected = {(*key, method, decision) for key in designs for method in config["methods"] for decision in config["decisions"]}
    by_key = {_key(row): row for row in rates}
    _require(set(by_key) == expected and len(by_key) == len(rates), "missing/duplicate method decision cells")
    papers = {m["name"]: m["paper"] for m in lock["methods"]}
    for key, rate in by_key.items():
        cell = designs[key[:3]]
        split, _, _, diagnostic = plans[key[0]]
        _require(rate["protocol"] == protocol and all(rate[k] == cell[k] for k in DESIGN_FIELDS), "rate metadata differs")
        if cell["reason"]:
            _require(not rate["supported"] and rate["reason"] == cell["reason"], "unsupported composition/capacity lost")
        if key[3] in ("paper-lottery-precision", "paper-lottery-sensitivity") and len(split.calibration) <= key[1]:
            _require(not rate["supported"], "paper uncertainty weighting exceeds calibration capacity")
        if key[4] == FIXED and len(split.holdout) < key[1]:
            _require(not rate["supported"], "fixed threshold exceeds holdout capacity")
        if key[4] == POOLED and not len(split.holdout):
            _require(not rate["supported"], "pooled decision lacks holdout rows")
        reason = _declared_cell_failure(cell, diagnostic, key[1], key[3], key[4], paper=papers[key[3]])
        _verify_cell_support(rate, reason, config["test_draws"])
        _require(rate["draws"] == (config["test_draws"] if rate["supported"] else 0), "score denominator differs from declared draws")
    observed = defaultdict(set)
    rejects = Counter()
    unchanged_scores = {}
    with (run / "scores.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (int(row["seed"]), int(row["window_size"]), row["condition"], row["method"], row["decision"])
            _require(key in by_key and by_key[key]["supported"] and row["protocol"] == protocol, "score outside supported design")
            rate = by_key[key]
            for name, converter in (("requested_fraction", float), ("attack_count", int), ("actual_fraction", float)):
                _require((converter(row[name]) if row[name] else None) == rate[name], "score composition differs")
            ordinal = int(row["window_id"])
            _require(0 <= ordinal < config["test_draws"] and ordinal not in observed[key], "invalid or duplicate window score")
            observed[key].add(ordinal)
            statistic = float(row["statistic"])
            p = float(row["p_value"]) if row["p_value"] else None
            threshold = float(row["threshold"]) if row["threshold"] else None
            rank = int(row["threshold_rank"]) if row["threshold_rank"] else None
            _require(math.isfinite(statistic) and (threshold is None or math.isfinite(threshold)) and
                     row["reject"] in ("True", "False"), "invalid numeric score or decision")
            rejected = row["reject"] == "True"
            if key[4] == POOLED:
                n = config["permutations"] + 1
                _require(p is not None and 1 / n <= p <= 1 and math.isclose(p*n, round(p*n), abs_tol=ATOL), "invalid permutation p-value")
                if papers[key[3]]:
                    _require(threshold is not None and rank == math.ceil((1-config["alpha"])*n) and
                             rejected == (statistic > threshold), "invalid paper pooled decision")
                else:
                    _require(threshold is None and rank is None and rejected == (p < config["alpha"]), "invalid official pooled decision")
            else:
                frozen = plans[key[0]][3]["fixed_calibration"][str(key[1])]["methods"][key[3]]["threshold"]
                _require(p is None and rank is None and threshold == frozen and
                         rejected == (statistic > threshold), "invalid frozen threshold decision")
            rejects[key] += rejected
            # For no-gain seeds even attack windows must be identical.
            if not rate["attack_count"] or key[0] in no_gain_seeds:
                unchanged_scores[(*key, ordinal)] = [statistic, p, threshold, rank, rejected]
    for key, rate in by_key.items():
        _require(len(observed[key]) == rate["draws"] and rejects[key] == rate["rejects"], "per-window outcomes disagree with recorded rates")
        benign = by_key[(key[0], key[1], "0", key[3], key[4])]
        fpr = benign["rejects"] / benign["draws"] if benign["draws"] else None
        _require(rate["fpr"] == fpr, "incorrect FPR denominator")
    return by_key, unchanged_scores


def _capacity(row, plan):
    split, _, cells, _ = plan
    cell = cells[_key(row, KEY_FIELDS[:3])]
    count, size = cell["attack_count"], row["window_size"]
    return {"composition_reason": cell["reason"],
            "benign_capacity": None if count is None else size-count <= len(split.benign_test),
            "attacker_capacity": None if count is None else count <= len(split.attack_test),
            "weight_capacity": row["method"] not in ("paper-lottery-precision", "paper-lottery-sensitivity") or len(split.calibration) > size,
            "holdout_capacity": len(split.holdout) >= size if row["decision"] == FIXED else len(split.holdout) > 0}


def _comparisons(old, new, old_plans, new_plans):
    records = []
    for key, before in old.items():
        after = new[key]
        status = ("mutually_supported" if before["supported"] and after["supported"] else
                  "newly_supported" if after["supported"] else "lost_support" if before["supported"] else "still_unavailable")
        record = {name: before[name] for name in (*KEY_FIELDS, "requested_fraction", "attack_count", "actual_fraction")}
        record["support_status"] = status
        for prefix, rate, plans in (("legacy", before, old_plans), ("full", after, new_plans)):
            for k, v in {**_capacity(rate, plans[key[0]]), **{f: rate[f] for f in ("supported", "reason", "draws", "rejects", "fpr", "tpr")}}.items():
                record[f"{prefix}_{k}"] = v
            fpr_rate = (old if prefix == "legacy" else new)[(key[0], key[1], "0", key[3], key[4])]
            record[f"{prefix}_fpr_draws"] = fpr_rate["draws"]
            record[f"{prefix}_fpr_rejects"] = fpr_rate["rejects"]
            record[f"{prefix}_passed"] = passes_target(rate["tpr"], rate["fpr"])
        for metric in ("tpr", "fpr"):
            record[f"delta_{metric}"] = (after[metric] - before[metric] if status == "mutually_supported" and
                                         after[metric] is not None and before[metric] is not None else None)
        records.append(record)
    return records


def _aggregate(records):
    groups = defaultdict(list)
    fields = KEY_FIELDS[1:]
    for row in records:
        groups[_key(row, fields)].append(row)
    summary = []
    for key, rows in groups.items():
        for status in ("mutually_supported", "newly_supported", "still_unavailable", "lost_support"):
            subset = [r for r in rows if r["support_status"] == status]
            if not subset:
                continue
            entry = dict(zip(fields, key))
            entry.update(support_status=status, seeds=",".join(str(r["seed"]) for r in subset), seed_count=len(subset),
                         attack_count=rows[0]["attack_count"], actual_fraction=rows[0]["actual_fraction"])
            for prefix in ("legacy", "full"):
                relevant = [r for r in subset if r[f"{prefix}_supported"]]
                entry[f"{prefix}_draws"] = sum(r[f"{prefix}_draws"] for r in relevant)
                entry[f"{prefix}_rejects"] = sum(r[f"{prefix}_rejects"] for r in relevant)
                entry[f"{prefix}_fpr_draws"] = sum(r[f"{prefix}_fpr_draws"] for r in relevant)
                entry[f"{prefix}_fpr_rejects"] = sum(r[f"{prefix}_fpr_rejects"] for r in relevant)
                comparable = [r for r in relevant if r[f"{prefix}_tpr"] is not None and r[f"{prefix}_fpr"] is not None]
                entry[f"{prefix}_comparable_seeds"] = len(comparable)
                entry[f"{prefix}_passing_seeds"] = sum(r[f"{prefix}_passed"] for r in comparable)
                entry[f"{prefix}_reasons"] = "; ".join(f"seed {r['seed']}: {r[f'{prefix}_reason']}" for r in subset if not r[f"{prefix}_supported"])
            for metric in ("tpr", "fpr"):
                for prefix in ("legacy", "full", "delta"):
                    values = [r[f"{prefix}_{metric}"] for r in subset if r[f"{prefix}_{metric}"] is not None and
                              (prefix == "delta" or r[f"{prefix}_supported"])]
                    entry[f"{prefix}_mean_{metric}"] = mean(values) if values else None
                    entry[f"{prefix}_sd_{metric}"] = stdev(values) if len(values) > 1 else None
                    entry[f"{prefix}_{metric}_seeds"] = len(values)
            summary.append(entry)
    return summary


def _plot(summary, output, settings):
    from matplotlib.figure import Figure
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.ticker import FuncFormatter, PercentFormatter

    rows = [(size, condition) for size in settings["sizes"] for condition in
            [*(f"{f:.15g}" for f in settings["fractions"]), *(["minimum-one"] if settings["minimum_one"] else [])]]
    columns = [(method, decision) for decision in settings["decisions"] for method in settings["methods"]]
    short = lambda method: method.replace("official-lott-", "O:").replace("weighted-", "").replace("paper-lottery-", "P:")
    labels = [short(method) + (" (fixed)" if decision == FIXED else " (pooled)") for method, decision in columns]
    figure = Figure(figsize=(max(9, len(columns)*0.8), max(5, len(rows)*0.29)), layout="constrained")
    axes = figure.subplots()
    values = np.full((len(rows), len(columns)), np.nan)
    for r, (size, condition) in enumerate(rows):
        for c, (method, decision) in enumerate(columns):
            items = [x for x in summary if (x["window_size"], x["condition"], x["method"], x["decision"]) == (size, condition, method, decision)]
            counts = {x["support_status"]: x["seed_count"] for x in items}
            values[r, c] = (1 if counts.get("newly_supported") else 2 if counts.get("mutually_supported") else 3 if counts.get("lost_support") else 0)
            axes.text(c, r, f"{counts.get('mutually_supported', 0)}+{counts.get('newly_supported', 0)}", ha="center", va="center", fontsize=6)
    cmap = ListedColormap(["#e6e6e6", "#8fd2b0", "#86b7db", "#e6a3a3"])
    axes.imshow(values, cmap=cmap, norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5], cmap.N), aspect="auto")
    axes.set_xticks(range(len(columns)), labels, rotation=55, ha="right", fontsize=8)
    axes.set_yticks(range(len(rows)), [f"Q{size} / {condition}" for size,condition in rows], fontsize=7)
    axes.set_title("Seed coverage: mutually supported + newly supported (grey = unavailable)")
    figure.savefig(output / "coverage.png", dpi=150)

    figure = Figure(figsize=(10, max(4, 3.5*len(settings["decisions"]))), layout="constrained")
    axes = figure.subplots(len(settings["decisions"]), 1, squeeze=False).ravel()
    for ax, decision in zip(axes, settings["decisions"]):
        for method in settings["methods"]:
            by_size = {r["window_size"]: r for r in summary if r["condition"] == "0" and r["decision"] == decision and
                       r["method"] == method and r["support_status"] == "mutually_supported"}
            sizes = settings["sizes"]
            means = [by_size.get(size, {}).get("full_mean_fpr") for size in sizes]
            if not any(value is not None for value in means):
                continue
            # A gap represents no common supported benign outcome; missing
            # observations must not look like measured FPR = 0.
            ax.plot(sizes, [np.nan if m is None else m for m in means], marker="o", label=short(method))
        ax.axhline(.05, linestyle=":", color="black", label="5% target")
        if max(settings["sizes"]) / min(settings["sizes"]) >= 8:
            ax.set_xscale("log")
        ax.set_xticks(settings["sizes"], [str(size) for size in settings["sizes"]])
        ax.set_xlabel("Queries per window")
        ax.set_ylabel("Mean measured FPR")
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.set_title(decision)
        ax.legend(ncol=3, fontsize=7, loc="best")
        ax.grid(axis="y", alpha=.25)
    figure.suptitle("Verified unchanged benign FPR (same means for both protocols)")
    figure.savefig(output / "unchanged_fpr.png", dpi=150)

    attack_rows = [(size, condition) for size, condition in rows if condition != "0"]
    if not attack_rows:
        return
    largest_delta = max((abs(row["delta_mean_tpr"]) for row in summary
                         if row["support_status"] == "mutually_supported" and row["condition"] != "0"
                         and row["delta_mean_tpr"] is not None), default=0.0)
    # Keep a symmetric, clearly marked range: +/-5 pp minimum, rounded up
    # to the next whole percentage point so every observed value is included.
    delta_limit = max(0.05, math.ceil(largest_delta * 100) / 100)
    figure = Figure(figsize=(max(10, len(columns)*0.82), max(6, len(attack_rows)*0.33)), layout="constrained")
    axes = figure.subplots(1, 2, squeeze=False)[0]
    for ax, status, metric, cmap, vmin, vmax, title in (
        (axes[0], "mutually_supported", "delta_mean_tpr", "RdBu", -delta_limit, delta_limit, "TPR change (common seeds, full - legacy)"),
        (axes[1], "newly_supported", "full_mean_tpr", "YlGnBu", 0, 1, "TPR on newly supported seeds (no baseline)"),
    ):
        matrix = np.full((len(attack_rows), len(columns)), np.nan)
        for row in summary:
            if row["support_status"] != status or row[metric] is None or row["condition"] == "0":
                continue
            r = attack_rows.index((row["window_size"], row["condition"]))
            c = columns.index((row["method"], row["decision"]))
            matrix[r,c] = row[metric]
        image = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_facecolor("#dddddd")
        ax.set_xticks(range(len(columns)), labels, rotation=65, ha="right", fontsize=7)
        ax.set_yticks(range(len(attack_rows)), [f"Q{s} / {c}" for s,c in attack_rows], fontsize=7)
        ax.set_title(title, fontsize=10)
        if status == "mutually_supported":
            figure.colorbar(image, ax=ax, shrink=.7, ticks=np.linspace(vmin, vmax, 5),
                            format=FuncFormatter(lambda value, _: f"{value * 100:+.1f}"),
                            label="TPR change (percentage points)")
        else:
            figure.colorbar(image, ax=ax, shrink=.7, format=PercentFormatter(xmax=1, decimals=0),
                            label="Mean TPR")
    figure.savefig(output / "tpr_comparison.png", dpi=160)


def compare_runs(control, follow_up, *, output=None):
    """Refuse comparison unless memberships, identities and benign results verify."""
    control, follow_up = Path(control).resolve(), Path(follow_up).resolve()
    output = Path(output).resolve() if output is not None else follow_up / "comparison"
    if output.exists():
        raise FileExistsError(output)
    control, follow_up, output = _validate_destinations(control, follow_up, output)
    a, b = _json(control / "lock.json"), _json(follow_up / "lock.json")
    _verify_lock(a, b)
    configs = [Experiment(**{k: tuple(v) if isinstance(v, list) else v for k, v in lock["settings"].items()}) for lock in (a,b)]
    seeds = configs[0].seeds
    plans = [{seed: _plan(run, seed, config, preflight) for seed in seeds}
             for run, config in zip((control, follow_up), configs)
             for preflight in [_json(run / "preflight.json")]]
    old_plans, new_plans = plans
    pools = [_verify_expansion(seed, old_plans[seed], new_plans[seed]) for seed in seeds]
    no_gain_seeds = {p["seed"] for p in pools if p["no_expansion"]}
    old, old_scores = _read_run_rates(control, a, old_plans, no_gain_seeds)
    new, new_scores = _read_run_rates(follow_up, b, new_plans, no_gain_seeds)
    # Benign score keysets are identical, regardless of support/capacity on attack windows.
    old_benign = {k:v for k,v in old_scores.items() if k[2] == "0"}
    new_benign = {k:v for k,v in new_scores.items() if k[2] == "0"}
    _require(_numeric_equal(old_benign, new_benign), "benign-only scores/thresholds/p-values/decisions differ")
    _require(_numeric_equal(old_scores, new_scores), "no-gain score or decision results differ")
    for key in old:
        _require(old[key]["fpr"] == new[key]["fpr"], "measured benign FPR differs")
        if key[2] == "0":
            _require(old[key]["supported"] == new[key]["supported"] and old[key]["draws"] == new[key]["draws"], "benign support differs")
    records = _comparisons(old, new, old_plans, new_plans)
    summary = _aggregate(records)
    rates = [*_csv(control / "per_seed.csv"), *_csv(follow_up / "per_seed.csv")]
    cells, minima = summarize_rates(rates, seeds)
    # Endpoint on the common support only, separately from each protocol's
    # actual evaluated grid (which includes newly supported conditions).
    common = {_key(r) for r in records if r["support_status"] == "mutually_supported"}
    common_rates = []
    for row in rates:
        key = _key(_rate(row))
        if key not in common:
            row = {**row, "draws": "0", "rejects": "0", "supported": "False", "tpr": "", "fpr": "", "reason": "not mutually supported"}
        common_rates.append(row)
    _, common_minima = summarize_rates(common_rates, seeds)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "pool_counts.csv", pools)
    write_csv(output / "per_seed_comparison.csv", records)
    write_csv(output / "coverage_and_rates.csv", summary)
    write_csv(output / "protocol_cells.csv", cells)
    write_csv(output / "minimum_windows.csv", minima)
    write_csv(output / "minimum_common_windows.csv", common_minima)
    write_csv(output / "newly_supported.csv", [r for r in records if r["support_status"] == "newly_supported"], fields=tuple(records[0]))
    write_json(output / "verification.json", {
        "controlled": True, "legacy_control": str(control), "follow_up": str(follow_up),
        "control_lock_sha256": sha256((control / "lock.json").read_bytes()).hexdigest(),
        "follow_up_lock_sha256": sha256((follow_up / "lock.json").read_bytes()).hexdigest(),
        "inputs": b["inputs"], "settings": b["settings"], "rtol": RTOL, "atol": ATOL,
        "exact_benign_windows": True, "exact_benign_decisions": True,
        "benign_score_records_verified": len(old_benign), "runtime_seconds": {
            "legacy": _json(control / "timing.json")["total_seconds"], "full": _json(follow_up / "timing.json")["total_seconds"]},
    })
    _plot(summary, output, a["settings"])
    counts = Counter(r["support_status"] for r in records)
    lines = ["# LOTTERY full-pool attacker evaluation — verified comparison", "",
             f"Control: `{EXPANDED_PROTOCOL}`; follow-up: `{FULL_ATTACKER_PROTOCOL}`.", "",
             "Input, encoder, ordered row and aligned embedding identities; settings, numerical runtime, core scoring source hashes, random streams, ordered benign partitions and benign-only window memberships have been verified. Reference diagnostics and benign scores agree within relative and absolute tolerance 1e-10; benign decisions and FPR agree exactly. Runtime/timing is not required to be equal.", "",
             "Attack-containing windows are newly sampled from the expanded eligible pool (unchanged if no group promotes). This is a descriptive pool-expansion study on development-exposed traffic, not a paired mixed-window contrast or matched MMD benchmark. Finite windows reuse observations across draws; results cannot establish independent users/campaigns, independent source-population or unseen-attack-family generalization, or streaming error control.", "",
             "## Eligibility", ""]
    lines += _md_table(("Seed", "Raw", "Retained", "Legacy test", "Promoted rows", "Promoted groups", "Full test", "Linked excluded", "Duplicate", "Ambiguous", "Benign test", "Calibration"),
                       [tuple(p[k] for k in ("seed", "raw_attack_rows", "retained_attack_rows", "legacy_attack_test_rows", "promoted_attack_rows", "promoted_group_count", "full_attack_test_rows", "linked_development_attack_rows", "deduplicated_attack_rows", "ambiguous_attack_rows", "unchanged_benign_test_rows", "unchanged_calibration_rows")) for p in pools])
    lines += ["", "Only intact attacker-only eligible development groups move. Mixed groups are excluded to preserve source-group isolation. The audit retains group identities and raw exclusion reasons. A zero-gain seed is legitimate.", "", "## Coverage", ""]
    lines += _md_table(("Cell category", "Seed-method-decision-condition cells"), [(s, counts[s]) for s in ("mutually_supported", "newly_supported", "still_unavailable", "lost_support")])
    lines += ["", "Capacity is assessed separately for exact composition, benign and attacker test rows, calibration weights and reference holdout. Paper-aligned precision/sensitivity requires calibration size strictly greater than window size; paper equal weighting does not. Missing baseline rates are unavailable, not zero. In comparable cells, FPR is unchanged and TPR differences use only the same supported seeds.", "",
              "## Newly supported compositions", ""]
    newly = defaultdict(list)
    for r in records:
        if r["support_status"] == "newly_supported":
            newly[(r["window_size"], r["condition"], r["attack_count"])].append(r)
    lines += _md_table(("Window", "Condition", "Attackers", "Newly supported cells", "Methods", "Decisions"),
                       [(s,c,n,len(rs),len({r['method'] for r in rs}),len({r['decision'] for r in rs})) for (s,c,n),rs in newly.items()])
    lines += ["", "## Outcomes by method and decision", "",
              "Pass counts below are counted only where both attack TPR and measured benign FPR exist for that seed. The comparable cells for before/after share the same seeds.", ""]
    method_rows = []
    for method in a["settings"]["methods"]:
        for decision in a["settings"]["decisions"]:
            items = [r for r in records if r["method"] == method and r["decision"] == decision and r["attack_count"]]
            mutual = [r for r in items if r["support_status"] == "mutually_supported" and r["legacy_fpr"] is not None and r["full_fpr"] is not None]
            gained = [r for r in items if r["support_status"] == "newly_supported" and r["full_fpr"] is not None]
            method_rows.append((method, decision, len(mutual), sum(r["legacy_passed"] for r in mutual),
                                sum(r["full_passed"] for r in mutual), len(gained), sum(r["full_passed"] for r in gained)))
    lines += _md_table(("Method", "Decision", "Common comparable cells", "Legacy passes", "Full passes", "New comparable cells", "New passes"), method_rows)
    lines += ["", "## Minimum effective evaluated windows (all seeds)", "",
              "The criterion is TPR ≥90% and FPR ≤5% in every declared seed at the same evaluated size. 'Not reached' means comparable cells exist but no evaluated size passes; 'unavailable' means no comparable evaluated size. All seeds and per-seed endpoints are in the CSVs; common-grid endpoints exclude newly supported cells.", ""]
    lines += _md_table(("Protocol", "Method", "Decision", "Condition", "Status", "Queries"),
                       [(r['protocol'],r['method'],r['decision'],r['condition'],r['status'],r['minimum_window_size'] or '—') for r in minima if r['seed'] == 'all'])
    lines += ["", "## Detailed evidence", "", "Means and sample standard deviations are descriptive across available/comparable seeds; SD is missing for one seed. TPR/FPR and their denominators, actual counts, unsupported reasons, passing-seed counts and common-seed deltas are preserved in the linked CSVs.", ""]
    for name in ("pool_counts.csv", "per_seed_comparison.csv", "coverage_and_rates.csv", "protocol_cells.csv", "minimum_windows.csv", "minimum_common_windows.csv", "newly_supported.csv", "coverage.png", "tpr_comparison.png", "unchanged_fpr.png", "verification.json"):
        if (output / name).exists():
            lines.append(f"- [{name}]({name})")
    lines += [f"- [Legacy control lock]({_relative_link(output, control / 'lock.json')})",
              f"- [Follow-up lock]({_relative_link(output, follow_up / 'lock.json')})", ""]
    for label, path in (("Legacy per-run report", control / "report/REPORT.md"), ("Full-pool per-run report", follow_up / "report/REPORT.md")):
        if path.exists():
            lines.append(f"- [{label}]({_relative_link(output, path)})")
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    return output


def load_verified_aligned_bank(rows, bank_directory):
    """Load row-aligned immutable features after checking both stored identities."""
    bank = Path(bank_directory)
    identity = _json(bank / "identity.json")
    embeddings = np.load(bank / "aligned.npy", allow_pickle=False)
    _require(identity.get("dataset_rows_sha256") == row_fingerprint(rows), "aligned bank row identity differs")
    _require(identity.get("aligned_embedding_sha256") == digest_array(embeddings), "aligned bank embedding identity differs")
    _require(embeddings.ndim == 2 and len(embeddings) == len(rows) and np.isfinite(embeddings).all(), "invalid aligned bank")
    if identity.get("embedding_source") == "frozen-encoder":
        _require(identity.get("embedding_sha256") == sha256(embeddings.tobytes()).hexdigest(), "raw byte embedding identity differs")
        encoder = identity["encoder"]
        revision = encoder.get("revision")
        _require(encoder.get("normalize") is True and encoder.get("prefix") == "" and
                 (encoder.get("local_files_sha256") == COMPARATOR_BGE_SHA256 or
                  (encoder.get("model") == BGE_MODEL and isinstance(revision, str) and len(revision) == 40 and
                   all(c in "0123456789abcdef" for c in revision))), "invalid frozen BGE encoder identity")
        _verify_bge_matrix(embeddings, len(rows))
    embeddings.flags.writeable = False
    return embeddings, identity


def main():
    # Use the same verified immutable feature bank for both runs if an authentic
    # historical control cannot be verified. Never overwrite the historical run.
    if len(sys.argv) > 1 and sys.argv[1] == "fresh-pair":
        import torch

        parser = argparse.ArgumentParser(description="Generate a fresh expanded control and full-pool follow-up on one verified aligned bank")
        for name in ("benign", "attack", "embedding-bank", "control", "follow-up", "output"):
            parser.add_argument(f"--{name}", type=Path, required=True)
        parser.add_argument("--threads", type=int, default=4)
        parser.add_argument("--workers", type=int, default=1)
        options = parser.parse_args(sys.argv[2:])
        if min(options.threads, options.workers) < 1:
            parser.error("threads and workers must be positive")
        try:
            _validate_destinations(options.control, options.follow_up, options.output, fresh_pair=True)
        except ValueError as exc:
            parser.error(str(exc))
        torch.set_num_threads(options.threads)
        rows = load_rows(options.benign, options.attack)
        embeddings, identity = load_verified_aligned_bank(rows, options.embedding_bank)
        config = Experiment(protocol=EXPANDED_PROTOCOL, sizes=EXPANDED_SIZES, fractions=EXPANDED_FRACTIONS, minimum_one=True)
        run_experiment(rows, embeddings, identity, config, options.control, workers=options.workers)
        generate_report(options.control, comparison_notes=("Fresh legacy expanded control using the same verified aligned embedding bank as full-pool follow-up.",))
        run_experiment(rows, embeddings, identity, replace(config, protocol=FULL_ATTACKER_PROTOCOL), options.follow_up, workers=options.workers)
        print(compare_runs(options.control, options.follow_up, output=options.output))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("control", type=Path)
        parser.add_argument("follow_up", type=Path)
        parser.add_argument("--output", type=Path)
        options = parser.parse_args()
        print(compare_runs(options.control, options.follow_up, output=options.output))


if __name__ == "__main__":
    main()
