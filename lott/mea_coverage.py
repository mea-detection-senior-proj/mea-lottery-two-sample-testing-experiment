"""Measure actual unique attacker participation without altering the experiment.

The unit of coverage is a retained row position, not a source ID or a score.
Shared windows are counted once regardless of their method/decision multiplicity.
"""

from __future__ import annotations

from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np

from .mea import digest_array, write_csv, write_json
from .mea_data import Split, window_conditions


def _require(condition, message):
    if not condition:
        raise ValueError(f"Invalid attacker coverage evidence: {message}")


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _key(row):
    return int(row["seed"]), int(row["window_size"]), row["condition"]


def _eligible(array, name):
    _require(array.ndim == 1 and array.dtype.kind in "iu" and (array >= 0).all()
             and len(np.unique(array)) == len(array), f"invalid {name} membership")
    return array


def _fraction(count, denominator):
    return None if count is None or not denominator else count / denominator


def _coverage_fields(eligible, planned, evaluated, planned_windows, evaluated_windows):
    denominator = len(eligible)
    return {
        "eligible_attack_rows": denominator,
        "planned_windows": planned_windows,
        "evaluated_windows": evaluated_windows,
        "planned_unique_attack_rows": None if planned is None else len(planned),
        "evaluated_unique_attack_rows": None if evaluated is None else len(evaluated),
        "planned_fraction": _fraction(None if planned is None else len(planned), denominator),
        "evaluated_fraction": _fraction(None if evaluated is None else len(evaluated), denominator),
    }


def measure_coverage(run_directory):
    """Recompute coverage from immutable saved membership, design and actual score evidence.

    This reader supports both current unrestricted and historical isolated runs;
    it never writes to the run. It checks local membership/design/score consistency
    but does not replace protocol-specific canonical plan or numerical verification.
    In the runner, failed method/decisions omit their scores entirely. A window
    counts as evaluated if at least one supported method/decision has a saved score,
    including when only a subset of planned windows has scoring evidence.
    """
    run = Path(run_directory)
    settings = _json(run / "lock.json")["settings"]
    protocol = settings["protocol"]
    seeds = tuple(settings["seeds"])
    methods = tuple(settings["methods"])
    decisions = tuple(settings["decisions"])
    draws = settings["test_draws"]
    designs = {}
    memberships = {}
    for seed in seeds:
        directory = run / f"seed_{seed}"
        design = _json(directory / "window_design.json")
        with np.load(directory / "membership.npz", allow_pickle=False) as bank:
            attacks = _eligible(bank["attack_test"], "attack_test")
            benign = _eligible(bank["benign_test"], "benign_test")
            _require(not np.intersect1d(attacks, benign).size, "test purposes overlap")
            memberships[seed] = attacks
            audit = _json(directory / "split_audit.json")
            _require(audit["rows"]["attack_test"] == len(attacks)
                     and audit["rows"]["benign_test"] == len(benign), "membership differs from audit")
            test = np.r_[attacks, benign]
            empty = np.empty(0, dtype=np.int64)
            split = Split(empty, empty, empty, benign, attacks, audit)
            expected_design = [cell for size in settings["sizes"] for cell in window_conditions(
                split, size, settings["fractions"], minimum_one=settings["minimum_one"])]
            _require(len(design) == len(expected_design), f"incomplete window design for seed {seed}")
            for cell, expected_cell in zip(design, expected_design):
                key = _key(cell)
                _require(key[0] == seed and key not in designs and key[1:] == (expected_cell.size, expected_cell.condition)
                         and all(cell[field] == getattr(expected_cell, field) for field in
                                 ("requested_fraction", "attack_count", "actual_fraction", "reason")),
                         f"unexpected or duplicate window design {key}")
                windows = None
                attack_mask = None
                if cell.get("array") is not None:
                    windows = bank[cell["array"]]
                    _require(not cell.get("reason") and cell["attack_count"] is not None
                             and windows.dtype.kind in "iu" and windows.shape == (draws, key[1])
                             and digest_array(windows) == cell.get("sha256"), f"invalid window array {key}")
                    _require(np.isin(windows, test).all(), f"ineligible row in window {key}")
                    _require(not (np.diff(np.sort(windows, axis=1), axis=1) == 0).any(),
                             f"repeated position in window {key}")
                    attack_mask = np.isin(windows, attacks)
                    _require((attack_mask.sum(axis=1) == cell["attack_count"]).all(),
                             f"wrong composition in window {key}")
                else:
                    _require(bool(cell.get("reason")) and "sha256" not in cell,
                             f"missing window without reason {key}")
                designs[key] = (cell, windows, attack_mask)

    # Availability is method-specific; it is not evidence that a score exists.
    # Verify the grid explicitly and then count only ordinals with score records.
    availability = {}
    with (run / "availability.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            cell_key = _key(row)
            key = (*cell_key, row["method"], row["decision"])
            _require(cell_key in designs and key not in availability and row["protocol"] == protocol
                     and key[3] in methods and key[4] in decisions and row["supported"] in ("True", "False"),
                     f"invalid or duplicate availability {key}")
            cell, windows, _ = designs[cell_key]
            supported = row["supported"] == "True"
            for field, converter in (("requested_fraction", float), ("attack_count", int), ("actual_fraction", float)):
                _require((converter(row[field]) if row[field] else None) == cell[field],
                         f"availability composition differs {key}")
            _require((not supported or windows is not None) and (supported or bool(row["reason"])),
                     f"invalid availability reason {key}")
            availability[key] = supported, row["reason"]
    expected = {(*key, method, decision) for key in designs for method in methods for decision in decisions}
    _require(set(availability) == expected, "incomplete availability grid")

    scored = defaultdict(set)
    score_ordinals = defaultdict(set)
    with (run / "scores.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            cell_key = _key(row)
            key = (*cell_key, row["method"], row["decision"])
            _require(key in availability and availability[key][0] and row["protocol"] == protocol,
                     f"score outside supported design {key}")
            cell, windows, _ = designs[cell_key]
            for field, converter in (("requested_fraction", float), ("attack_count", int), ("actual_fraction", float)):
                _require((converter(row[field]) if row[field] else None) == cell[field],
                         f"score composition differs {key}")
            ordinal = int(row["window_id"])
            _require(windows is not None and 0 <= ordinal < len(windows) and ordinal not in scored[key]
                     and math.isfinite(float(row["statistic"])) and row["reject"] in ("True", "False"),
                     f"invalid or duplicate score ordinal {key}/{ordinal}")
            scored[key].add(ordinal)
            score_ordinals[cell_key].add(ordinal)

    conditions = []
    planned_by_seed = defaultdict(set)
    evaluated_by_seed = defaultdict(set)
    seed_windows = defaultdict(lambda: [0, 0])
    seed_status = defaultdict(list)
    for key, (cell, windows, attack_mask) in designs.items():
        seed = key[0]
        # Unrepresentable positive compositions and duplicate minimum-one designs
        # are kept as unavailable rows instead of disappearing from the grid.
        if cell["condition"] == "0":
            continue
        ordinals = sorted(score_ordinals[key])
        if windows is None:
            status, planned, evaluated = "unavailable", None, None
        else:
            planned = set(map(int, np.unique(windows[attack_mask])))
            if ordinals:
                evaluated = set(map(int, np.unique(windows[ordinals][attack_mask[ordinals]])))
                status = "evaluated" if len(ordinals) == len(windows) else "partially_evaluated"
            else:
                evaluated = None
                status = "not_evaluated"
            planned_by_seed[seed].update(planned)
            evaluated_by_seed[seed].update(evaluated or ())
        planned_windows = 0 if windows is None else len(windows)
        evaluated_windows = len(ordinals)
        seed_windows[seed][0] += planned_windows
        seed_windows[seed][1] += evaluated_windows
        seed_status[seed].append(status)
        reasons = sorted({reason for k, (supported, reason) in availability.items()
                          if k[:3] == key and not supported})
        conditions.append({
            "protocol": protocol, "seed": seed, "window_size": key[1], "condition": key[2],
            "requested_fraction": cell["requested_fraction"], "attack_count": cell["attack_count"],
            "actual_fraction": cell["actual_fraction"], "status": status,
            "reason": cell.get("reason") or (("; ".join(reasons) or "no saved score evidence") if not ordinals else None),
            **_coverage_fields(memberships[seed], planned, evaluated, planned_windows, evaluated_windows),
        })

    summaries = []
    for seed in seeds:
        eligible = memberships[seed]
        planned, evaluated = planned_by_seed[seed], evaluated_by_seed[seed]
        np_, ne = seed_windows[seed]
        status = ("unavailable" if not np_ else "not_evaluated" if not ne else
                  "evaluated" if np_ == ne else "partially_evaluated")
        never_planned = sorted(set(map(int, eligible)) - planned)
        never_evaluated = sorted(set(map(int, eligible)) - evaluated)
        summaries.append({
            "protocol": protocol, "seed": seed, "status": status,
            "conditions": len(seed_status[seed]),
            "planned_conditions": sum(s != "unavailable" for s in seed_status[seed]),
            "evaluated_conditions": sum(s in ("evaluated", "partially_evaluated") for s in seed_status[seed]),
            **_coverage_fields(eligible, planned, evaluated, np_, ne),
            "never_planned_attack_rows": len(never_planned),
            "never_evaluated_attack_rows": len(never_evaluated),
            "never_planned_attack_positions": never_planned,
            "never_evaluated_attack_positions": never_evaluated,
        })
    return {"protocol": protocol, "conditions": conditions, "seeds": summaries}


def write_coverage(output, coverage):
    """Persist a computed coverage result to a caller-owned existing output directory."""
    output = Path(output)
    write_json(output / "attacker_coverage.json", coverage)
    write_csv(output / "attacker_coverage_by_condition.csv", coverage["conditions"],
              fields=("protocol", "seed", "window_size", "condition", "status"))
    # Explicit unused row identities remain in the JSON; count CSV is tabular.
    write_csv(output / "attacker_coverage_by_seed.csv", [
        {key: value for key, value in summary.items() if not key.endswith("_positions")}
        for summary in coverage["seeds"]
    ])
