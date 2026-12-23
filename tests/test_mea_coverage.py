"""Unique participation is measured from windows with saved score evidence."""
from dataclasses import replace
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from lott.mea import (Experiment, FULL_ATTACKER_PROTOCOL, UNRESTRICTED_ATTACKER_PROTOCOL,
                      cell_metadata, digest_array, run_experiment, write_csv, write_json)
from lott.mea_coverage import measure_coverage
from lott.mea_data import Split, draw_windows
from lott.mea_report import generate_report
from test_mea_full_pool import fixture


def _read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def known_run(run):
    """Small artifact-only fixture with overlapping windows and incomplete scoring."""
    seed = 1
    protocol = UNRESTRICTED_ATTACKER_PROTOCOL
    methods, decisions = ("a", "b"), ("fixed", "pooled")
    sizes, fractions, draws = (2, 4), (0, .25, .5, 1), 3
    write_json(run / "lock.json", {"settings": {
        "protocol": protocol, "seeds": [seed], "sizes": sizes, "fractions": fractions,
        "minimum_one": True, "test_draws": draws, "methods": methods, "decisions": decisions,
    }})
    seed_dir = run / "seed_1"
    seed_dir.mkdir()
    eligible, benign, empty = np.arange(10, 20), np.arange(4), np.empty(0, dtype=np.int64)
    audit = {"rows": {"attack_test": len(eligible), "benign_test": len(benign)}}
    write_json(seed_dir / "split_audit.json", audit)
    split = Split(empty, empty, empty, benign, eligible, audit)
    arrays = {"attack_test": eligible, "benign_test": benign}
    custom = {
        (2, "0.5"): [[0, 10], [1, 10], [2, 11]],
        (2, "1"): [[10, 11], [12, 13], [13, 14]],
        (4, "0.25"): [[0, 1, 2, 10], [0, 1, 2, 11], [0, 1, 2, 15]],
        (4, "0.5"): [[0, 1, 12, 15], [0, 1, 13, 16], [0, 1, 14, 16]],
        (4, "1"): [[10, 11, 12, 13], [13, 14, 15, 16], [10, 11, 15, 16]],
    }
    evidence = {
        (2, "0.5", "a", "fixed"): (0,),
        (2, "0.5", "b", "pooled"): (0, 1),  # shared window, repeated attacker
        (2, "1", "a", "fixed"): (0, 1),
        (2, "1", "b", "pooled"): (2,),
        (4, "0.5", "a", "fixed"): (),       # availability alone is not scoring proof
    }
    design, availability, scores = [], [], []
    for idx, cell in enumerate(cell for size in sizes for cell in draw_windows(
        split, seed, size, fractions, draws, minimum_one=True
    )):
        identity = cell_metadata(seed, cell)
        detail = {**identity, "reason": cell.reason}
        if cell.windows is not None:
            windows = np.asarray(custom.get((cell.size, cell.condition), cell.windows), dtype=np.int64)
            array = f"windows_{idx}"
            arrays[array] = windows
            detail.update(array=array, sha256=digest_array(windows))
        design.append(detail)
        for method in methods:
            for decision in decisions:
                key = cell.size, cell.condition, method, decision
                supported = key in evidence and cell.reason is None
                base = {**identity, "protocol": protocol, "method": method, "decision": decision}
                availability.append({**base, "supported": supported, "reason": None if supported else
                                     (cell.reason or "method failure")})
                scores.extend({**base, "window_id": ordinal, "statistic": .2, "reject": True}
                              for ordinal in evidence.get(key, ()))
    np.savez_compressed(seed_dir / "membership.npz", **arrays)
    write_json(seed_dir / "window_design.json", design)
    write_csv(run / "availability.csv", availability)
    write_csv(run / "scores.csv", scores)


class CoverageTests(unittest.TestCase):
    def test_known_membership_counts_and_incomplete_evidence(self):
        with TemporaryDirectory() as directory:
            run = Path(directory)
            known_run(run)
            coverage = measure_coverage(run)
            by_key = {(r["window_size"], r["condition"]): r for r in coverage["conditions"]}
            partial = by_key[2, "0.5"]
            self.assertEqual(partial["status"], "partially_evaluated")
            self.assertEqual(partial["planned_windows"], 3)
            self.assertEqual(partial["evaluated_windows"], 2)
            self.assertEqual(partial["planned_unique_attack_rows"], 2)
            self.assertEqual(partial["evaluated_unique_attack_rows"], 1)
            self.assertEqual(partial["planned_fraction"], .2)
            self.assertEqual(partial["evaluated_fraction"], .1)
            full = by_key[2, "1"]
            self.assertEqual(full["status"], "evaluated")
            self.assertEqual(full["evaluated_windows"], 3)
            self.assertEqual(full["evaluated_unique_attack_rows"], 5)
            self.assertEqual(full["evaluated_fraction"], .5)
            for key in ((2, "0.25"), (2, "minimum-one"), (4, "minimum-one")):
                self.assertEqual(by_key[key]["status"], "unavailable")
                self.assertIsNone(by_key[key]["planned_unique_attack_rows"])
                self.assertIsNone(by_key[key]["evaluated_fraction"])
            for key in ((4, "0.25"), (4, "0.5"), (4, "1")):
                detail = by_key[key]
                self.assertEqual(detail["status"], "not_evaluated")
                self.assertGreater(detail["planned_unique_attack_rows"], 0)
                self.assertIsNone(detail["evaluated_unique_attack_rows"])
                self.assertIsNone(detail["evaluated_fraction"])
            self.assertEqual(len(by_key), 8)
            seed = coverage["seeds"][0]
            self.assertEqual(seed["planned_unique_attack_rows"], 7)
            self.assertEqual(seed["evaluated_unique_attack_rows"], 5)  # not 1 + 5
            self.assertEqual(seed["evaluated_windows"], 5)
            self.assertEqual(seed["planned_windows"], 15)
            self.assertEqual(seed["eligible_attack_rows"], 10)
            self.assertEqual(seed["never_planned_attack_positions"], [17, 18, 19])
            self.assertEqual(seed["never_evaluated_attack_positions"], [15, 16, 17, 18, 19])

    def test_invalid_ordinals_unsupported_scores_and_incomplete_design_rejected(self):
        with TemporaryDirectory() as directory:
            run = Path(directory)
            known_run(run)
            path = run / "scores.csv"
            records = _read_csv(path)
            for invalid in ([{**records[0], "window_id": "3"}, *records[1:]],
                            [*records, records[0]], [{**records[0], "method": "b", "decision": "fixed"}, *records[1:]]):
                write_csv(path, invalid)
                with self.assertRaisesRegex(ValueError, "ordinal|supported design"):
                    measure_coverage(run)
            write_csv(path, records)
            path = run / "seed_1/window_design.json"
            design = json.loads(path.read_text(encoding="utf-8"))
            write_json(path, design[:-1])
            with self.assertRaisesRegex(ValueError, "incomplete window design"):
                measure_coverage(run)
            for cell in design:
                if "array" in cell:
                    cell["sha256"] = "tampered"
                    break
            write_json(path, design)
            with self.assertRaisesRegex(ValueError, "invalid window array"):
                measure_coverage(run)

    def test_bounded_actual_run_coverage_report_and_read_only_control(self):
        rows, features = fixture(linked=True)
        config = Experiment(protocol=UNRESTRICTED_ATTACKER_PROTOCOL, seeds=(1,), sizes=(5, 100),
                            fractions=(0, .01, .2, 1), minimum_one=True, test_draws=3,
                            permutations=19, calibration_draws=19, weight_resamples=3)
        original_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with TemporaryDirectory() as directory:
                root = Path(directory)
                old, new = root / "control", root / "unrestricted"
                run_experiment(rows, features, {"encoder": "fixture"}, replace(config, protocol=FULL_ATTACKER_PROTOCOL), old)
                run_experiment(rows, features, {"encoder": "fixture"}, config, new)
                old_files = {p.relative_to(old): p.stat().st_size for p in old.rglob("*") if p.is_file()}
                baseline = measure_coverage(old)
                self.assertEqual(old_files, {p.relative_to(old): p.stat().st_size for p in old.rglob("*") if p.is_file()})
                self.assertFalse((old / "report/attacker_coverage.json").exists())
                coverage = measure_coverage(new)
                self.assertEqual(coverage, json.loads((new / "report/attacker_coverage.json").read_text(encoding="utf-8")))
                self.assertEqual(coverage["seeds"][0]["eligible_attack_rows"], 360)
                self.assertLess(baseline["seeds"][0]["eligible_attack_rows"], 360)
                self.assertTrue((new / "report/attacker_coverage_by_condition.csv").is_file())
                self.assertTrue((new / "report/attacker_coverage_by_seed.csv").is_file())
                self.assertIn("Unique attacker participation", (new / "report/REPORT.md").read_text(encoding="utf-8"))
                # Independently reconstruct evaluated membership, deduping the
                # actual score records by shared ordinal rather than score count.
                records = _read_csv(new / "scores.csv")
                design = json.loads((new / "seed_1/window_design.json").read_text(encoding="utf-8"))
                with np.load(new / "seed_1/membership.npz") as bank:
                    eligible = set(bank["attack_test"].tolist())
                    evaluated = set()
                    for cell in design:
                        if not cell["attack_count"] or "array" not in cell:
                            continue
                        ordinals = {int(r["window_id"]) for r in records
                                    if int(r["window_size"]) == cell["window_size"] and r["condition"] == cell["condition"]}
                        for ordinal in ordinals:
                            evaluated.update(set(bank[cell["array"]][ordinal].tolist()) & eligible)
                    summary = coverage["seeds"][0]
                    self.assertEqual(summary["evaluated_unique_attack_rows"], len(evaluated))
                    self.assertEqual(summary["never_evaluated_attack_positions"], sorted(eligible - evaluated))
                before = {p: (new / p).read_bytes() for p in ("scores.csv", "per_seed.csv", "availability.csv")}
                generate_report(new)
                self.assertEqual(before, {p: (new / p).read_bytes() for p in before})
        finally:
            torch.set_num_threads(original_threads)


if __name__ == "__main__":
    unittest.main()
