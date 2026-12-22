"""Controlled comparison regression tests without model downloads or full grid."""
from dataclasses import replace
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lott.mea import EXPANDED_PROTOCOL, FULL_ATTACKER_PROTOCOL, Experiment, digest_array, run_experiment
from lott.mea_data import row_fingerprint
from lott.mea_full_pool_report import (
    _verify_cell_support, compare_runs, load_verified_aligned_bank, main,
)
from test_mea_full_pool import fixture


def records(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class FullPoolComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.temp = TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.config = Experiment(protocol=EXPANDED_PROTOCOL, seeds=(1, 20), sizes=(5, 100),
                                fractions=(0, .1, .2, 1), minimum_one=True, test_draws=3,
                                permutations=19, calibration_draws=19, weight_resamples=3)
        cls.rows, cls.embeddings = fixture()
        cls.old, cls.new = cls.root / "legacy", cls.root / "full"
        for config, output in ((cls.config, cls.old), (replace(cls.config, protocol=FULL_ATTACKER_PROTOCOL), cls.new)):
            run_experiment(cls.rows, cls.embeddings, {"encoder": "fixture"}, config, output)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()
        torch.set_num_threads(cls.threads)

    def test_historical_control_compatible_and_complete_comparison(self):
        path = self.old / "lock.json"
        original = path.read_bytes()
        try:
            lock = json.loads(original)
            del lock["attacker_selection_policy"]
            lock["runtime"]["source_sha256"]["mea.py"] = "historical implementation"
            path.write_text(json.dumps(lock), encoding="utf-8")
            result = compare_runs(self.old, self.new, output=self.root / "comparison")
        finally:
            path.write_bytes(original)
        self.assertTrue(json.loads((result / "verification.json").read_text())["controlled"])
        pool = records(result / "pool_counts.csv")
        self.assertTrue(all(int(p["promoted_attack_rows"]) > 0 for p in pool))
        self.assertTrue(all(int(p["legacy_attack_test_rows"]) < int(p["full_attack_test_rows"]) for p in pool))
        comparison = records(result / "per_seed_comparison.csv")
        expected_cells = len(self.config.seeds) * len(self.config.sizes) * 5 * len(self.config.methods) * len(self.config.decisions)
        self.assertEqual(len(comparison), expected_cells)
        self.assertTrue(all(r["legacy_fpr"] == r["full_fpr"] for r in comparison))
        new_cells = records(result / "newly_supported.csv")
        self.assertTrue(new_cells)
        self.assertTrue(all(r["legacy_tpr"] == "" and r["delta_tpr"] == "" and r["legacy_draws"] == "0" and r["full_draws"] == "3" for r in new_cells))
        weighted = [r for r in comparison if r["window_size"] == "100" and r["condition"] == "1" and r["method"] == "paper-lottery-precision"]
        self.assertTrue(all(r["support_status"] == "still_unavailable" and r["full_weight_capacity"] == "False" and r["full_attacker_capacity"] == "True" for r in weighted))
        nonrepresentable = [r for r in comparison if r["window_size"] == "5" and r["condition"] == "0.1"]
        self.assertTrue(all(r["support_status"] == "still_unavailable" and r["attack_count"] == "" and r["full_tpr"] == "" for r in nonrepresentable))
        agg = records(result / "coverage_and_rates.csv")
        gained = [r for r in agg if r["support_status"] == "newly_supported"]
        self.assertTrue(all(r["legacy_mean_tpr"] == "" and r["legacy_sd_tpr"] == "" for r in gained))
        minima = records(result / "minimum_windows.csv")
        common = records(result / "minimum_common_windows.csv")
        self.assertEqual(len(minima), len(common))
        self.assertTrue(any(r["status"] == "unavailable" for r in minima))
        for r in minima:
            if r["seed"] != "all" or r["status"] != "reached":
                continue
            prefix = "legacy" if r["protocol"] == EXPANDED_PROTOCOL else "full"
            cells = [c for c in comparison if all(c[k] == r[k] for k in ("condition", "method", "decision")) and c["window_size"] == r["minimum_window_size"]]
            self.assertEqual(len(cells), len(self.config.seeds))
            self.assertTrue(all(c[f"{prefix}_passed"] == "True" for c in cells))
        for name in ("coverage.png", "tpr_comparison.png", "REPORT.md"):
            self.assertGreater((result / name).stat().st_size, 100)
        report = (result / "REPORT.md").read_text(encoding="utf-8")
        self.assertIn("not a paired mixed-window", report)
        eligibility = report.split("## Eligibility", 1)[1].split("## Coverage", 1)[0]
        table_rows = [line.strip("|").split("|") for line in eligibility.splitlines() if line.startswith("|")][2:]
        table_rows = [[field.strip() for field in fields] for fields in table_rows]
        self.assertEqual([int(fields[0]) for fields in table_rows], list(self.config.seeds))
        eligibility_fields = ("seed", "raw_attack_rows", "retained_attack_rows", "legacy_attack_test_rows",
                              "promoted_attack_rows", "promoted_group_count", "full_attack_test_rows",
                              "linked_development_attack_rows", "deduplicated_attack_rows", "ambiguous_attack_rows",
                              "unchanged_benign_test_rows", "unchanged_calibration_rows")
        self.assertEqual(table_rows, [[p[field] for field in eligibility_fields] for p in pool])
        with self.assertRaises(FileExistsError):
            compare_runs(self.old, self.new, output=result)

    def test_rejects_identity_diagnostic_and_score_mismatches(self):
        for name, transform, error in (
            ("lock.json", lambda s: s.replace('"encoder": "fixture"', '"encoder": "different"'), "identity differs"),
            ("seed_1/detector.json", lambda s: s.replace('"bandwidth": ', '"bandwidth_tampered": '), "diagnostics differ"),
            ("scores.csv", lambda s: "\n".join(s.splitlines()[:-1]), "outcomes disagree"),
        ):
            path = self.new / name
            original = path.read_bytes()
            output = self.root / "rejected"
            try:
                changed = transform(original.decode())
                self.assertNotEqual(changed, original.decode())
                path.write_text(changed, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, error):
                    compare_runs(self.old, self.new, output=output)
                self.assertFalse(output.exists())
            finally:
                path.write_bytes(original)

    def test_fresh_pair_path_collisions_rejected_before_any_run(self):
        root = self.root / "fresh"
        control, full, independent = root / "legacy", root / "full", root / "comparison"
        def argv(a, b, out):
            return ["report", "fresh-pair", "--benign", "b", "--attack", "a", "--embedding-bank", "bank",
                    "--control", str(a), "--follow-up", str(b), "--output", str(out)]
        for a, b, out in (
            (control, control / "full", independent), (full / "legacy", full, independent),
            (control, full, control / "comparison"), (control, full, root), (control, full, full),
        ):
            with self.subTest(a=a, b=b, out=out), patch("sys.argv", argv(a, b, out)), \
                 patch("lott.mea_full_pool_report.load_rows") as loader, self.assertRaises(SystemExit):
                main()
            loader.assert_not_called()
        for out in (independent, full / "comparison"):
            with patch("sys.argv", argv(control, full, out)), \
                 patch("lott.mea_full_pool_report.load_rows", return_value=self.rows), \
                 patch("lott.mea_full_pool_report.load_verified_aligned_bank", return_value=(self.embeddings, {})), \
                 patch("lott.mea_full_pool_report.run_experiment") as run, \
                 patch("lott.mea_full_pool_report.generate_report"), patch("lott.mea_full_pool_report.compare_runs"):
                main()
            self.assertEqual(run.call_count, 2)

    def test_rejects_corrupted_raw_removal_positions_and_label_counts(self):
        path = self.new / "seed_1/split_audit.json"
        original = path.read_bytes()
        for kind in ("duplicate", "float_position", "out_of_range", "attack_reason_count"):
            with self.subTest(kind=kind):
                audit = json.loads(original)
                expansion = audit["attacker_pool_expansion"]
                removed = expansion["removed_raw_row_positions"]
                if kind == "duplicate":
                    removed["same_label_duplicate"][0] = removed["cross_label_ambiguous"][0]
                elif kind == "float_position":
                    removed["same_label_duplicate"][0] = float(removed["same_label_duplicate"][0])
                elif kind == "out_of_range":
                    removed["same_label_duplicate"][0] = len(self.rows)
                else:
                    expansion["excluded_attack_rows_by_reason"].update(cross_label_ambiguous=2, same_label_duplicate=0)
                output = self.root / "raw-tampered"
                try:
                    path.write_text(json.dumps(audit), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "raw-removal"):
                        compare_runs(self.old, self.new, output=output)
                    self.assertFalse(output.exists())
                finally:
                    path.write_bytes(original)

    def test_rejects_arbitrary_fabricated_unavailability(self):
        paths = [self.new / name for name in ("availability.csv", "per_seed.csv", "scores.csv")]
        snapshots = [path.read_bytes() for path in paths]
        def victim(row):
            return all(row[k] == v for k, v in {"seed": "1", "window_size": "5", "condition": "1",
                       "method": "official-lott-unweighted", "decision": "pooled-permutation"}.items())
        try:
            for path in paths:
                rows = records(path)
                columns = tuple(rows[0])
                if path.name == "scores.csv":
                    rows = [row for row in rows if not victim(row)]
                else:
                    for row in rows:
                        if victim(row):
                            self.assertEqual(row["supported"], "True")
                            row.update(supported="False", reason="arbitrary removed cell")
                            if path.name == "per_seed.csv":
                                row.update(tpr="", draws="0", rejects="0", passed_target="")
                with path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=columns)
                    writer.writeheader()
                    writer.writerows(rows)
            output = self.root / "rate-tampered"
            with self.assertRaisesRegex(ValueError, "feasible cell marked unsupported"):
                compare_runs(self.old, self.new, output=output)
            self.assertFalse(output.exists())
        finally:
            for path, original in zip(paths, snapshots):
                path.write_bytes(original)

    def test_explicit_window_failure_and_recorded_diagnostic_reason(self):
        _verify_cell_support({"supported": False, "reason": "Window 2: non-finite LOTTERY statistic"}, None, 3)
        _verify_cell_support({"supported": False, "reason": "weight failure"}, "weight failure", 3)
        for reason in ("Window 3: non-finite LOTTERY statistic", "Window 0: fabricated", "unknown"):
            with self.assertRaisesRegex(ValueError, "feasible cell marked unsupported"):
                _verify_cell_support({"supported": False, "reason": reason}, None, 3)
        with self.assertRaisesRegex(ValueError, "recorded detector diagnostics"):
            _verify_cell_support({"supported": False, "reason": "different"}, "weight failure", 3)

    def test_no_gain_is_a_valid_controlled_comparison(self):
        rows, features = fixture(linked=True)
        config = replace(self.config, seeds=(1,), sizes=(5,), test_draws=2)
        old, new = self.root / "no-gain-legacy", self.root / "no-gain-full"
        for c,p in ((config,old),(replace(config, protocol=FULL_ATTACKER_PROTOCOL),new)):
            run_experiment(rows, features, {"encoder":"fixture"}, c, p)
        result = compare_runs(old,new)
        self.assertEqual(records(result / "pool_counts.csv")[0]["no_expansion"], "True")
        self.assertEqual(records(result / "newly_supported.csv"), [])
        self.assertTrue(all(r["delta_tpr"] in ("", "0.0") for r in records(result / "per_seed_comparison.csv")))

    def test_verified_bank_checks_data_and_embedding_identity(self):
        path = self.root / "bank"
        path.mkdir()
        np.save(path / "aligned.npy", self.embeddings)
        identity = {"encoder": "fixture", "dataset_rows_sha256": row_fingerprint(self.rows),
                    "aligned_embedding_sha256": digest_array(self.embeddings)}
        (path / "identity.json").write_text(json.dumps(identity), encoding="utf-8")
        features, loaded = load_verified_aligned_bank(self.rows, path)
        self.assertFalse(features.flags.writeable)
        self.assertEqual(loaded, identity)
        with self.assertRaisesRegex(ValueError, "row identity differs"):
            load_verified_aligned_bank(self.rows[::-1], path)
        np.save(path / "aligned.npy", self.embeddings[::-1])
        with self.assertRaisesRegex(ValueError, "embedding identity differs"):
            load_verified_aligned_bank(self.rows, path)


if __name__ == "__main__":
    unittest.main()
