"""Unrestricted policy, source provenance, and bounded runner regression."""
from dataclasses import replace
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lott.mea import (EXPANDED_PROTOCOL, FULL_ATTACKER_PROTOCOL, UNRESTRICTED_ATTACKER_PROTOCOL,
                      Experiment, main, reference_plan, run_experiment, verify_supplied_plans)
from lott.mea_data import TrafficRow, UNRESTRICTED_ATTACK_SELECTION, split_reference
from lott.mea_matched import MATCHED_PROTOCOL
from test_mea_full_pool import fixture, PARTS


class UnrestrictedPoolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.rows, self.features = fixture()
        self.config = Experiment(protocol=UNRESTRICTED_ATTACKER_PROTOCOL, seeds=(1, 20),
                                 sizes=(5, 100), fractions=(0, 0.2, 1), minimum_one=True,
                                 test_draws=3, permutations=19, calibration_draws=19, weight_resamples=3)

    def test_retention_provenance_and_mixed_context_overlap(self):
        rows = (*self.rows, TrafficRow("independent", 900, "Given this context: shared\nCan you answer this question briefly: third?", "attack"))
        saw_reference_context = False
        for seed in (1, 20, 42):
            legacy = split_reference(rows, seed)
            isolated = split_reference(rows, seed, full_attacker_pool=True)
            new = split_reference(rows, seed, unrestricted_attacker_pool=True)
            for part in PARTS:
                np.testing.assert_array_equal(getattr(new, part), getattr(legacy, part))
                np.testing.assert_array_equal(getattr(new, part), getattr(isolated, part))
            np.testing.assert_array_equal(new.attack_test[:len(isolated.attack_test)], isolated.attack_test)
            np.testing.assert_array_equal(new.attack_test[:len(legacy.attack_test)], legacy.attack_test)
            self.assertEqual(new.audit["group_membership"], legacy.audit["group_membership"])
            self.assertEqual(new.audit["attacker_selection_policy"], UNRESTRICTED_ATTACK_SELECTION)
            eff = new.audit["effective_row_membership"]
            flattened = [i for positions in eff.values() for i in positions]
            old_retained = {i for groups in legacy.audit["group_membership"].values() for group in groups for i in group}
            self.assertEqual(len(flattened), len(set(flattened)))
            self.assertEqual(set(flattened), old_retained)
            self.assertEqual(set(new.attack_test), {i for i in old_retained if rows[i].label == "attack"})
            self.assertTrue(new.audit["benign_group_audit_disjoint"])
            self.assertTrue(new.audit["effective_row_purposes_disjoint"])
            exp = new.audit["attacker_pool_expansion"]
            self.assertEqual(exp["excluded_raw_attack_rows"], 2)
            self.assertEqual(exp["excluded_attack_rows_by_reason"], {"cross_label_ambiguous": 1, "same_label_duplicate": 1})
            self.assertEqual(exp["raw_attack_rows"], len(new.attack_test) + 2)
            self.assertEqual(exp["retained_attack_rows"], len(new.attack_test))
            self.assertEqual(exp["newly_eligible_attack_rows"], len(new.attack_test) - len(isolated.attack_test))
            self.assertEqual(exp["independently_recoverable_attack_rows"], len(isolated.attack_test) - len(legacy.attack_test))
            self.assertEqual(exp["omitted_retained_attack_rows"], 0)
            self.assertEqual(new.attack_test[len(isolated.attack_test):].tolist(),
                             [i for item in exp["newly_eligible_linked_groups"] for i in item["attack_rows"]])
            overlap = new.audit["cross_label_source_overlap"]
            for item in overlap["groups"]:
                if len(rows) - 1 in item["attack_rows"] and item["original_partition"] != "test":
                    saw_reference_context = True
                    self.assertIn("b0", item["shared_source_ids"])
                    self.assertIn("b1", item["shared_source_ids"])
                    self.assertNotIn("independent", item["shared_source_ids"])
                    self.assertIn("independent", item["attacker_source_ids"])
                    self.assertTrue(item["recognized_attack_context_sha256"])
                    self.assertFalse(new.audit["group_audit_disjoint"])
        self.assertTrue(saw_reference_context)

    def test_complete_overlap_and_already_complete_no_gain(self):
        rows, _ = fixture(linked=True)
        independent = tuple(replace(row, id=f"a-{row.id}") if row.label == "attack" else row for row in rows)
        for sample, gain in ((rows, True), (independent, False)):
            old = reference_plan(sample, replace(self.config, protocol=FULL_ATTACKER_PROTOCOL))
            new = reference_plan(sample, self.config)
            for seed, (split, cells) in new.items():
                prior, prior_cells = old[seed]
                self.assertEqual(len(split.attack_test), 360)
                self.assertEqual(split.audit["attacker_pool_expansion"]["no_expansion"], not gain)
                self.assertEqual(len(split.attack_test) > len(prior.attack_test), gain)
                for cell, before in zip(cells, prior_cells):
                    if cell.attack_count == 0 or not gain:
                        np.testing.assert_array_equal(cell.windows, before.windows)
                if gain:
                    self.assertEqual(prior.audit["attacker_pool_expansion"]["promoted_attack_rows"], 0)

    def test_canonical_rejection_and_protocol_separation(self):
        config = replace(self.config, seeds=(1,))
        plans = reference_plan(self.rows, config)
        split, cells = plans[1]
        verify_supplied_plans(self.rows, plans, config)
        for bad in (
            replace(split, attack_test=split.attack_test[:-1]),
            replace(split, attack_test=np.r_[split.attack_test, split.attack_test[-1]]),
            replace(split, attack_test=np.r_[split.attack_test[:-1], split.train[0]]),
            replace(split, attack_test=split.attack_test[::-1]),
            replace(split, benign_test=split.benign_test[::-1]),
            replace(split, train=split.train[:-1]),
            replace(split, audit={**split.audit, "cross_label_source_overlap": {}}),
        ):
            with self.assertRaisesRegex(ValueError, "canonical unrestricted-pool"):
                verify_supplied_plans(self.rows, {1: (bad, cells)}, config)
        active = next(i for i, c in enumerate(cells) if c.windows is not None)
        changed_cells = list(cells)
        changed_cells[active] = replace(cells[active], windows=cells[active].windows[:, ::-1])
        with self.assertRaisesRegex(ValueError, "seeded design"):
            verify_supplied_plans(self.rows, {1: (split, changed_cells)}, config)
        for protocol in (FULL_ATTACKER_PROTOCOL, EXPANDED_PROTOCOL, MATCHED_PROTOCOL):
            with self.assertRaisesRegex(ValueError, "canonical full-pool|incompatible"):
                verify_supplied_plans(self.rows, plans, replace(config, protocol=protocol))
        with self.assertRaisesRegex(ValueError, "canonical unrestricted-pool"):
            verify_supplied_plans(self.rows, reference_plan(self.rows, replace(config, protocol=FULL_ATTACKER_PROTOCOL)), config)
        for options in ({"full_attacker_pool": True}, {"locked_test": {"benign": split.benign_test, "attack": split.attack_test}}):
            with self.assertRaisesRegex(ValueError, "incompatible"):
                split_reference(self.rows, 1, unrestricted_attacker_pool=True, **options)

    def test_bounded_runs_and_worker_parity(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            old, new, parallel = root / "old", root / "new", root / "parallel"
            for config, output, workers in ((replace(self.config, protocol=FULL_ATTACKER_PROTOCOL), old, 1),
                                             (self.config, new, 1), (self.config, parallel, 2)):
                run_experiment(self.rows, self.features, {"encoder": "fixture"}, config, output, workers=workers)
            self.assertEqual((new / "scores.csv").read_bytes(), (parallel / "scores.csv").read_bytes())
            self.assertEqual((new / "per_seed.csv").read_bytes(), (parallel / "per_seed.csv").read_bytes())
            lock = json.loads((new / "lock.json").read_text())
            self.assertEqual(lock["settings"]["protocol"], UNRESTRICTED_ATTACKER_PROTOCOL)
            self.assertEqual(lock["attacker_selection_policy"], UNRESTRICTED_ATTACK_SELECTION)
            self.assertIn("source-overlapping", (new / "report/REPORT.md").read_text(encoding="utf-8"))
            for seed in self.config.seeds:
                prior, after = old / f"seed_{seed}", new / f"seed_{seed}"
                self.assertEqual((prior / "detector.json").read_bytes(), (after / "detector.json").read_bytes())
                with np.load(prior / "membership.npz") as a, np.load(after / "membership.npz") as b:
                    for part in PARTS:
                        np.testing.assert_array_equal(a[part], b[part])
                    for cell in json.loads((after / "window_design.json").read_text()):
                        if "array" in cell:
                            for window in b[cell["array"]]:
                                self.assertEqual(len(set(window)), cell["window_size"])
                                self.assertEqual(sum(self.rows[i].label == "attack" for i in window), cell["attack_count"])
                            if cell["attack_count"] == 0:
                                np.testing.assert_array_equal(a[cell["array"]], b[cell["array"]])
            def csv_rows(path):
                with path.open(encoding="utf-8", newline="") as stream:
                    return list(csv.DictReader(stream))
            def benign(run, name):
                return [{k: v for k, v in row.items() if k != "protocol"}
                        for row in csv_rows(run / name) if row["attack_count"] == "0"]
            before_rates, after_rates = benign(old, "per_seed.csv"), benign(new, "per_seed.csv")
            self.assertEqual(len(before_rates), len(after_rates))
            for a, b in zip(before_rates, after_rates):
                for key in a:
                    # Unsupported capacity messages include the attacker pool count,
                    # even when only benign capacity causes the unavailable cell.
                    if key == "reason" and a[key].startswith("test capacity"):
                        self.assertTrue(b[key].startswith("test capacity"))
                    else:
                        self.assertEqual(a[key], b[key], key)
            left, right = benign(old, "scores.csv"), benign(new, "scores.csv")
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right):
                for key in a:
                    if key in ("statistic", "threshold", "p_value") and a[key] and b[key]:
                        self.assertTrue(np.isclose(float(a[key]), float(b[key]), rtol=1e-10, atol=1e-10), key)
                    else:
                        self.assertEqual(a[key], b[key], key)
            for cell in csv_rows(new / "per_seed.csv"):
                if cell["window_size"] == "100" and cell["condition"] == "1" and "paper-lottery" in cell["method"] and not cell["method"].endswith("equal"):
                    self.assertEqual(cell["supported"], "False")
                    self.assertIn("capacity", cell["reason"].lower())
            with self.assertRaises(FileExistsError):
                run_experiment(self.rows, self.features, {}, self.config, new)

    def test_cli_explicit_and_incompatible_flags(self):
        args = ["mea", "--benign", "b", "--attack", "a", "--output", "unrestricted-test-unused", "--unrestricted-attacker-pool"]
        for extras in ([], ["--smoke"], ["--expanded", "--full-attacker-pool"], ["--expanded", "--embedding-lock", "lock"]):
            with patch("sys.argv", args + extras), self.assertRaises(SystemExit):
                main()
        with patch("sys.argv", args + ["--expanded", "--embedding-bank", "bank"]), patch("lott.mea.torch.set_num_threads"), \
             patch("lott.mea.load_rows", return_value=self.rows), \
             patch("lott.mea_full_pool_report.load_verified_aligned_bank", return_value=(self.features, {"embedding_source": "frozen-encoder"})), \
             patch("lott.mea.run_experiment") as run:
            main()
        self.assertEqual(run.call_args.args[3].protocol, UNRESTRICTED_ATTACKER_PROTOCOL)


if __name__ == "__main__":
    unittest.main()
