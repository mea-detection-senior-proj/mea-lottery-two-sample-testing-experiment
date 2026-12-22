"""Full-pool policy regression and bounded end-to-end experiment tests."""
from dataclasses import replace
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lott.mea import (EXPANDED_PROTOCOL, FULL_ATTACKER_PROTOCOL, Experiment, main,
                      reference_plan, run_experiment, verify_supplied_plans)
from lott.mea_data import TrafficRow, split_reference
from lott.mea_matched import MATCHED_PROTOCOL


PARTS = ("train", "calibration", "holdout", "benign_test")


def fixture(*, linked=False):
    benign = [TrafficRow(f"b{i}", i, f"benign {i}", "benign") for i in range(360)]
    attack = [TrafficRow(f"{'b' if linked else 'a'}{i}", i, f"attack {i}", "attack") for i in range(360)]
    if not linked:
        # A retained mixed group connects IDs b0 and b1 transitively through recognized context.
        attack[0] = TrafficRow("b0", 0, "Given this context: shared\nCan you answer this question briefly: one?", "attack")
        attack[1] = TrafficRow("b1", 1, "Given this context: SHARED\nCan you answer this question briefly: two?", "attack")
        attack[2] = TrafficRow("a3", 2, "attack 2", "attack")
        attack.append(TrafficRow("a4", 360, " ATTACK 3 ", "attack"))
        attack.append(TrafficRow("ambig", 361, " BENIGN 3 ", "attack"))
    rows = tuple(benign + attack)
    features = np.random.default_rng(281).normal(size=(len(rows), 8))
    features[len(benign):, 0] += 1.8
    features /= np.linalg.norm(features, axis=1, keepdims=True)
    return rows, features


class FullPoolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.rows, self.features = fixture()
        self.config = Experiment(protocol=FULL_ATTACKER_PROTOCOL, seeds=(1, 20), sizes=(5, 100),
                                 fractions=(0, 0.2, 1), minimum_one=True, test_draws=3,
                                 permutations=19, calibration_draws=19, weight_resamples=3)

    def test_conservation_whole_groups_and_order(self):
        moved_multi = mixed_excluded = False
        for seed in (1, 20, 42):
            old = split_reference(self.rows, seed)
            new = split_reference(self.rows, seed, full_attacker_pool=True)
            expansion = new.audit["attacker_pool_expansion"]
            for part in PARTS:
                np.testing.assert_array_equal(getattr(new, part), getattr(old, part))
            np.testing.assert_array_equal(new.attack_test[:len(old.attack_test)], old.attack_test)
            expected = [group for part in ("train", "calibration", "holdout")
                        for group in old.audit["group_membership"][part]
                        if all(self.rows[i].label == "attack" for i in group)]
            self.assertEqual([item["group"] for item in expansion["promoted_groups"]], expected)
            self.assertEqual(new.attack_test[len(old.attack_test):].tolist(), [i for group in expected for i in group])
            for item in expansion["promoted_groups"]:
                moved_multi |= len(item["group"]) > 1
                self.assertIn(item["group"], new.audit["group_membership"]["test"])
                self.assertNotIn(item["group"], new.audit["group_membership"][item["from"]])
            for item in expansion["excluded_linked_groups"]:
                mixed_excluded = True
                self.assertIn(item["group"], new.audit["group_membership"][item["partition"]])
                self.assertTrue(all(i not in new.attack_test for i in item["attack_rows"]))
            old_retained = {i for groups in old.audit["group_membership"].values() for group in groups for i in group}
            new_retained = [i for groups in new.audit["group_membership"].values() for group in groups for i in group]
            self.assertEqual(old_retained, set(new_retained))
            self.assertEqual(len(new_retained), len(old_retained))
            self.assertEqual(expansion["excluded_raw_attack_rows"], 2)
            self.assertEqual(expansion["retained_attack_rows"], len(new.attack_test) + expansion["excluded_linked_attack_rows"])
            self.assertEqual(expansion["raw_attack_rows"], expansion["retained_attack_rows"] + 2)
            self.assertTrue(new.audit["group_audit_disjoint"])
        self.assertTrue(moved_multi)
        self.assertTrue(mixed_excluded)

    def test_no_gain_plan_reproduces_every_window_but_keeps_protocol_identity(self):
        rows, _ = fixture(linked=True)
        old_config = replace(self.config, protocol=EXPANDED_PROTOCOL)
        old = reference_plan(rows, old_config)
        new = reference_plan(rows, self.config)
        for seed, (split, cells) in new.items():
            self.assertTrue(split.audit["attacker_pool_expansion"]["no_expansion"])
            np.testing.assert_array_equal(split.attack_test, old[seed][0].attack_test)
            for a, b in zip(cells, old[seed][1]):
                np.testing.assert_array_equal(a.windows, b.windows)
        for protocol in (EXPANDED_PROTOCOL, MATCHED_PROTOCOL):
            with self.assertRaisesRegex(ValueError, "incompatible"):
                verify_supplied_plans(rows, new, replace(self.config, protocol=protocol))

    def test_all_independent_attack_groups_recover_complete_pool(self):
        rows, _ = fixture(linked=True)
        rows = tuple(replace(row, id=f"a-{row.id}") if row.label == "attack" else row for row in rows)
        config = replace(self.config, seeds=(1,), sizes=(20, 100), fractions=(0, 0.01, 0.05, 1))
        old, old_cells = reference_plan(rows, replace(config, protocol=EXPANDED_PROTOCOL))[1]
        new, new_cells = reference_plan(rows, config)[1]
        self.assertEqual(len(new.attack_test), 360)
        self.assertEqual(new.audit["attacker_pool_expansion"]["excluded_linked_attack_rows"], 0)
        self.assertEqual(new.audit["attacker_pool_expansion"]["promoted_attack_rows"], 360 - len(old.attack_test))
        by_case = lambda cells: {(cell.size, cell.condition): cell for cell in cells}
        self.assertIn("test capacity", by_case(old_cells)[100, "1"].reason)
        self.assertIsNone(by_case(new_cells)[100, "1"].reason)
        for cells in (old_cells, new_cells):
            self.assertIn("not exactly representable", by_case(cells)[20, "0.01"].reason)
            self.assertIn("duplicate", by_case(cells)[20, "minimum-one"].reason)

    def test_canonical_plan_rejects_tampering(self):
        config = replace(self.config, seeds=(1,))
        plans = reference_plan(self.rows, config)
        split, cells = plans[1]
        verify_supplied_plans(self.rows, plans, config)
        for bad in (
            replace(split, attack_test=split.attack_test[:-1]),
            replace(split, attack_test=np.r_[split.attack_test, split.attack_test[-1]]),
            replace(split, attack_test=split.attack_test[::-1]),
            replace(split, benign_test=split.benign_test[::-1]),
            replace(split, audit={**split.audit, "group_membership": {}}),
        ):
            with self.subTest(bad=bad.attack_test.shape), self.assertRaisesRegex(ValueError, "canonical full-pool"):
                verify_supplied_plans(self.rows, {1: (bad, cells)}, config)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            split_reference(self.rows, 1, full_attacker_pool=True,
                            locked_test={"attack": split.attack_test, "benign": split.benign_test})
        with self.assertRaisesRegex(ValueError, "canonical full-pool"):
            verify_supplied_plans(self.rows, reference_plan(self.rows, replace(config, protocol=EXPANDED_PROTOCOL)), config)

    def test_bounded_runs_preserve_benign_windows_and_outcomes(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            old_config = replace(self.config, protocol=EXPANDED_PROTOCOL)
            old, new, parallel = root / "old", root / "new", root / "parallel"
            for config, output, workers in ((old_config, old, 1), (self.config, new, 1), (self.config, parallel, 2)):
                run_experiment(self.rows, self.features, {"encoder": "fixture"}, config, output, workers=workers)
            self.assertEqual((new / "scores.csv").read_bytes(), (parallel / "scores.csv").read_bytes())
            self.assertEqual((new / "per_seed.csv").read_bytes(), (parallel / "per_seed.csv").read_bytes())
            self.assertTrue((new / "report/REPORT.md").is_file())
            self.assertEqual(json.loads((new / "lock.json").read_text())["settings"]["protocol"], FULL_ATTACKER_PROTOCOL)
            for seed in self.config.seeds:
                prior, after = old / f"seed_{seed}", new / f"seed_{seed}"
                self.assertEqual((prior / "detector.json").read_bytes(), (after / "detector.json").read_bytes())
                with np.load(prior / "membership.npz") as a, np.load(after / "membership.npz") as b:
                    for part in PARTS:
                        np.testing.assert_array_equal(a[part], b[part])
                    design = json.loads((after / "window_design.json").read_text())
                    for cell in design:
                        if cell.get("array"):
                            for window in b[cell["array"]]:
                                self.assertEqual(len(set(window)), cell["window_size"])
                                self.assertEqual(sum(self.rows[i].label == "attack" for i in window), cell["attack_count"])
                            if cell["attack_count"] == 0:
                                np.testing.assert_array_equal(a[cell["array"]], b[cell["array"]])

            def records(directory, name):
                with (directory / name).open(newline="", encoding="utf8") as stream:
                    return list(csv.DictReader(stream))

            benign = lambda output: [{k: v for k, v in row.items() if k != "protocol"}
                                     for row in records(output, "scores.csv") if row["attack_count"] == "0"]
            before, after = benign(old), benign(new)
            self.assertEqual(len(before), len(after))
            for a, b in zip(before, after):
                for key in a:
                    if key in ("statistic", "threshold", "p_value") and a[key] and b[key]:
                        self.assertTrue(np.isclose(float(a[key]), float(b[key]), rtol=1e-10, atol=1e-10), key)
                    else:
                        self.assertEqual(a[key], b[key], key)
            for row in records(new, "per_seed.csv"):
                if row["window_size"] == "100" and row["condition"] == "1":
                    if "paper-lottery" in row["method"] and not row["method"].endswith("equal"):
                        self.assertEqual(row["supported"], "False")
                        self.assertIn("capacity", row["reason"].lower())
                    else:
                        self.assertEqual(row["supported"], "True", row["reason"])
                if row["window_size"] == "5" and row["condition"] == "minimum-one":
                    self.assertEqual(row["supported"], "False")
                    self.assertIn("duplicate", row["reason"])
            with self.assertRaises(FileExistsError):
                run_experiment(self.rows, self.features, {}, self.config, new)

    def test_cli_requires_expanded_and_rejects_locked_comparator(self):
        args = ["mea", "--benign", "b", "--attack", "a", "--output", "o", "--full-attacker-pool"]
        for extras in ([], ["--smoke"], ["--expanded", "--embedding-lock", "lock"]):
            with patch("sys.argv", args + extras), self.assertRaises(SystemExit):
                main()
        with patch("sys.argv", args + ["--expanded"]), patch("lott.mea.torch.set_num_threads"), \
             patch("lott.mea.load_rows", return_value=self.rows), \
             patch("lott.mea.encode_embeddings", return_value=(self.features, {})), patch("lott.mea.run_experiment") as run:
            main()
        self.assertEqual(run.call_args.args[3].protocol, FULL_ATTACKER_PROTOCOL)


if __name__ == "__main__":
    unittest.main()
