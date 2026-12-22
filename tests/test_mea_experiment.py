"""Exercise the public experiment pipeline without downloading embeddings."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lott.mea import (
    EXPANDED_FRACTIONS, EXPANDED_PROTOCOL, EXPANDED_SIZES, FIXED, POOLED,
    Experiment, main, reference_plan, run_experiment,
)
from lott.mea_data import TrafficRow


def fixture():
    rows = tuple(
        TrafficRow(f"group-{i}", i, f"{label} query {i}", label)
        for label in ("benign", "attack")
        for i in range(360)
    )
    generator = np.random.default_rng(813)
    features = generator.normal(size=(len(rows), 8))
    features[360:, 0] += 2
    features /= np.linalg.norm(features, axis=1, keepdims=True)
    return rows, features


def read_scores(output):
    with (output / "scores.csv").open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class ExperimentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def setUp(self):
        self.rows, self.features = fixture()
        self.config = Experiment(
            protocol="fixture", seeds=(1, 20), sizes=(5, 100),
            fractions=(0, 0.2), test_draws=3, permutations=19,
        )
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def run_fixture(self, name, *, features=None, config=None, workers=1):
        target = self.root / name
        rates = run_experiment(
            self.rows, self.features if features is None else features, {"encoder": "fixture"},
            self.config if config is None else config, target, workers=workers,
        )
        return target, rates

    def test_cli_forwards_cuda_device_only_to_fresh_encoder(self):
        args = ["mea", "--benign", "b.jsonl", "--attack", "a.jsonl",
                "--output", str(self.root / "cli"), "--encoder", "models/bge-small-en-v1.5",
                "--encoder-device", "cuda", "--smoke"]
        with patch("sys.argv", args), patch("lott.mea.torch.cuda.is_available", return_value=True), \
             patch("lott.mea.torch.set_num_threads"), patch("lott.mea.load_rows", return_value=self.rows), \
             patch("lott.mea.encode_embeddings", return_value=(self.features, {})) as encoder, \
             patch("lott.mea.run_experiment"):
            main()
        encoder.assert_called_once_with(self.rows, model_path="models/bge-small-en-v1.5",
                                        revision=None, device="cuda")

    def test_run_is_reproducible_and_reports_all_seeds_and_capacity(self):
        output, rates = self.run_fixture("run")
        repeat, repeat_rates = self.run_fixture("repeat")
        self.assertEqual(read_scores(output), read_scores(repeat))
        self.assertEqual(rates, repeat_rates)
        self.assertEqual({entry["seed"] for entry in rates}, {1, 20})
        self.assertTrue(all(entry["draws"] == 3 for entry in rates if entry["supported"]))
        self.assertTrue(all(not entry["supported"] and entry["reason"]
                            for entry in rates if entry["window_size"] == 100))
        self.assertTrue(any(entry["tpr"] is not None and not entry["passed_target"]
                            for entry in rates))
        saved = json.loads((output / "lock.json").read_text())
        self.assertEqual(saved["inputs"]["encoder"], "fixture")
        with np.load(output / "seed_1" / "membership.npz", allow_pickle=False) as indices:
            all_rows = np.concatenate([indices[key] for key in
                                       ("train", "calibration", "holdout", "benign_test", "attack_test")])
            self.assertEqual(len(set(all_rows.tolist())), len(all_rows))
            for key in (name for name in indices.files if name.startswith("windows_")):
                self.assertTrue(all(len(set(window)) == 5 for window in indices[key]))

    def test_development_attack_features_cannot_change_fit_or_decisions(self):
        config = replace(self.config, seeds=(1,))
        split, _ = reference_plan(self.rows, config)[1]
        changed = self.features.copy()
        hidden = set(range(360, 720)) - set(split.attack_test)
        changed[list(hidden)] *= -1
        original, _ = self.run_fixture("original", config=config)
        modified, _ = self.run_fixture("modified", features=changed, config=config)
        self.assertEqual(read_scores(original), read_scores(modified))
        self.assertEqual((original / "seed_1" / "detector.json").read_bytes(),
                         (modified / "seed_1" / "detector.json").read_bytes())

    def test_supplied_plan_cannot_claim_stale_disjoint_groups(self):
        config = replace(self.config, seeds=(1,), sizes=(5,))
        split, cells = reference_plan(self.rows, config)[1]
        training, test = split.train[0], split.benign_test[0]
        self.assertTrue(any(self.rows[i].id == self.rows[test].id for i in split.attack_test))
        corrupted = replace(split, train=np.where(split.train == training, test, split.train),
                            benign_test=np.where(split.benign_test == test, training, split.benign_test))
        corrupt_cells = tuple(
            replace(cell, windows=np.where(cell.windows == test, training, cell.windows))
            for cell in cells
        )
        output = self.root / "stale-plan"
        with self.assertRaisesRegex(ValueError, "grouped split"):
            run_experiment(self.rows, self.features, {}, config, output, plans={1: (corrupted, corrupt_cells)})
        self.assertFalse(output.exists())
        altered = (replace(cells[0], condition="0.2"), cells[1])
        for invalid in (cells[:-1], altered):
            with self.assertRaisesRegex(ValueError, "condition grid|declared grid"):
                run_experiment(self.rows, self.features, {}, config, output, plans={1: (split, invalid)})
            self.assertFalse(output.exists())

    def test_supplied_plan_uses_fresh_audit_and_preserves_window_order(self):
        config = replace(self.config, seeds=(1,), sizes=(5,))
        split, cells = reference_plan(self.rows, config)[1]
        supplied = replace(split, benign_test=split.benign_test[::-1], audit={"forged": True})
        changed_order = tuple(replace(cell, windows=cell.windows[:, ::-1]) for cell in cells)
        output = self.root / "verified-plan"
        run_experiment(self.rows, self.features, {}, config, output, plans={1: (supplied, changed_order)})
        audit = json.loads((output / "seed_1/split_audit.json").read_text())
        self.assertTrue(audit["group_audit_disjoint"])
        self.assertTrue(audit["tested_locked_membership"])
        self.assertNotIn("forged", audit)
        with np.load(output / "seed_1/membership.npz", allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["benign_test"], supplied.benign_test)
            np.testing.assert_array_equal(saved["windows_1"], changed_order[1].windows)

    def test_numeric_test_window_failure_discards_partial_scores_only_for_affected_cells(self):
        config = replace(self.config, seeds=(1,), sizes=(5,), calibration_draws=11)
        split, cells = reference_plan(self.rows, config)[1]
        mixed = cells[1].windows
        changed_row = next(i for i in mixed[-1] if i in split.attack_test and i not in mixed[:-1])
        for name, magnitude in (("finite-squared-overflow", 1e80), ("nonfinite-raw-score", 1e160)):
            with self.subTest(magnitude=magnitude):
                changed = self.features.copy()
                changed[changed_row] = magnitude
                output, rates = self.run_fixture(name, features=changed, config=config)
                scores = read_scores(output)
                for rate in rates:
                    applicable = [row for row in scores
                                  if all(row[key] == rate[key] for key in ("method", "decision", "condition"))]
                    if rate["condition"] == "0" or (
                        magnitude == 1e80 and rate["method"] == "official-lott-unweighted"
                    ):
                        self.assertTrue(rate["supported"], rate["reason"])
                        self.assertEqual(len(applicable), 3)
                    else:
                        self.assertFalse(rate["supported"])
                        self.assertIn("Window 2:", rate["reason"])
                        self.assertEqual(rate["draws"], 0)
                        self.assertEqual(applicable, [])

    def test_degenerate_fit_is_reported_with_no_fabricated_scores(self):
        degenerate = np.ones_like(self.features)
        output, rates = self.run_fixture("degenerate", features=degenerate)
        self.assertEqual(read_scores(output), [])
        self.assertTrue(all(not cell["supported"] and cell["reason"] for cell in rates))
        self.assertTrue(any("bandwidth" in cell["reason"] for cell in rates))

    def test_fixed_thresholds_freeze_before_any_heldout_scoring(self):
        config = replace(self.config, seeds=(1,), sizes=(5,), calibration_draws=19)
        split, _ = reference_plan(self.rows, config)[1]
        changed = self.features.copy()
        changed[np.r_[split.benign_test, split.attack_test]] *= -1
        original, _ = self.run_fixture("original", config=config)
        modified, _ = self.run_fixture("modified", features=changed, config=config)
        before = json.loads((original / "seed_1" / "detector.json").read_text())
        after = json.loads((modified / "seed_1" / "detector.json").read_text())
        self.assertEqual(before["fixed_calibration"], after["fixed_calibration"])
        self.assertNotEqual(read_scores(original), read_scores(modified))
        pooled = {}
        for score in read_scores(original):
            key = tuple(score[name] for name in ("method", "condition", "window_id"))
            if score["decision"] == POOLED:
                pooled[key] = score["statistic"]
                self.assertNotEqual(score["p_value"], "")
            else:
                self.assertEqual(score["p_value"], "")
                self.assertEqual(pooled[key], score["statistic"])
                expected = before["fixed_calibration"]["5"]["methods"][score["method"]]["threshold"]
                self.assertEqual(float(score["threshold"]), expected)

    def test_holdout_capacity_does_not_disable_pooled_permutation(self):
        config = replace(self.config, seeds=(1,), sizes=(20,), reference_fractions=(.40, .55, .05))
        _, rates = self.run_fixture("small_holdout", config=config)
        for item in rates:
            if item["decision"] == FIXED:
                self.assertFalse(item["supported"])
                self.assertIn("distinct holdout rows", item["reason"])
            else:
                self.assertTrue(item["supported"], item["reason"])

    def test_expanded_grid_distinguishes_exact_duplicate_and_minimum_one_cases(self):
        config = replace(self.config, protocol=EXPANDED_PROTOCOL, seeds=(1,), sizes=EXPANDED_SIZES,
                         fractions=EXPANDED_FRACTIONS, minimum_one=True)
        _, planned = reference_plan(self.rows, config)[1]
        cells = {(cell.size, cell.condition): cell for cell in planned}
        self.assertEqual(len(cells), 6 * 7)
        self.assertIn("not exactly representable", cells[20, "0.01"].reason)
        self.assertEqual(cells[20, "0.05"].attack_count, 1)
        self.assertIn("duplicate", cells[20, "minimum-one"].reason)
        single = cells[50, "minimum-one"]
        self.assertIsNone(single.requested_fraction)
        self.assertEqual(single.actual_fraction, 1 / 50)
        self.assertTrue(np.all(np.sum(single.windows >= 360, axis=-1) == 1))
        self.assertIn("test capacity", cells[1500, "1"].reason)

    def test_paper_equal_remains_available_above_weight_calibration_capacity(self):
        config = replace(self.config, seeds=(1,), sizes=(40,),
                         methods=("paper-lottery-equal", "paper-lottery-precision", "paper-lottery-sensitivity"))
        _, rates = self.run_fixture("weight_capacity", config=config)
        for row in rates:
            if row["method"] == "paper-lottery-equal":
                self.assertTrue(row["supported"])
            else:
                self.assertFalse(row["supported"])
                self.assertIn("capacity", row["reason"].lower())

    def test_parallel_seeds_preserve_complete_window_results(self):
        config = replace(self.config, sizes=(5,), calibration_draws=5)
        serial, expected = self.run_fixture("serial", config=config)
        parallel, observed = self.run_fixture("parallel", config=config, workers=2)
        self.assertEqual(expected, observed)
        self.assertEqual(read_scores(serial), read_scores(parallel))


if __name__ == "__main__":
    unittest.main()
