"""Exercise the public experiment pipeline without downloading embeddings."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
import unittest

import numpy as np
import torch

from lott.mea import FIXED, POOLED, Experiment, reference_plan, run_experiment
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

    def run_fixture(self, name, *, features=None, config=None):
        target = self.root / name
        rates = run_experiment(
            self.rows, self.features if features is None else features, {"encoder": "fixture"},
            self.config if config is None else config, target,
        )
        return target, rates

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


if __name__ == "__main__":
    unittest.main()
