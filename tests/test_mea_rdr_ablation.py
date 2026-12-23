"""Controlled subset and shared decision tests without downloading embeddings."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lott.mea import (
    Experiment, FIXED, POOLED, UNRESTRICTED_ATTACKER_PROTOCOL, digest_array,
    evaluate_seed, reference_plan, per_seed_rates, stream,
)
from lott.mea_data import TrafficRow
from lott.mea_detector import ReferenceDetector, RDR_NAMES, SCALE_FLOOR, sample_subsets
from lott.mea_rdr_ablation import (
    AblationPool, BASELINE_METHODS, METHODS, SUBSETS, configuration_records,
    pooled_results, pooled_statistics, evaluate_ablation,
)
from lott.mea_statistics import (
    ScorePool, pooled_decision, MEAN_OF_SUMS, MEAN_OF_SQUARES, SQUARED_MEANS,
)


class FamilyMasksTests(unittest.TestCase):
    def test_nine_masks_and_54_explicit_unit_identities(self):
        sizes = sorted(sum(mask) for mask in SUBSETS.values())
        self.assertEqual(sizes, [1, 1, 1, 1, 3, 3, 3, 3, 4])
        self.assertEqual(len(set(SUBSETS.values())), 9)
        records = configuration_records()
        self.assertEqual(len(records), 54)
        self.assertEqual(len({(x["method"], x["decision"]) for x in records}), 54)
        for record in records:
            self.assertEqual(record["coefficients"], list(map(int, record["mask"])))
            self.assertEqual(record["families"], [f for f, i in zip(RDR_NAMES, record["mask"]) if i])

    def test_signed_formula_arithmetic_and_all_four_legacy_parity(self):
        scores = np.array([[4., -1., 10., 2.], [-2., 1., -4., 8.]])
        scale = np.array([2., 1., 3., 1.])
        reduced = AblationPool(scores, paper_scale=scale).reduce()
        legacy = ScorePool(scores, paper_scale=scale).components()
        for value, (subset, formula, _) in zip(reduced, METHODS):
            mask = list(SUBSETS[subset])
            selected = scores[:, mask]
            expected = {
                MEAN_OF_SUMS: selected.mean(axis=0).sum(),
                MEAN_OF_SQUARES: (selected ** 2).mean(axis=0).sum(),
                SQUARED_MEANS: ((selected.mean(axis=0) * scale[mask]) ** 2).sum(),
            }[formula]
            self.assertEqual(value, expected)
            if subset == "all-four":
                self.assertEqual(value, legacy.statistic(formula))
        changed = scores.copy()
        changed[:, 0] += 2
        after = AblationPool(changed, paper_scale=scale).reduce()
        for i, (subset, _, _) in enumerate(METHODS):
            if not SUBSETS[subset][0]:
                self.assertEqual(reduced[i], after[i])
            else:
                self.assertNotEqual(reduced[i], after[i])

    def test_shared_pooled_draws_and_exact_ties(self):
        rng = np.random.default_rng(813)
        hold = rng.normal(size=(27, 4))
        window = rng.normal(size=(13, 4))
        scale = np.array([1.2, 0.9, 1., 4.])
        draw = sample_subsets(40, 13, 19, rng)
        # The last draw is exactly the observed membership (canonical order).
        draw[-1] = np.arange(27, 40)
        observed, null = pooled_statistics(
            AblationPool(hold, paper_scale=scale),
            AblationPool(window, paper_scale=scale), draw,
        )
        np.testing.assert_array_equal(observed, null[-1])
        decisions = pooled_results(observed, null, 0.05)
        for i, (subset, formula, _) in enumerate(METHODS):
            result = pooled_decision(observed[i], null[:, i], paper=formula == SQUARED_MEANS)
            self.assertEqual(decisions[i], result)
            if subset == "all-four":
                legacy = ScorePool(np.concatenate((hold, window)), paper_scale=scale).components(draw)
                np.testing.assert_array_equal(null[:, i], legacy.statistic(formula))
        # At alpha exactly, the official and paper policies intentionally differ.
        observed = np.ones(len(METHODS))
        null = np.zeros((19, len(METHODS)))
        decisions = pooled_results(observed, null, 0.05)
        for result, (_, formula, _) in zip(decisions, METHODS):
            self.assertEqual(result["reject"], formula == SQUARED_MEANS)
            self.assertEqual(result["p_value"], 0.05)

    def test_invalid_null_column_does_not_poison_other_subsets(self):
        observed = np.ones(len(METHODS))
        null = np.zeros((19, len(METHODS)))
        null[0, 3] = np.inf
        decisions = pooled_results(observed, null, 0.05)
        self.assertIsNone(decisions[3])
        self.assertTrue(all(x is not None for i, x in enumerate(decisions) if i != 3))


class AblationRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_complete_bounded_controls_and_equal_weight_capacity(self):
        rows = tuple(TrafficRow(f"group-{i}", i, f"{label} query {i}", label)
                     for label in ("benign", "attack") for i in range(300))
        rng = np.random.default_rng(111)
        features = rng.normal(size=(len(rows), 8))
        features[300:, 0] += 1.5
        config = Experiment(
            protocol=UNRESTRICTED_ATTACKER_PROTOCOL, seeds=(1,), sizes=(4, 40, 100),
            fractions=(0, 0.01, 0.25, 1.), minimum_one=True,
            test_draws=3, permutations=19, calibration_draws=9, weight_resamples=2,
            methods=tuple(BASELINE_METHODS.values()),
        )
        split, cells = reference_plan(rows, config)[1]
        self.assertLess(len(split.calibration), 40)
        self.assertGreaterEqual(len(split.holdout), 40)
        detector = ReferenceDetector.fit(features[split.train], features[split.calibration])
        std = np.asarray(detector.diagnostics["calibration_std"])
        scale = (std + SCALE_FLOOR) / (std * np.sqrt(len(split.calibration) / (len(split.calibration) - 1)))
        test_indices = np.sort(np.concatenate((split.benign_test, split.attack_test)))
        test_scores = detector.score(features[test_indices])
        fitted = SimpleNamespace(
            seed=1, split=split, cells=cells,
            holdout_standardized=detector.score(features[split.holdout]), paper_scale=scale,
            window_scores=lambda indices: test_scores[np.searchsorted(test_indices, indices)],
        )
        # Independent original procedure is a comparator, not the subset runner.
        old_scores, old_availability, old_diagnostics, _ = evaluate_seed(features, split, cells, config, 1)
        with patch("lott.mea_detector.ReferenceDetector.fit", side_effect=AssertionError("refit")), \
             patch("lott.mea_weights.official_weights", side_effect=AssertionError("learned weights")), \
             patch("lott.mea_weights.paper_weights", side_effect=AssertionError("learned weights")):
            scores, availability, diagnostics, _ = evaluate_ablation(fitted, config)
        self.assertEqual(len(availability), len(cells) * 54)
        self.assertEqual(len(scores), sum(x["supported"] for x in availability) * config.test_draws)
        self.assertEqual(len({(x["method"], x["decision"]) for x in availability}), 54)
        self.assertTrue(any("duplicate" in (x["reason"] or "") for x in availability))
        self.assertTrue(any("representable" in (x["reason"] or "") for x in availability))
        self.assertTrue(all(x["supported"] for x in availability
                            if x["condition"] == "0" and x["window_size"] == 40))
        self.assertTrue(any(not x["supported"] for x in availability if x["window_size"] == 100))
        legacy = {(row["window_size"], row["condition"], row["method"], row["decision"],
                   row["window_id"]): row for row in old_scores}
        controls = [row for row in scores if row["subset"] == "all-four"]
        self.assertEqual(len(controls), len(legacy))
        for row in controls:
            original = legacy[row["window_size"], row["condition"], row["baseline_method"],
                              row["decision"], row["window_id"]]
            for key in ("statistic", "threshold", "p_value"):
                if original[key] is None:
                    self.assertIsNone(row[key])
                else:
                    np.testing.assert_allclose(row[key], original[key], atol=1e-10, rtol=1e-10)
            for key in ("threshold_rank", "reject"):
                self.assertEqual(row[key], original[key])
        for size in config.sizes:
            fixed = diagnostics["fixed_calibration"][str(size)]
            old = old_diagnostics["fixed_calibration"][str(size)]
            self.assertEqual(fixed.get("holdout_draw_positions_sha256"), old.get("holdout_draw_positions_sha256"))
            if str(size) in diagnostics["pooled_permutation"]:
                for i in range(config.test_draws):
                    draws = sample_subsets(len(split.holdout) + size, size, config.permutations, stream(1, 1, size, i))
                    self.assertEqual(diagnostics["pooled_permutation"][str(size)][str(i)], digest_array(draws))
        fixed = diagnostics["fixed_calibration"]["40"]["methods"]
        self.assertNotEqual(fixed["all-four:mean-of-squares"]["threshold"],
                            fixed["me-only:mean-of-squares"]["threshold"])
        rates = per_seed_rates(scores, availability)
        self.assertTrue(all(row["draws"] == config.test_draws for row in rates if row["supported"]))
        self.assertTrue(all(row["draws"] == 0 and row["tpr"] is None for row in rates if not row["supported"]))
        again, again_availability, again_diagnostics, _ = evaluate_ablation(fitted, config)
        self.assertEqual(scores, again)
        self.assertEqual(availability, again_availability)
        self.assertEqual(diagnostics, again_diagnostics)


if __name__ == "__main__":
    unittest.main()
