"""Deterministic weighting checks against the official upstream computation."""

import json
import unittest

import numpy as np

from lott.mea_statistics import (
    MEAN_OF_SQUARES, SQUARED_MEANS, ScorePool, pooled_components, pooled_decision,
)
from lott.mea_weights import (
    OFFICIAL_WEIGHT_STREAM,
    PAPER_WEIGHT_STREAM,
    PERTURBATION_STREAM,
    WEIGHT_EPSILON,
    official_weights,
    paper_weights,
    perturb_calibration,
)


class OfficialWeightsTest(unittest.TestCase):
    def test_matches_raw_half_subset_population_variance_and_sensitivity(self):
        x = np.arange(8.0)
        clean = np.column_stack((x, 2 * x, x ** 2, 5 + x ** 3))
        perturbed = clean + np.array([0.1, 0.3, 0.2, 0.5])
        seed, resamples = 123, 20
        weights = official_weights(clean, seed=seed, resamples=resamples, perturbed_raw=perturbed)
        expected_variance = []
        for family in range(4):
            stream = np.random.Generator(np.random.PCG64(
                np.random.SeedSequence([seed, OFFICIAL_WEIGHT_STREAM, family]),
            ))
            means = []
            for _ in range(resamples):
                subset = sorted(stream.choice(8, 4, replace=False, shuffle=False))
                means.append(sum(clean[i, family] for i in subset) / 4)
            expected_variance.append(np.var(means, ddof=0))
        inverse = 1 / (np.array(expected_variance) + WEIGHT_EPSILON)
        sensitivity = np.abs(perturbed.mean(0) - clean.mean(0)) / len(clean)
        raw_weights = sensitivity * inverse
        np.testing.assert_array_equal(weights["equal"].weights, np.ones(4))
        np.testing.assert_allclose(weights["precision"].weights, inverse / inverse.sum() * 4)
        np.testing.assert_allclose(weights["sensitivity"].weights, raw_weights / (raw_weights.sum() + WEIGHT_EPSILON) * 4)
        np.testing.assert_allclose(weights["precision"].diagnostics["uncertainty_variance"], expected_variance)
        np.testing.assert_allclose(weights["sensitivity"].diagnostics["sensitivity"], sensitivity)
        for result in weights.values():
            self.assertIsNone(result.reason)
            self.assertFalse(result.weights.flags.writeable)
            json.dumps(result.diagnostics, allow_nan=False)

    def test_zero_variance_or_degenerate_sensitivity_preserves_equal_control(self):
        x = np.arange(12.0)
        clean = np.column_stack((x, x ** 2, x ** 3, 2 * x))
        unresponsive = official_weights(clean, seed=20, perturbed_raw=clean)
        self.assertIsNone(unresponsive["precision"].reason)
        self.assertIn("near-zero total sensitivity", unresponsive["sensitivity"].reason)
        clean[:, 2] *= 0
        constant = official_weights(clean, seed=20, perturbed_raw=clean + 1)
        self.assertIsNone(constant["equal"].reason)
        self.assertIn("near-zero uncertainty variance", constant["precision"].reason)
        self.assertIsNone(constant["sensitivity"].weights)

    def test_small_and_nonfinite_calibration_scores_are_diagnostic(self):
        undersized = official_weights(np.zeros((1, 4)), seed=1)
        self.assertIn("two benign calibration rows", undersized["precision"].reason)
        invalid = official_weights(np.full((2, 4), np.inf), seed=1)
        self.assertIn("Non-finite", invalid["sensitivity"].reason)
        json.dumps(invalid["sensitivity"].diagnostics, allow_nan=False)

    def test_perturbation_is_a_dedicated_seeded_gaussian_draw(self):
        clean = np.arange(12.0).reshape(3, 4)
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([42, PERTURBATION_STREAM])))
        expected = clean + rng.normal(0, 0.01, size=(3, 4))
        np.testing.assert_array_equal(perturb_calibration(clean, seed=42), expected)
        np.testing.assert_array_equal(clean, np.arange(12.0).reshape(3, 4))
        self.assertFalse(np.array_equal(perturb_calibration(clean, seed=20), expected))
        with self.assertRaisesRegex(ValueError, "positive"):
            perturb_calibration(clean, seed=42, scale=0)


class PaperWeightsTest(unittest.TestCase):
    def test_paper_weights_follow_shared_exact_size_subsets_and_sample_variance(self):
        x = np.arange(14.0)
        raw = np.column_stack((x, x ** 2, (x % 4) * 3, x ** 3))
        clean = (raw - raw.mean(axis=0)) / raw.std(axis=0)
        displacement = np.array([0.1, -0.3, 0.2, -0.5])
        perturbed = clean + displacement
        by_size = {}
        for size in (3, 8):
            with self.subTest(size=size):
                cases = paper_weights(clean, size, seed=91, perturbed_standardized=perturbed)
                rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([91, PAPER_WEIGHT_STREAM, size])))
                means = []
                for _ in range(20):
                    subset = sorted(rng.choice(len(clean), size, replace=False, shuffle=False))
                    means.append(np.sum(clean[subset], axis=0) / size)
                uncertainty = np.var(means, axis=0, ddof=1)
                np.testing.assert_array_equal(cases["equal"].weights, np.ones(4))
                np.testing.assert_allclose(cases["precision"].weights, 1 / uncertainty)
                np.testing.assert_allclose(cases["sensitivity"].weights, np.abs(displacement) / uncertainty)
                np.testing.assert_allclose(cases["sensitivity"].diagnostics["sensitivity"], np.abs(displacement))
                for result in cases.values():
                    self.assertIsNone(result.reason)
                    self.assertFalse(result.weights.flags.writeable)
                    json.dumps(result.diagnostics, allow_nan=False)
                by_size[size] = cases["sensitivity"].weights
        self.assertFalse(np.allclose(by_size[3], by_size[8]))
        np.testing.assert_array_equal(
            by_size[8], paper_weights(clean, 8, seed=91, perturbed_standardized=perturbed)["sensitivity"].weights,
        )

    def test_calibration_capacity_has_to_exceed_requested_subset_size(self):
        clean = np.arange(32.0).reshape(8, 4)
        for size in (8, 9):
            cases = paper_weights(clean, size, seed=1, perturbed_standardized=clean + 1)
            self.assertIsNone(cases["equal"].reason)
            for scheme in ("precision", "sensitivity"):
                self.assertIsNone(cases[scheme].weights)
                self.assertIn("capacity > window size", cases[scheme].reason)

    def test_degenerate_variance_or_sensitivity_is_reported_without_equal_fallback(self):
        clean = np.arange(40.0).reshape(10, 4)
        insensitive = paper_weights(clean, 5, seed=1, perturbed_standardized=clean + [1, 2, 0, 4])
        self.assertIsNone(insensitive["precision"].reason)
        self.assertIn("near-zero sensitivity", insensitive["sensitivity"].reason)
        clean[:, 2] = 0
        degenerate = paper_weights(clean, 5, seed=1, perturbed_standardized=clean + 1)
        self.assertIn("near-zero uncertainty variance", degenerate["precision"].reason)
        self.assertIsNone(degenerate["sensitivity"].weights)


    def test_frozen_weights_produce_the_declared_pooled_formulas_and_decisions(self):
        class DrawHoldout:
            def choice(self, pool_size, size, **kwargs):
                return np.arange(size)

        clean = np.arange(40.0).reshape(10, 4)
        perturbed = clean + [1, 2, 3, 4]
        holdout = ScorePool([[-1, 0, 0, 0], [1, 0, 0, 0]])
        window = ScorePool([[2, 0, 0, 0], [0, 0, 0, 0]])
        observed, null = pooled_components(holdout, window, rng=DrawHoldout(), n_permutations=19)
        paper = paper_weights(clean, 2, seed=1, perturbed_standardized=perturbed)
        official = official_weights(clean, seed=1, perturbed_raw=perturbed)
        for schemes, formula, align_to_paper in (
            (paper, SQUARED_MEANS, True),
            (official, MEAN_OF_SQUARES, False),
        ):
            for name, scheme in schemes.items():
                with self.subTest(formula=formula, scheme=name):
                    weights = scheme.weights
                    observed_score = observed.statistic(formula, weights)
                    null_scores = null.statistic(formula, weights)
                    decision = pooled_decision(observed_score, null_scores, paper=align_to_paper)
                    self.assertEqual(observed_score, weights[0] * (1 if align_to_paper else 2))
                    np.testing.assert_array_equal(null_scores, np.repeat(0 if align_to_paper else weights[0], 19))
                    self.assertEqual(decision["p_value"], 0.05)
                    self.assertEqual(decision["reject"], align_to_paper)


if __name__ == "__main__":
    unittest.main()
