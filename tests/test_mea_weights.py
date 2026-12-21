"""Deterministic weighting checks against the official upstream computation."""

import json
import unittest

import numpy as np

from lott.mea_weights import (
    OFFICIAL_WEIGHT_STREAM,
    PERTURBATION_STREAM,
    WEIGHT_EPSILON,
    official_weights,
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


if __name__ == "__main__":
    unittest.main()
