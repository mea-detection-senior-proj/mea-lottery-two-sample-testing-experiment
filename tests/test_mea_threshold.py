import unittest
from dataclasses import FrozenInstanceError

import numpy as np

from lott.mea_detector import UnsupportedDetector
from lott.mea_statistics import MEAN_OF_SUMS, SQUARED_MEANS, ScorePool, pooled_decision
from lott.mea_threshold import fit_threshold


class FixedThresholdTests(unittest.TestCase):
    def test_benign_quantile_and_strict_decision(self):
        threshold = fit_threshold(np.arange(22))
        self.assertEqual(threshold.threshold, 20)
        self.assertEqual(threshold.calibration_exceedance, 1 / 22)
        self.assertEqual(threshold.draw_count, 22)
        self.assertEqual(threshold.alpha, 0.05)
        self.assertEqual(
            threshold.decide(threshold.threshold),
            {
                "statistic": threshold.threshold,
                "p_value": None,
                "reject": False,
                "threshold": threshold.threshold,
                "threshold_rank": None,
            },
        )
        self.assertTrue(threshold.decide(21)["reject"])

    def test_threshold_is_frozen_and_calibration_ties_are_conservative(self):
        calibration = np.array([0.0] + [4.0] * 19)
        threshold = fit_threshold(calibration)
        calibration[:] = 99.0
        with self.assertRaises(FrozenInstanceError):
            threshold.threshold = 99
        self.assertEqual(threshold.calibration_exceedance, 0.0)
        self.assertFalse(threshold.decide(4)["reject"])
        self.assertTrue(threshold.decide(99)["reject"])
        self.assertEqual(threshold.decide(0)["threshold"], 4.0)

    def test_fixed_and_pooled_decisions_keep_the_observed_formula(self):
        calibration = ScorePool(np.array([[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]]))
        memberships = np.array([[0, 1], [1, 2], [0, 2]])
        window = ScorePool(np.array([[2, -1, 1, 0], [2, -1, -1, 0]]))
        for formula in (MEAN_OF_SUMS, SQUARED_MEANS):
            with self.subTest(formula=formula):
                calibration_stats = calibration.components(memberships).statistic(formula)
                threshold = fit_threshold(calibration_stats)
                statistic = window.components().statistic(formula)
                fixed = threshold.decide(statistic)
                pooled = pooled_decision(statistic, [0, 0, 0], paper=formula == SQUARED_MEANS)
                self.assertEqual(fixed["statistic"], pooled["statistic"])
                self.assertIsNone(fixed["p_value"])
                self.assertEqual(pooled["p_value"], 0.25)
                self.assertTrue(fixed["reject"])
                self.assertFalse(pooled["reject"])

    def test_invalid_statistics_are_reported(self):
        with self.assertRaisesRegex(UnsupportedDetector, "at least one"):
            fit_threshold([])
        with self.assertRaisesRegex(UnsupportedDetector, "non-finite benign"):
            fit_threshold([0.0, np.nan])
        with self.assertRaisesRegex(UnsupportedDetector, "non-finite evaluation"):
            fit_threshold([0.0, 1.0]).decide(np.inf)
        with self.assertRaisesRegex(ValueError, "alpha"):
            fit_threshold([0.0, 1.0], alpha=1.0)


if __name__ == "__main__":
    unittest.main()
