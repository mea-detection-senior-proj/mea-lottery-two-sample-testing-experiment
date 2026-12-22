import unittest

import numpy as np

from lott.mea_detector import UnsupportedDetector, sample_subsets
from lott.mea_statistics import (
    MEAN_OF_SQUARES,
    MEAN_OF_SUMS,
    SQUARED_MEANS,
    ScorePool,
    pooled_components,
    pooled_decision,
)


class StatisticsTests(unittest.TestCase):
    def test_formula_identities_and_weight_controls(self):
        scores = np.array([[4, -1, 0, 0], [-2, 1, 1, 0]])
        observed = ScorePool(scores).components()
        self.assertEqual(observed.statistic(MEAN_OF_SUMS), 1.5)
        self.assertEqual(observed.statistic(MEAN_OF_SQUARES), 11.5)
        self.assertEqual(observed.statistic(SQUARED_MEANS), 1.25)
        self.assertEqual(observed.statistic(MEAN_OF_SQUARES, weights=[2, 3, 4, 1]), 25)
        self.assertEqual(observed.statistic(SQUARED_MEANS, weights=[2, 3, 4, 1]), 3)
        self.assertEqual(observed.statistic(SQUARED_MEANS, weights=np.ones(4)), 1.25)
        with self.assertRaisesRegex(UnsupportedDetector, "weights"):
            observed.statistic(SQUARED_MEANS, weights=[-1, 1, 1, 1])

    def test_paper_standardization_does_not_change_official_statistics(self):
        scores = np.array([[4, -1, 0, 0], [-2, 1, 1, 0]])
        observed = ScorePool(scores, paper_scale=[2, 1, 3, 1]).components()
        self.assertEqual(observed.statistic(MEAN_OF_SUMS), 1.5)
        self.assertEqual(observed.statistic(MEAN_OF_SQUARES), 11.5)
        self.assertEqual(observed.statistic(SQUARED_MEANS), 6.25)

    def test_pooled_null_uses_identical_membership_for_each_formula(self):
        holdout = np.array([[1, 2, 0, -2], [-3, 1, 0, 2], [0, 2, 2, -2]])
        window = np.array([[4, -1, 0, 0], [-2, 1, 1, 0]])
        hold_pool = ScorePool(holdout)
        window_pool = ScorePool(window)
        observed, null = pooled_components(hold_pool, window_pool, rng=np.random.default_rng(55), n_permutations=19)
        indices = sample_subsets(5, 2, 19, np.random.default_rng(55))
        pseudo_windows = np.concatenate((holdout, window))[indices]
        np.testing.assert_array_equal(null.statistic(MEAN_OF_SUMS), pseudo_windows.sum(axis=2).mean(axis=1))
        np.testing.assert_array_equal(null.statistic(MEAN_OF_SQUARES), (pseudo_windows ** 2).mean(axis=1).sum(axis=1))
        np.testing.assert_array_equal(null.statistic(SQUARED_MEANS), (pseudo_windows.mean(axis=1) ** 2).sum(axis=1))
        official = pooled_decision(observed.statistic(MEAN_OF_SUMS), null.statistic(MEAN_OF_SUMS), paper=False)
        observed_mean = window.sum(axis=1).mean()
        p_value = (1 + np.count_nonzero(pseudo_windows.sum(axis=2).mean(axis=1) >= observed_mean)) / 20
        self.assertEqual(official["p_value"], p_value)
        self.assertEqual(official["reject"], p_value < 0.05)

    def test_exact_observed_membership_is_a_tie_for_all_formulas(self):
        rng = np.random.default_rng(6)
        holdout = ScorePool(rng.normal(size=(27, 4)))
        window = ScorePool(rng.normal(size=(33, 4)))

        class ObservedDraw:
            def choice(self, pool_size, size, **kwargs):
                return np.arange(pool_size - 1, pool_size - size - 1, -1)

        observed, null = pooled_components(holdout, window, rng=ObservedDraw(), n_permutations=9)
        for formula in (MEAN_OF_SUMS, MEAN_OF_SQUARES, SQUARED_MEANS):
            statistic = observed.statistic(formula)
            np.testing.assert_array_equal(null.statistic(formula), np.repeat(statistic, 9))

    def test_paper_rank_includes_observed_and_rejects_strictly(self):
        # The observed maximum is the rank-four threshold only when included.
        result = pooled_decision(4, [0, 1, 3], paper=True)
        self.assertEqual(result["threshold"], 4)
        self.assertEqual(result["threshold_rank"], 4)
        self.assertEqual(result["p_value"], 0.25)
        self.assertFalse(result["reject"])
        tied = pooled_decision(4, [0, 1, 4], paper=True, alpha=0.25)
        self.assertEqual(tied["p_value"], 0.5)
        self.assertEqual(tied["threshold"], 4)
        self.assertFalse(tied["reject"])

        # At exactly alpha the paper rank rule and upstream strict p differ.
        null = np.zeros(19)
        paper = pooled_decision(4, null, paper=True)
        official = pooled_decision(4, null, paper=False)
        self.assertEqual(paper["threshold_rank"], 19)
        self.assertEqual(paper["threshold"], 0)
        self.assertEqual(paper["p_value"], official["p_value"])
        self.assertTrue(paper["reject"])
        self.assertFalse(official["reject"])

    def test_invalid_scores_and_incompatible_pools_are_rejected(self):
        with self.assertRaisesRegex(UnsupportedDetector, "non-finite"):
            ScorePool(np.full((1, 4), np.nan))
        with self.assertRaisesRegex(UnsupportedDetector, "non-finite"):
            pooled_decision(0.0, [0.0, np.inf], paper=False)
        holdout = ScorePool(np.ones((2, 4)))
        window = ScorePool(np.ones((2, 4)), paper_scale=[2, 1, 1, 1])
        with self.assertRaisesRegex(ValueError, "same paper standardization"):
            pooled_components(holdout, window, rng=np.random.default_rng(0))


if __name__ == "__main__":
    unittest.main()
