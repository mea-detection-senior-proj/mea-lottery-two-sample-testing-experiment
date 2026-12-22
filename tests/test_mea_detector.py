import unittest

import numpy as np
import torch

from lott import LoTT
from lott.mea_detector import ReferenceDetector, UnsupportedDetector, sample_subsets
from lott.mea_statistics import MEAN_OF_SUMS, ScorePool, pooled_components, pooled_decision


def official_decision(holdout, window, *, rng, n_permutations):
    observed, null = pooled_components(ScorePool(holdout), ScorePool(window),
                                       rng=rng, n_permutations=n_permutations)
    return pooled_decision(observed.statistic(MEAN_OF_SUMS), null.statistic(MEAN_OF_SUMS), paper=False)


class ReferenceDetectorTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(54)
        self.train = rng.normal(size=(45, 7))
        self.calibration = rng.normal(size=(15, 7))
        self.holdout = rng.normal(size=(19, 7))
        self.test = rng.normal(size=(9, 7))

    def test_upstream_geometry_and_unweighted_statistic(self):
        upstream = LoTT(n_permutations=7)
        upstream.fit(
            torch.tensor(self.train), torch.tensor(self.calibration), torch.tensor(self.holdout)
        )
        detector = ReferenceDetector.fit(self.train, self.calibration)
        decisions = official_decision(
            detector.score(self.holdout),
            detector.score(self.test),
            rng=np.random.default_rng(6),
            n_permutations=7,
        )
        self.assertAlmostEqual(decisions["statistic"], upstream.test(torch.tensor(self.test))["statistic"])
        np.testing.assert_allclose(detector.score(self.calibration).mean(axis=0), 0, atol=1e-13)
        np.testing.assert_allclose(detector.score(self.calibration).std(axis=0), 1, atol=1e-8)
        self.assertEqual(detector.diagnostics["landmarks"], 0)
        self.assertEqual(detector.diagnostics["knn_k"], 5)
        self.assertEqual(detector.diagnostics["lof_k"], 20)

    def test_degenerate_inputs_and_calibration_are_reported(self):
        with self.assertRaisesRegex(UnsupportedDetector, "at least 21 rows"):
            ReferenceDetector.fit(self.train[:20], self.calibration)
        with self.assertRaisesRegex(UnsupportedDetector, "bandwidth"):
            ReferenceDetector.fit(np.zeros_like(self.train), self.calibration)
        with self.assertRaisesRegex(UnsupportedDetector, "non-finite"):
            ReferenceDetector.fit(self.train, self.calibration * np.inf)
        with self.assertRaisesRegex(UnsupportedDetector, "near-zero calibration") as result:
            ReferenceDetector.fit(self.train, np.repeat(self.calibration[:1], 10, axis=0))
        self.assertEqual(result.exception.diagnostics["duplicate_calibration_embeddings"], 9)

    def test_singular_covariance_is_regularized(self):
        train = self.train[:, :2].repeat(3, axis=1)
        calibration = self.calibration[:, :2].repeat(3, axis=1)
        detector = ReferenceDetector.fit(train, calibration)
        self.assertTrue(np.isfinite(detector.score(calibration)).all())
        self.assertEqual(detector.diagnostics["covariance_inverse_rank"], 6)
        self.assertGreater(detector.diagnostics["covariance_inverse_condition_retained"], 1e4)


class OfficialPermutationTests(unittest.TestCase):
    def test_mean_of_sums_identity_and_subset_shape(self):
        observed = np.array([[4, -1, 0, 0], [-2, 1, 1, 0]])
        self.assertEqual(ScorePool(observed).components().statistic(MEAN_OF_SUMS), 1.5)
        subsets = sample_subsets(12, 4, 7, np.random.default_rng(56))
        self.assertEqual(subsets.shape, (7, 4))
        self.assertTrue(np.all(np.diff(subsets, axis=1) > 0))
        np.testing.assert_array_equal(subsets, sample_subsets(12, 4, 7, np.random.default_rng(56)))

    def test_pooled_observed_ties_are_counted(self):
        # A one-row test against one holdout samples both values with this seed.
        holdout = np.zeros((1, 4))
        observed = np.ones((1, 4))
        result = official_decision(holdout, observed, rng=np.random.default_rng(56), n_permutations=7)
        counts = sample_subsets(2, 1, 7, np.random.default_rng(56))
        self.assertGreater(np.count_nonzero(counts == 1), 0)
        self.assertGreater(np.count_nonzero(counts == 0), 0)
        self.assertEqual(result["p_value"], (1 + np.count_nonzero(counts == 1)) / 8)
        self.assertEqual(result["statistic"], 4)
        tied = official_decision(observed, observed, rng=np.random.default_rng(7), n_permutations=7)
        self.assertEqual(tied["p_value"], 1)
        self.assertFalse(tied["reject"])

    def test_strict_p_value_boundary(self):
        class NullDraw:
            def choice(self, *args, **kwargs):
                return [0]

        holdout = np.zeros((1, 4))
        observed = np.ones((1, 4))
        boundary = official_decision(holdout, observed, rng=NullDraw(), n_permutations=19)
        self.assertEqual(boundary["p_value"], 0.05)
        self.assertFalse(boundary["reject"])
        self.assertTrue(official_decision(holdout, observed, rng=NullDraw(), n_permutations=20)["reject"])


if __name__ == "__main__":
    unittest.main()
