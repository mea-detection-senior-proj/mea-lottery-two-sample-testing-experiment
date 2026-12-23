"""Behavioral tests for query-level, not window-level, RDR diagnostics."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from lott.mea_data import Split, TrafficRow, WindowCell
from lott.mea_detector import RDR_NAMES
from lott.mea_rdr_analysis import analyze_seed, correlations, query_metrics, summarize_analysis


class QueryMetricsTests(unittest.TestCase):
    def test_orientation_prevalence_and_ties(self):
        result = query_metrics([0, 1], [2, 3, 4], [0, 1])
        self.assertEqual(result["auroc"], 1.0)
        self.assertEqual(result["ap"], 1.0)
        self.assertEqual(result["prevalence"], 0.6)
        self.assertEqual(result["ap_no_skill"], 0.6)
        self.assertEqual(result["benign_count"], 2)
        self.assertEqual(result["attack_count"], 3)
        self.assertGreater(result["mean_shift"], 0)
        reversed_result = query_metrics([2, 3], [0, 1], [0, 1])
        self.assertEqual(reversed_result["auroc"], 0.0)
        self.assertLess(reversed_result["mean_shift"], 0)
        self.assertLess(reversed_result["ap"], reversed_result["prevalence"])
        overlap = query_metrics([0, 1], [1, 2], [0, 1])
        self.assertEqual(overlap["auroc"], .875)
        tied = query_metrics([1, 1], [1, 1, 1], [0, 1])
        self.assertEqual(tied["auroc"], 0.5)
        self.assertEqual(tied["ap"], 0.6)
        self.assertTrue(tied["all_evaluation_scores_tied"])

    def test_frozen_threshold_strict_ties_and_counts(self):
        holdout = list(range(20))
        result = query_metrics([18, 19, 20, 21], [18, 19, 22], holdout)
        self.assertEqual(result["threshold"], 19)
        self.assertEqual(result["holdout_rejects"], 0)
        self.assertEqual(result["benign_rejects"], 2)
        self.assertEqual(result["attack_rejects"], 1)
        self.assertEqual(result["fpr"], 2 / 4)
        self.assertEqual(result["tpr"], 1 / 3)
        changed = query_metrics([100, 101, 102], [0], holdout)
        swapped = query_metrics([18, 19, 22], [18, 19, 20, 21], holdout)
        self.assertEqual(changed["threshold"], result["threshold"])
        self.assertEqual(swapped["threshold"], result["threshold"])

    def test_unavailable_reasons(self):
        result = query_metrics([1, np.nan], [3], [0, 1])
        self.assertIsNone(result["auroc"])
        self.assertIsNone(result["fpr"])
        self.assertIn("non-finite", result["rank_reason"])
        self.assertEqual(result["benign_count"], 2)
        self.assertEqual(result["benign_finite_count"], 1)
        self.assertEqual(result["tpr"], 1)
        absent = query_metrics([], [1], [0, 1])
        self.assertIsNone(absent["auroc"])
        self.assertIsNone(absent["fpr"])
        self.assertIn("empty", absent["rank_reason"])
        no_holdout = query_metrics([1], [2], [])
        self.assertEqual(no_holdout["auroc"], 1)
        self.assertIsNone(no_holdout["threshold"])
        self.assertIsNone(no_holdout["tpr"])
        self.assertIn("empty", no_holdout["threshold_reason"])

    def test_within_class_correlations_undefined_and_tied(self):
        values = np.array([[1, 1, 3, 1], [2, 1, 2, 1], [2, 1, 2, 2], [3, 1, 1, 3]])
        records = correlations(values, 1, "benign")
        self.assertEqual(len(records), 32)
        by_key = {(r["method"], r["family_x"], r["family_y"]): r for r in records}
        for method in ("Pearson", "Spearman"):
            reverse = by_key[method, RDR_NAMES[0], RDR_NAMES[2]]
            self.assertAlmostEqual(reverse["correlation"], -1)
            undefined = by_key[method, RDR_NAMES[0], RDR_NAMES[1]]
            self.assertIsNone(undefined["correlation"])
            self.assertIn("constant", undefined["reason"])
        values[0, 3] = 1
        bad = values.astype(float)
        bad[0, 3] = np.inf
        self.assertTrue(all(r["correlation"] is None and r["reason"] for r in
                            correlations(bad, 20, "attack") if r["family_y"] == RDR_NAMES[3]))


class AnalysisReportTests(unittest.TestCase):
    def fixture(self, seed=1):
        rows = tuple(TrafficRow(f"row-{i}", i, f"query {i}",
                                "benign" if i < 7 else "attack") for i in range(11))
        split = Split(np.array([0]), np.array([1]), np.array([2, 3]),
                      np.array([6, 4, 5]), np.array([10, 7, 8, 9]), {})
        # Row 6 and attack rows 9/10 never appear in a window.
        cells = (WindowCell(2, "0", 0., 0, 0., np.array([[4, 5], [4, 5]]), None),
                 WindowCell(2, "0.5", .5, 1, .5, np.array([[4, 7], [4, 8]]), None))
        raw = np.array([[1, 4, 0, 1], [2, 3, 0, 1], [3, 2, 0, 1],
                        [4, 1, 0, 1], [5, 0, 0, 1], [6, -1, 0, 1], [7, -2, 0, 1]], dtype=float)
        hold = np.array([[0, 3, 0, 1], [3, 0, 0, 1]], dtype=float)
        inputs = SimpleNamespace(rows=rows, config=SimpleNamespace(alpha=.05))
        fitted = SimpleNamespace(seed=seed, split=split, cells=cells,
                                 test_indices=np.arange(4, 11), test_raw=raw,
                                 test_standardized=raw - 2, holdout_raw=hold,
                                 holdout_standardized=hold - 2, paper_scale=np.full(4, .9))
        return inputs, fitted

    def test_end_to_end_unique_rows_and_seed_summary(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "analysis"
            for seed in (1, 20):
                inputs, fitted = self.fixture(seed)
                analyze_seed(inputs, fitted, output)
                seed_dir = output / f"seed_{seed}"
                with (seed_dir / "query_scores.csv").open(encoding="utf-8") as handle:
                    scores = list(csv.DictReader(handle))
                self.assertEqual(len(scores), 7 * 4)
                self.assertEqual({int(row["row_position"]) for row in scores}, set(range(4, 11)))
                self.assertEqual(len({(r["row_position"], r["family"]) for r in scores}), len(scores))
                with (seed_dir / "holdout_scores.csv").open(encoding="utf-8") as handle:
                    self.assertEqual({int(row["row_position"]) for row in csv.DictReader(handle)}, {2, 3})
                self.assertTrue((seed_dir / "score_distributions.png").stat().st_size > 0)
                self.assertTrue((seed_dir / "correlations.png").stat().st_size > 0)
            summary = summarize_analysis(output, expected_seeds=(1, 20))
            self.assertEqual(len(summary), 12)
            me = next(x for x in summary if x["family"] == "ME" and x["scale"] == "raw")
            self.assertEqual(me["seed_count"], 2)
            self.assertEqual(me["auroc_n"], 2)
            self.assertEqual(me["auroc_mean"], 1)
            self.assertEqual(me["auroc_std"], 0)
            self.assertAlmostEqual(me["prevalence_mean"], 4 / 7)
            inventory = json.loads((output / "inventory.json").read_text())
            self.assertEqual([r["unique_test_rows"] for r in inventory], [7, 7])
            report = (output / "REPORT.md").read_text(encoding="utf-8")
            self.assertIn("source-overlapping", report)
            self.assertIn("not trapezoidal", report)
            self.assertIn("not a mixed-window fraction", report)
            with self.assertRaises(FileExistsError):
                summarize_analysis(output, expected_seeds=(1, 20))
            with self.assertRaises(FileExistsError):
                analyze_seed(inputs, fitted, output)

    def test_reject_missing_duplicate_reordered_rows_and_label_errors(self):
        with TemporaryDirectory() as tmp:
            for positions in ([4, 5, 5, 7, 8, 9, 10], [4, 5, 7, 8, 9, 10],
                              [5, 4, 6, 7, 8, 9, 10]):
                inputs, fitted = self.fixture()
                fitted.test_indices = np.array(positions)
                with self.assertRaisesRegex(ValueError, "exactly once"):
                    analyze_seed(inputs, fitted, tmp)
            inputs, fitted = self.fixture()
            rows = list(inputs.rows)
            rows[7] = TrafficRow("row-7", 7, "query 7", "benign")
            inputs.rows = tuple(rows)
            with self.assertRaisesRegex(ValueError, "row label"):
                analyze_seed(inputs, fitted, tmp)
            with self.assertRaisesRegex(ValueError, "seed coverage"):
                summarize_analysis(tmp, expected_seeds=(1, 20))


if __name__ == "__main__":
    unittest.main()
