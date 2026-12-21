import csv
import json
from pathlib import Path
import tempfile
import unittest

from lott.mea import write_csv
from lott.mea_report import AVAILABILITY_FIELDS, generate_report, summarize_rates


def case(seed, size, condition, *, fpr, tpr=None, reason="", protocol="reference-test"):
    nominal = 0.05 if condition == "0.05" else 0.0
    count = int(size * nominal)
    actual_rate = tpr if count else fpr
    return {
        "protocol": protocol,
        "method": "paper-lottery-equal",
        "decision": "fixed-benign-percentile",
        "condition": condition,
        "seed": seed,
        "window_size": size,
        "requested_fraction": nominal,
        "attack_count": count,
        "actual_fraction": count / size,
        "supported": not reason,
        "reason": reason,
        "draws": 0 if reason else 200,
        "rejects": 0 if reason else round(200 * actual_rate),
        "fpr": fpr,
        "tpr": tpr,
    }


class ReportTests(unittest.TestCase):
    def test_minimum_budget_uses_both_targets_and_requires_all_seeds(self):
        seeds = (1, 20, 42)
        outcomes = [
            case(1, 200, "0.05", fpr=.04, tpr=.90),
            case(20, 200, "0.05", fpr=.06, tpr=.90),
            case(42, 200, "0.05", fpr=.05, tpr=.90),
            *(case(seed, 500, "0.05", fpr=.05, tpr=.95) for seed in seeds),
            *(case(seed, 1500, "0.05", fpr=.04, reason="calibration capacity") for seed in seeds),
        ]
        cells, minima = summarize_rates(outcomes, seeds)
        self.assertEqual(cells[0]["fpr_seed_count"], 3)
        self.assertAlmostEqual(cells[0]["sd_fpr"], .01)
        self.assertEqual(cells[0]["tpr_seed_count"], 3)
        self.assertEqual(cells[0]["passing_seeds"], 2)
        self.assertEqual(cells[-1]["supported_seed_count"], 0)
        self.assertEqual(cells[-1]["tpr_seed_count"], 0)
        self.assertIn("seed 42: calibration capacity", cells[-1]["unavailable_reasons"])
        by_seed = {row["seed"]: row for row in minima}
        self.assertEqual(by_seed[1]["minimum_window_size"], 200)
        self.assertEqual(by_seed[20]["minimum_window_size"], 500)
        self.assertEqual(by_seed["all"]["minimum_window_size"], 500)
        self.assertEqual(by_seed["all"]["unavailable_sizes"], "1500")

    def test_no_success_and_missing_common_budget_remain_visible(self):
        inadequate = [case(seed, 200, "0.05", fpr=.04, tpr=.85) for seed in (1, 20, 42)]
        _, all_seed_results = summarize_rates(inadequate, (1, 20, 42))
        self.assertEqual(all_seed_results[-1]["status"], "not_reached")
        _, partial_results = summarize_rates(inadequate[:-1], (1, 20, 42))
        self.assertEqual(partial_results[-2]["status"], "unavailable")
        self.assertEqual(partial_results[-1]["status"], "unavailable")
        self.assertIsNone(partial_results[-1]["minimum_window_size"])

    def test_report_reads_resolved_artifacts_and_keeps_extra_protocol_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "seed_1").mkdir()
            (run / "lock.json").write_text(json.dumps({
                "settings": {"protocol": "reference-test", "seeds": [1], "test_draws": 200, "alpha": .05},
                "methods": [{"name": "paper-lottery-equal", "formula": "squared-means",
                             "weighting": "equal", "upstream": "Section 4.3"}],
                "decision_rules": {"fixed-benign-percentile": "higher empirical quantile"},
            }), encoding="utf-8")
            (run / "timing.json").write_text(
                json.dumps({"seeds": {"1": {"total_seconds": 1.25}}, "total_seconds": 1.50}), encoding="utf-8"
            )
            (run / "seed_1" / "detector.json").write_text(json.dumps({"fixed_calibration": {
                "200": {"methods": {"paper-lottery-equal": {
                    "threshold": 1.25, "calibration_exceedance": .048, "draw_count": 500,
                }}}
            }}), encoding="utf-8")
            rates = [case(1, 200, "0", fpr=.04), case(1, 200, "0.05", fpr=.04, tpr=.90)]
            write_csv(run / "per_seed.csv", rates)
            availability = [{key: row[key] for key in AVAILABILITY_FIELDS} for row in rates]
            write_csv(run / "availability.csv", availability)
            extra = [
                {**row, "protocol": "verified-matched-source", "method": "rbf"} for row in rates
            ]
            output = generate_report(run, extra_rates=extra, comparison_notes=["Shared locked windows."])
            self.assertEqual(output, run / "report")
            report = (output / "REPORT.md").read_text(encoding="utf-8")
            self.assertIn("Shared locked windows.", report)
            self.assertIn("verified-matched-source", report)
            self.assertIn("reference-test", report)
            self.assertIn("90.00%", report)
            self.assertTrue((output / "measured_fpr.png").stat().st_size)
            self.assertTrue((output / "measured_tpr.png").stat().st_size)
            with (output / "fixed_calibration.csv").open(encoding="utf-8", newline="") as stream:
                self.assertEqual(next(csv.DictReader(stream))["calibration_exceedance"], "0.048")
            with (output / "cells.csv").open(encoding="utf-8", newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 4)


if __name__ == "__main__":
    unittest.main()
