"""Controlled report invariants independent of the costly full run."""
import unittest

from lott.mea_rdr_report import verify_controls, minimum_windows, equal_value


class ReportTests(unittest.TestCase):
    def test_control_exact_and_tolerant_fields(self):
        current = dict(seed=1, window_size=20, condition="0", method="all-four:mean-of-sums",
                       subset="all-four", formula="mean-of-sums", baseline_method="official-lott-unweighted", decision="pooled-permutation",
                       window_id=0, protocol="test", attack_count=0, requested_fraction=0, actual_fraction=0,
                       statistic=1., reject=False, p_value=.1, threshold=None, threshold_rank=None)
        old = {**current, "method": "official-lott-unweighted", "statistic": 1+1e-12}
        self.assertEqual(verify_controls([current], [old], window=True), 1)
        for change in ({"statistic":float("nan")}, {"reject":True}, {"window_id":1},
                       {"decision":"fixed-benign-percentile"}, {"formula":"mean-of-squares"}):
            with self.assertRaises(ValueError):
                verify_controls([{**current, **change}], [old], window=True)
        self.assertFalse(equal_value(float("inf"), float("inf"), True))

    def test_minimum_requires_common_size(self):
        rows = []
        for seed in (1,20,42):
            for size in (20,50,100):
                rows.append(dict(seed=seed, window_size=size, condition="0.05", method="x", decision="y",
                                 subset="all-four", formula="mean-of-sums", supported=size!=100,
                                 tpr=.95 if size != 100 else None, fpr=.05 if size != 100 else None,
                                 passed_target=(size == 20 if seed==1 else size==50)))
        result = minimum_windows(rows, (1,20,42))
        all_seed = next(r for r in result if r["seed"]=="all")
        self.assertEqual(all_seed["status"], "not reached")
        for r in rows:
            if r["window_size"]==50: r["passed_target"]=True
        self.assertEqual(minimum_windows(rows, (1,20,42))[-1]["minimum_window"],50)
        for r in rows: r["supported"]=False
        self.assertEqual(minimum_windows(rows, (1,20,42))[-1]["status"],"unavailable")


if __name__ == "__main__":
    unittest.main()

