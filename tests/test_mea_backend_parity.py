from pathlib import Path
import tempfile
import unittest

from lott.mea_backend_parity import compare_csv, compare_json


class ParityTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.evidence = {"records": 0, "max_absolute_deviation": 0., "max_relative_deviation": 0.}

    def compare(self, control, candidate):
        old = self.root / "before.csv"
        new = self.root / "after.csv"
        header = "seed,window_id,statistic,threshold_rank,reject,tpr\n"
        old.write_text(header + control, encoding="utf-8")
        new.write_text(header + candidate, encoding="utf-8")
        return compare_csv(old, new, self.evidence)

    def test_within_tolerance_does_not_waive_discrete_checks(self):
        before = "1,2,0.10000000001,95,True,0.9\n"
        self.assertEqual(self.compare(before, "1,2,0.10000000002,95,True,0.9\n"), 1)
        self.assertGreater(self.evidence["max_absolute_deviation"], 0)
        for after, field in (
            ("1,2,0.10000000002,95,False,0.9\n", "reject"),
            ("1,2,0.10000000002,96,True,0.9\n", "threshold_rank"),
            ("1,2,0.10000000002,95,True,0.90000000001\n", "tpr"),
            ("1,3,0.10000000002,95,True,0.9\n", "window_id"),
            ("1,2,0.10000000100,95,True,0.9\n", "statistic"),
            ("", "record count"),
            (before + before, "record count"),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                self.compare(before, after)

    def test_historical_diagnostic_structure_is_strict(self):
        before = {"bandwidth": 1.0, "draws": ["hash"], "count": 5}
        compare_json(before, {**before, "bandwidth": 1 + 1e-11}, "seed 1", self.evidence)
        for changed in ({"draws": ["different"]}, {"count": 6}, {"extra": True}, {"bandwidth": 1.01}):
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "seed 1"):
                compare_json(before, {**before, **changed}, "seed 1", self.evidence)


if __name__ == "__main__":
    unittest.main()
