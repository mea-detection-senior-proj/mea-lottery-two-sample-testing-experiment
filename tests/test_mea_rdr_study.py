"""Bounded integration uses an actual archived synthetic baseline and fresh bank."""
from pathlib import Path
import tempfile
import unittest
import json

import numpy as np
import torch

from lott.mea import Experiment, UNRESTRICTED_ATTACKER_PROTOCOL, digest_array, run_experiment, write_json
from lott.mea_backend_parity import compare_csv
from lott.mea_data import row_fingerprint
from lott.mea_execution import EXACT_BLOCKWISE, FULL_MATRIX, Execution
from lott.mea_rdr_inputs import load_verified_inputs
from lott.mea_rdr_study import run_study
from test_mea_full_pool import fixture


class StudyTests(unittest.TestCase):
    def test_bounded_verified_both_experiments(self):
        with tempfile.TemporaryDirectory() as temp:
            root = self._check_bounded_study(root=Path(temp))
            for folder, filename in (("baseline", "lock.json"), ("study", "study_lock.json")):
                lock = json.loads((root / folder / filename).read_text(encoding="utf-8"))
                self.assertEqual(lock["execution"]["declared"]["backend"], EXACT_BLOCKWISE)
                self.assertEqual(lock["execution"]["declared"]["fit_rows"], 1152)

    def test_bounded_blockwise_baseline_and_study(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            control = self._check_bounded_study(Execution(FULL_MATRIX), root=root / "control")
            candidate = self._check_bounded_study(
                Execution(EXACT_BLOCKWISE, fit_rows=7, selection_values=17), root=root / "candidate",
            )
            evidence = {"records": 0, "max_absolute_deviation": 0., "max_relative_deviation": 0.}
            for relative in ("baseline/scores.csv", "baseline/availability.csv", "baseline/per_seed.csv",
                             "study/ablation/seed_1/scores.csv", "study/ablation/seed_1/availability.csv",
                             "study/per_seed.csv", "study/minimum_windows.csv",
                             "study/analysis/seed_1/query_scores.csv"):
                compare_csv(control / relative, candidate / relative, evidence)

    def _check_bounded_study(self, execution=None, *, root=None):
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            rows, features = fixture()
            config = Experiment(protocol=UNRESTRICTED_ATTACKER_PROTOCOL, seeds=(1,),
                                sizes=(5,100), fractions=(0,.2,1), minimum_one=True,
                                test_draws=3, permutations=19, calibration_draws=19,
                                weight_resamples=3)
            with tempfile.TemporaryDirectory() as temp:
                root = root or Path(temp)
                bank = root / "bank"
                bank.mkdir(parents=True)
                identity = {"embedding_source":"synthetic", "dataset_rows_sha256":row_fingerprint(rows),
                            "aligned_embedding_sha256":digest_array(features)}
                np.save(bank/"aligned.npy", features)
                write_json(bank/"identity.json", identity)
                baseline = root/"baseline"
                run_experiment(rows, features, identity, config, baseline, execution=execution)
                inputs = load_verified_inputs(rows, bank, baseline, require_frozen=False)
                forbidden = baseline / "forbidden"
                with self.assertRaises(ValueError):
                    run_study(inputs, forbidden)
                self.assertFalse(forbidden.exists())
                output = root/"study"
                evidence = run_study(inputs, output)
                self.assertTrue(evidence["verified"])
                self.assertGreater(evidence["score_records"],0)
                self.assertTrue((output/"REPORT.md").is_file())
                self.assertTrue((output/"analysis"/"REPORT.md").is_file())
                with self.assertRaises(FileExistsError):
                    run_study(inputs, output)
                return root
        finally:
            torch.set_num_threads(old)


if __name__ == "__main__":
    unittest.main()

