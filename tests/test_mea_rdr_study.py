"""Bounded integration uses an actual archived synthetic baseline and fresh bank."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from lott.mea import Experiment, UNRESTRICTED_ATTACKER_PROTOCOL, digest_array, run_experiment, write_json
from lott.mea_data import row_fingerprint
from lott.mea_rdr_inputs import load_verified_inputs
from lott.mea_rdr_study import run_study
from test_mea_full_pool import fixture


class StudyTests(unittest.TestCase):
    def test_bounded_verified_both_experiments(self):
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            rows, features = fixture()
            config = Experiment(protocol=UNRESTRICTED_ATTACKER_PROTOCOL, seeds=(1,),
                                sizes=(5,100), fractions=(0,.2,1), minimum_one=True,
                                test_draws=3, permutations=19, calibration_draws=19,
                                weight_resamples=3)
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                bank = root / "bank"
                bank.mkdir()
                identity = {"embedding_source":"synthetic", "dataset_rows_sha256":row_fingerprint(rows),
                            "aligned_embedding_sha256":digest_array(features)}
                np.save(bank/"aligned.npy", features)
                write_json(bank/"identity.json", identity)
                baseline = root/"baseline"
                run_experiment(rows, features, identity, config, baseline)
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
        finally:
            torch.set_num_threads(old)


if __name__ == "__main__":
    unittest.main()

