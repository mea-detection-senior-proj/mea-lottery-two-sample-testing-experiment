"""Behavioral archive and reference-score verification for the RDR study."""
import csv
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from lott.mea import Experiment, UNRESTRICTED_ATTACKER_PROTOCOL, digest_array, run_experiment
from lott.mea_data import row_fingerprint
from lott.mea_rdr_inputs import (CONTROL_METHODS, control_records, fit_seed, load_verified_inputs,
                                 verify_calibration_draws, write_verified_inputs)
from lott.mea_detector import sample_subsets
from lott.mea import stream
from test_mea_full_pool import fixture


class VerifiedRDRTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.temp = TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.rows, cls.features = fixture(linked=True)
        cls.bank, cls.baseline = cls.root / "bank", cls.root / "baseline"
        cls.bank.mkdir()
        np.save(cls.bank / "aligned.npy", cls.features)
        cls.identity = {"encoder": "fixture", "dataset_rows_sha256": row_fingerprint(cls.rows),
                        "aligned_embedding_sha256": digest_array(cls.features)}
        (cls.bank / "identity.json").write_text(json.dumps(cls.identity), encoding="utf-8")
        config = Experiment(protocol=UNRESTRICTED_ATTACKER_PROTOCOL, seeds=(1,), sizes=(5,),
                            fractions=(0,.1,.2,1), minimum_one=True, test_draws=3,
                            permutations=19, calibration_draws=19, weight_resamples=3,
                            methods=CONTROL_METHODS)
        run_experiment(cls.rows, cls.features, cls.identity, config, cls.baseline)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()
        torch.set_num_threads(cls.threads)

    def inputs(self, rows=None):
        return load_verified_inputs(self.rows if rows is None else rows, self.bank, self.baseline,
                                    require_frozen=False)

    def test_exact_membership_and_all_four_controls(self):
        inputs = self.inputs()
        fitted = fit_seed(inputs, 1)
        self.assertTrue(inputs.evidence["bounded_fixture"])
        self.assertTrue(fitted.diagnostics["reference_fit_verified"])
        self.assertGreater(fitted.diagnostics["n_unsampled_eligible_test_rows"], 0)
        np.testing.assert_array_equal(fitted.test_indices, np.sort(np.r_[fitted.split.benign_test, fitted.split.attack_test]))
        self.assertEqual(len(fitted.test_raw), len(fitted.test_indices))
        self.assertTrue(fitted.split.audit["effective_row_purposes_disjoint"])
        self.assertGreater(fitted.split.audit["cross_label_source_overlap"]["reference_linked_attack_rows"], 0)
        fields = ("seed", "window_size", "condition", "window_id", "method", "decision")
        key = lambda row: tuple(str(row[name]) for name in fields)
        with (self.baseline / "scores.csv").open(newline="", encoding="utf-8") as f:
            archived = {key(row): row for row in csv.DictReader(f)}
        current = {key(row): row for row in control_records(inputs, fitted)}
        self.assertEqual(current.keys(), archived.keys())
        for k, row in current.items():
            expected = archived[k]
            for field in ("statistic", "p_value", "threshold"):
                if row[field] is None:
                    self.assertEqual(expected[field], "")
                else:
                    np.testing.assert_allclose(row[field], float(expected[field]), rtol=1e-10, atol=1e-10)
            self.assertEqual(str(row["reject"]), expected["reject"])
            self.assertEqual("" if row["threshold_rank"] is None else str(row["threshold_rank"]), expected["threshold_rank"])
        # The exact flag/identity equality also fixes all per-cell counts/rates.
        draws = sample_subsets(len(fitted.split.holdout), 5, inputs.config.calibration_draws, stream(1,2,5))
        verify_calibration_draws(inputs, fitted, 5, draws)
        with self.assertRaisesRegex(ValueError, "draw membership differs"):
            verify_calibration_draws(inputs, fitted, 5, draws[::-1])

    def test_scores_fit_and_holdout_independent_of_test_features(self):
        inputs = self.inputs()
        before = fit_seed(inputs, 1)
        altered = self.features.copy()
        altered[before.test_indices] *= -2
        after = fit_seed(replace(inputs, embeddings=altered), 1)
        np.testing.assert_array_equal(before.holdout_raw, after.holdout_raw)
        np.testing.assert_array_equal(before.holdout_standardized, after.holdout_standardized)
        np.testing.assert_array_equal(before.paper_scale, after.paper_scale)
        self.assertFalse(np.array_equal(before.test_raw, after.test_raw))

    def test_bad_rows_bank_lock_and_membership(self):
        with self.assertRaisesRegex(ValueError, "row identity differs"):
            self.inputs(self.rows[::-1])
        relabeled = (replace(self.rows[0], label="attack"), *self.rows[1:])
        with self.assertRaisesRegex(ValueError, "row identity differs"):
            self.inputs(relabeled)
        path = self.bank / "aligned.npy"
        original = path.read_bytes()
        try:
            changed = self.features.copy(); changed[0] += 1
            np.save(path, changed)
            with self.assertRaisesRegex(ValueError, "embedding identity differs"):
                self.inputs()
        finally:
            path.write_bytes(original)
        path = self.baseline / "lock.json"
        original = path.read_bytes()
        try:
            lock = json.loads(original); lock["settings"]["protocol"] = "other"
            path.write_text(json.dumps(lock), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "expected unrestricted"):
                self.inputs()
        finally:
            path.write_bytes(original)
        path = self.baseline / "seed_1" / "membership.npz"
        original = path.read_bytes()
        try:
            with np.load(path) as archive:
                data = {name: archive[name] for name in archive.files}
            data["train"] = data["train"][::-1]
            np.savez_compressed(path, **data)
            with self.assertRaisesRegex(ValueError, "ordered canonical membership differs"):
                self.inputs()
            data["train"] = data["train"][::-1]
            data["windows_0"][0, 0] = data["windows_0"][0, 1]
            np.savez_compressed(path, **data)
            with self.assertRaisesRegex(ValueError, "ordered canonical membership differs"):
                self.inputs()
        finally:
            path.write_bytes(original)

    def test_new_evidence_only(self):
        inputs = self.inputs()
        output = self.root / "evidence-run"
        evidence = write_verified_inputs(inputs, output)
        self.assertTrue((evidence / "seed_1" / "membership.npz").is_file())
        with self.assertRaises(FileExistsError):
            write_verified_inputs(inputs, output)
        with self.assertRaisesRegex(ValueError, "must not overlap"):
            write_verified_inputs(inputs, self.baseline / "new")


if __name__ == "__main__":
    unittest.main()
