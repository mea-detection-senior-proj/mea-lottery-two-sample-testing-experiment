"""Canonical controlled comparison of isolated and unrestricted runs."""
from dataclasses import replace
import csv
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lott.mea import (FULL_ATTACKER_PROTOCOL, UNRESTRICTED_ATTACKER_PROTOCOL,
                      Experiment, digest_array, run_experiment)
from lott.mea_data import row_fingerprint
from lott.mea_full_pool_report import compare_runs as strict_compare
from lott import mea_unrestricted_report
from lott.mea_unrestricted_report import compare_runs, fresh_pair
from test_mea_full_pool import fixture


def records(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class UnrestrictedComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.temp = TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.rows, cls.features = fixture(linked=True)
        cls.bank = cls.root / "bank"
        cls.bank.mkdir()
        np.save(cls.bank / "aligned.npy", cls.features)
        cls.identity = {"encoder":"fixture", "dataset_rows_sha256":row_fingerprint(cls.rows),
                        "aligned_embedding_sha256":digest_array(cls.features)}
        (cls.bank / "identity.json").write_text(json.dumps(cls.identity), encoding="utf-8")
        cls.config = Experiment(protocol=FULL_ATTACKER_PROTOCOL, seeds=(1,20,42), sizes=(5,100),
            fractions=(0,.1,.2,1), minimum_one=True, test_draws=3, permutations=19,
            calibration_draws=19, weight_resamples=3)
        cls.old, cls.new = cls.root / "isolated", cls.root / "unrestricted"
        for config, output in ((cls.config,cls.old),(replace(cls.config,protocol=UNRESTRICTED_ATTACKER_PROTOCOL),cls.new)):
            run_experiment(cls.rows,cls.features,cls.identity,config,output)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()
        torch.set_num_threads(cls.threads)

    def compare(self, output, *, rows=None):
        return compare_runs(self.old,self.new,rows=self.rows if rows is None else rows,
                            bank_directory=self.bank,output=self.root/output)

    def test_controlled_coverage_availability_rates_and_endpoints(self):
        result=self.compare("comparison")
        verification=json.loads((result/"verification.json").read_text())
        self.assertTrue(verification["controlled"] and verification["exact_fpr_counts"] and verification["report_complete"])
        self.assertEqual(verification["comparison_source_sha256"], sha256(Path(mea_unrestricted_report.__file__).read_bytes()).hexdigest())
        pools=records(result/"pool_counts.csv")
        for p in pools:
            self.assertEqual(int(p["unrestricted_eligible_attack_rows"]),360)
            self.assertEqual(int(p["newly_eligible_attack_rows"]),360-int(p["isolated_eligible_attack_rows"]))
            self.assertEqual(p["added_benign_linked_attack_rows"],p["newly_eligible_attack_rows"])
            self.assertEqual(int(p["unrestricted_evaluated_unique_attack_rows"])+int(p["unrestricted_never_evaluated_attack_rows"]),360)
        comparison=records(result/"per_seed_comparison.csv")
        self.assertEqual(len(comparison),3*2*5*7*2)
        self.assertTrue(all(r["isolated_fpr"]==r["unrestricted_fpr"] for r in comparison))
        self.assertTrue(all(r["isolated_fpr_draws"]==r["unrestricted_fpr_draws"] and r["isolated_fpr_rejects"]==r["unrestricted_fpr_rejects"] for r in comparison))
        gained=records(result/"newly_supported.csv")
        self.assertTrue(gained)
        self.assertTrue(all(r["isolated_tpr"]=="" and r["delta_tpr"]=="" and r["isolated_draws"]=="0" for r in gained))
        weighted=[r for r in comparison if r["window_size"]=="100" and r["condition"]=="1" and r["method"]=="paper-lottery-precision"]
        self.assertTrue(all(r["support_status"]=="still_unavailable" and r["unrestricted_weight_capacity"]=="False" and r["unrestricted_attacker_capacity"]=="True" for r in weighted))
        minima=records(result/"minimum_windows.csv")
        common=records(result/"minimum_common_windows.csv")
        self.assertEqual(len(minima),len(common))
        for endpoint in minima:
            if endpoint["seed"]=="all" and endpoint["status"]=="reached":
                prefix="isolated" if endpoint["protocol"]==FULL_ATTACKER_PROTOCOL else "unrestricted"
                cells=[r for r in comparison if all(r[k]==endpoint[k] for k in ("condition","method","decision")) and r["window_size"]==endpoint["minimum_window_size"]]
                self.assertEqual(len(cells),3)
                self.assertTrue(all(r[f"{prefix}_passed"]=="True" for r in cells))
        report=(result/"REPORT.md").read_text(encoding="utf-8")
        self.assertIn("not a paired mixed-window contrast",report)
        self.assertIn("source-overlapping",report)
        for name in ("attacker_coverage.png","tpr_comparison.png","unchanged_fpr.png"):
            self.assertGreater((result/name).stat().st_size,100)
        with self.assertRaises(FileExistsError): self.compare("comparison")
        with self.assertRaisesRegex(ValueError,"expected protocol"):
            strict_compare(self.old,self.new,output=self.root/"strict-rejected")

    def test_tampered_inputs_audit_diagnostics_and_scores_are_unverified(self):
        changes=[
            ("lock.json",lambda x: x.replace('"encoder": "fixture"','"encoder": "tampered"'),"identity differs"),
            ("seed_1/split_audit.json",lambda x: x.replace('"omitted_retained_attack_rows": 0','"omitted_retained_attack_rows": 1'),"audit differs"),
            ("seed_1/detector.json",lambda x:x.replace('"bandwidth":','"other_bandwidth":'),"diagnostics differ"),
            ("scores.csv",lambda x:"\n".join(x.splitlines()[:-1]),"outcomes disagree"),
        ]
        for i,(name,change,reason) in enumerate(changes):
            path=self.new/name
            original=path.read_bytes()
            try:
                transformed=change(original.decode("utf-8")); self.assertNotEqual(transformed,original.decode("utf-8"))
                path.write_text(transformed,encoding="utf-8")
                with self.assertRaisesRegex(ValueError,reason): self.compare(f"unverified-{i}")
                evidence=json.loads((self.root/f"unverified-{i}"/"verification.json").read_text())
                self.assertFalse(evidence["controlled"])
                self.assertTrue(evidence["fresh_pair_recommended"])
                self.assertFalse(evidence["report_complete"])
            finally: path.write_bytes(original)
        with self.assertRaisesRegex(ValueError,"row identity differs"):
            self.compare("swapped-rows",rows=self.rows[::-1])

    def test_changed_ordered_benign_membership_and_missing_rate_rejected(self):
        path = self.new / "seed_1/membership.npz"
        original = path.read_bytes()
        try:
            with np.load(path, allow_pickle=False) as stored:
                arrays = {name: stored[name] for name in stored.files}
            arrays["benign_test"] = arrays["benign_test"][::-1]
            np.savez_compressed(path, **arrays)
            with self.assertRaisesRegex(ValueError, "ordered canonical membership differs"):
                self.compare("changed-benign-order")
        finally:
            path.write_bytes(original)
        path = self.new / "per_seed.csv"
        original = path.read_bytes()
        try:
            path.write_text("\n".join(original.decode("utf-8").splitlines()[:-1]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "availability and rates differ"):
                self.compare("missing-rate")
        finally:
            path.write_bytes(original)

    def test_report_failure_never_publishes_success_verification(self):
        with patch("lott.mea_unrestricted_report._plot", side_effect=RuntimeError("report plot failed")):
            with self.assertRaisesRegex(RuntimeError, "report plot failed"):
                self.compare("failed-plot")
        result = self.root / "failed-plot"
        self.assertTrue((result / "pool_counts.csv").exists())
        self.assertFalse((result / "verification.json").exists())
        self.assertFalse((result / "REPORT.md").exists())

    def test_fresh_control_fallback_paths_and_actual_pair(self):
        with self.assertRaisesRegex(ValueError,"distinct, non-nested"):
            fresh_pair(self.rows,self.bank,self.root/"a",self.root/"a/b",self.root/"out",require_frozen=False)
        config=replace(self.config,seeds=(1,),sizes=(5,),test_draws=2)
        result=fresh_pair(self.rows,self.bank,self.root/"fresh-old",self.root/"fresh-new",self.root/"fresh-comparison",
             threads=1,workers=1,config=config,require_frozen=False)
        self.assertTrue(json.loads((result/"verification.json").read_text())["controlled"])


if __name__=="__main__": unittest.main()


