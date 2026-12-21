"""Archived lock and paired membership verification on a deterministic mini-run."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from lott.mea import Experiment, write_csv, write_json
from lott.mea_data import COMPARATOR_PROTOCOL, LABELS, TrafficRow, digest, normalize, sha256_file, split_reference
from lott.mea_matched import BASELINES, MATCHED_PROTOCOL, pair_scores, verify_comparator
from test_mea_data import locked_fixture


def _fixture(root):
    rows = tuple(TrafficRow(str(i), i, f"{label} item {i}", label) for label in LABELS for i in range(60))
    config = Experiment(protocol=MATCHED_PROTOCOL, seeds=(1,), sizes=(4,), fractions=(0, 0.5),
                        test_draws=2, calibration_draws=3)
    proto, results = root / "protocol", root / "results"
    proto_seed = proto / "seed_1"
    result_case = results / "seed_1/window_4"
    proto.mkdir()
    result_case.mkdir(parents=True)
    locked_fixture(rows, proto)
    proto_seed.mkdir()
    lock = json.loads((proto / "lock.json").read_text(encoding="utf-8"))
    lock.pop("lock_id")
    lock["code"] = {"git_head": "a" * 40, "pipeline_source_sha256": "b" * 64}
    lock["dataset"] = {"name": "model_leeching", "grouping_policy": "id-text-attack-context"}
    lock["settings"].update({
        "calibration_policy": "separate-resampled", "seeds": [1], "window_sizes": [4],
        "attacker_ratios": [0.5], "target_fpr": 0.05, "reference_repeats": 20,
        "test_windows": 2, "calibration_windows": 3, "dtype": "float64", "bandwidth_sample_size": 2000,
    })
    split = split_reference(rows, 1)
    grouped = split.audit["group_membership"]
    dev = [group for part in ("train", "calibration", "holdout") for group in grouped[part]]
    baseline_parts = {"train": dev[:16], "reference": dev[16:32], "calibration": dev[32:], "test": grouped["test"]}
    bank_map = {text: i for i, text in enumerate(sorted(row.query for row in rows))}
    pools, manifests = {}, {}
    for part, groups in baseline_parts.items():
        raw_positions = {label: [i for group in groups for i in group if rows[i].label == label] for label in LABELS}
        pools[part] = {label: [bank_map[rows[i].query] for i in raw_positions[label]] for label in LABELS}
        manifests[part] = {
            label: [{"id_sha256": digest(rows[i].id), "text_sha256": digest(normalize(rows[i].query))}
                    for i in raw_positions[label]] for label in LABELS
        }
    sizes = {part: {label: len(indices) for label, indices in labels.items()} for part, labels in pools.items()}
    groups = {part: len(members) for part, members in baseline_parts.items()}
    lock["seeds"] = {"1": {"sizes": sizes, "group_counts": groups, "median_bandwidth": 1.0}}
    write_json(proto_seed / "pools.json", pools)
    write_json(proto_seed / "split_manifest.json", manifests)
    write_json(proto_seed / "split_audit.json", {"sizes": sizes, "group_counts": groups})
    draws = np.asarray([
        pools["test"]["benign"][:4], pools["test"]["benign"][4:8],
        pools["test"]["benign"][:2] + pools["test"]["attack"][:2],
        pools["test"]["benign"][2:4] + pools["test"]["attack"][2:4],
    ], dtype=np.int32)
    labels = ["heldout_benign", "heldout_benign", "mixed_0.5", "mixed_0.5"]
    location = "seed_1/window_4.npz"
    np.savez(proto / location,
             test_indices=draws, test_references=np.tile(pools["reference"]["benign"][:4], (4, 20, 1)),
             test_counts=np.array([0, 0, 2, 2]), test_ratios=np.array([0, 0, 0.5, 0.5]), test_splits=np.array(labels),
             calibration_indices=np.array([pools["calibration"]["benign"][:4]] * 3),
             calibration_references=np.tile(pools["reference"]["benign"][:4], (3, 20, 1)),
             calibration_counts=np.zeros(3, dtype=int), calibration_ratios=np.zeros(3),
             calibration_splits=np.array(["heldout_benign"] * 3))
    lock["files"] = {path.relative_to(proto).as_posix(): sha256_file(path) for path in proto.rglob("*")
                     if path.is_file() and path.name != "lock.json"}
    lock["cases"] = [{"seed": 1, "window_size": 4, "draws": location}]
    lock["lock_id"] = digest(json.dumps(lock, sort_keys=True))
    write_json(proto / "lock.json", lock)
    write_json(root / "run.json", {"status": "complete", "code": lock["code"]})
    options = {"mode": "pure", "epochs": 1, "steps_per_epoch": 2, "feature_dim": 2, "hidden_dim": 3}
    parameters = {"base_bandwidth": 1.0, "feature_bandwidth": 1.0, "epsilon": 0.5}
    shapes = {"network.0.weight": (3, 384), "network.0.bias": (3,), "network.2.weight": (2, 3),
              "network.2.bias": (2,), "log_base_bandwidth": (), "log_feature_bandwidth": (), "epsilon_logit": ()}
    torch.save({
        "format": "mea-detection-deep-v1", "lock_id": lock["lock_id"], "code": lock["code"]["pipeline_source_sha256"],
        "config": options, "input_dim": 384, "initial_base_bandwidth": 1.0,
        "state_dict": {key: torch.zeros(shape, dtype=torch.float64) for key, shape in shapes.items()},
    }, results / "seed_1/deep_kernel.pt")
    write_json(results / "seed_1/training.json", {
        "config": options, "kernel_parameters": parameters, "selection": "final checkpoint from declared schedule",
        "selected_epoch": 1, "optimizer_steps": 2, "elapsed_seconds": 1.0,
    })
    write_json(results / "metadata.json", {
        "status": "complete", "code": lock["code"], "protocol": lock["protocol"], "lock_id": lock["lock_id"],
        "dataset": lock["dataset"], "seeds": {"1": {"selected_epoch": 1, "kernel_parameters": parameters}},
        "cases": [{"seed": 1, "window_size": 4, "draws_sha256": lock["files"][location]}],
        "elapsed_seconds": 2.0, "software": {"torch": "fixture"},
    })
    write_json(results / "config.json", {**lock["settings"], "methods": list(BASELINES), "training": options})
    write_json(result_case / "metadata.json", {
        "locked_draws": location, "draws_sha256": lock["files"][location],
        "thresholds": dict.fromkeys(BASELINES, 2.0), "elapsed_seconds": 1.0,
    })
    write_csv(result_case / "calibration_scores.csv", [
        {"method": method, "window_id": i, "score": value, "threshold": 2.0}
        for method in BASELINES for i, value in enumerate((0.0, 1.0, 2.0))
    ])
    write_csv(result_case / "scores.csv", [{
        "method": method, "window_id": i, "score": value, "threshold": 2.0, "split": labels[i],
        "attacker_count": 0 if i < 2 else 2, "requested_ratio": 0 if i < 2 else 0.5,
        "actual_ratio": 0 if i < 2 else 0.5, "window_size": 4, "p_value": p_value,
        "suspicious": int(value > 2),
    } for method in BASELINES for i, (value, p_value) in enumerate(((0.0, 1.0), (2.0, 0.5), (1.0, 0.75), (3.0, 0.25)))])
    write_csv(results / "summary.csv", [{
        "dataset": "model_leeching", "seed": 1, "window_size": 4, "method": method, "split": label,
        "windows": 2, "alerts": value, "detection_rate": value / 2,
    } for method in BASELINES for label, value in (("heldout_benign", 0), ("mixed_0.5", 1))])
    return rows, config, draws


class MatchedTest(unittest.TestCase):
    def test_exact_locked_order_and_join(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows, config, original = _fixture(root)
            verified = verify_comparator(rows, root, config)
            split, cells = verified.plans[1]
            self.assertTrue(split.audit["tested_locked_membership"])
            np.testing.assert_array_equal(np.argmax(verified.embeddings[np.vstack([c.windows for c in cells])], axis=-1),
                                          original)
            self.assertEqual([c.attack_count for c in cells], [0, 2])
            self.assertEqual(len(verified.scores), 8)
            exemplar = verified.scores[2]
            self.assertEqual((exemplar["window_id"], exemplar["comparator_window_id"]), (0, 2))
            candidate = {**exemplar, "protocol": MATCHED_PROTOCOL, "method": "fixture",
                         "reject": True, "decision": "comparison"}
            pair = pair_scores([candidate], verified.scores)
            self.assertEqual(len(pair), 2)
            self.assertEqual({r["baseline_protocol"] for r in pair}, {COMPARATOR_PROTOCOL})
            self.assertEqual({r["reject_difference"] for r in pair}, {1})
            with self.assertRaisesRegex(ValueError, "no exact paired baseline"):
                pair_scores([{**candidate, "attack_count": 1}], verified.scores)

    def test_modified_draw_or_p_value_fails_closed(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows, config, _ = _fixture(root)
            path = root / "protocol/seed_1/window_4.npz"
            original = path.read_bytes()
            path.write_bytes(original + b"tamper")
            with self.assertRaisesRegex(ValueError, "modified protocol file"):
                verify_comparator(rows, root, config)
            path.write_bytes(original)
            score_file = root / "results/seed_1/window_4/scores.csv"
            with score_file.open(encoding="utf-8", newline="") as handle:
                values = list(csv.DictReader(handle))
            values[0]["p_value"] = "0.99"
            write_csv(score_file, values)
            with self.assertRaisesRegex(ValueError, "inconsistent with calibration"):
                verify_comparator(rows, root, config)


if __name__ == "__main__":
    unittest.main()
