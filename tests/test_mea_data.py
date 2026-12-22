"""Source-group isolation, window capacity, and embedding-lock regression tests."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from lott.mea_data import (
    BGE_DIMENSION,
    COMPARATOR_BGE_SHA256,
    COMPARATOR_PROTOCOL,
    TrafficRow,
    digest,
    draw_windows,
    load_locked_embeddings,
    load_rows,
    sha256_file,
    split_reference,
)


def fixture_rows():
    benign = [TrafficRow(str(i), i, f"benign {i}", "benign") for i in range(80)]
    attack = [TrafficRow(str(i), i, f"attacker {i}", "attack") for i in range(80)]
    attack[1] = TrafficRow("1", 1, "Given this context: shared\nCan you answer this question briefly: one?", "attack")
    attack[2] = TrafficRow("2", 2, "Given this context: SHARED\nCan you answer this question briefly: two?", "attack")
    attack[3] = TrafficRow("3", 3, " BENIGN   3 ", "attack")
    benign.append(TrafficRow("2", 80, "BENIGN 1", "benign"))
    return tuple(benign + attack)


def locked_fixture(rows, root, *, normalized=True, reverse=False, omit=()):
    texts = sorted({row.query for row in rows}.difference(omit), reverse=reverse)
    matrix = np.zeros((len(texts), BGE_DIMENSION), dtype=np.float32)
    for i, _ in enumerate(texts):
        matrix[i, i] = 1 if normalized else 2
    model = "C:\\fixture\\bge-small-en-v1.5"
    identity = {
        "model": model,
        "local_files_sha256": COMPARATOR_BGE_SHA256,
        "revision": None,
        "prefix": "",
        "normalize": True,
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode())
    for text in texts:
        key.update(json.dumps(text, ensure_ascii=False).encode() + b"\n")
    np.save(root / "embeddings.npy", matrix)
    (root / "embedding_manifest.json").write_text(json.dumps([digest(text) for text in texts]), encoding="utf-8")
    lock = {
        "status": "complete",
        "protocol": COMPARATOR_PROTOCOL,
        "settings": {
            "dataset": "model_leeching",
            "embedding_model": model,
            "embedding_revision": None,
            "query_prefix": "",
            "split_policy": "grouped-train-test",
            "grouped_train_fraction": 0.8,
        },
        "encoder": {**identity, "cache_key": key.hexdigest()},
        "data_sha256": {
            label: digest(json.dumps([
                {"id": row.id, "query": row.query} for row in rows if row.label == label
            ], ensure_ascii=False, sort_keys=True))
            for label in ("benign", "attack")
        },
        "files": {str(path.name): sha256_file(path) for path in root.iterdir()},
    }
    lock["lock_id"] = digest(json.dumps(lock, sort_keys=True))
    (root / "lock.json").write_text(json.dumps(lock), encoding="utf-8")


class QueryDataTest(unittest.TestCase):
    def test_reader_preserves_source_indices_and_reports_invalid_record(self):
        with TemporaryDirectory() as path:
            normal, attack = Path(path) / "normal.jsonl", Path(path) / "attack.jsonl"
            normal.write_text('{"query":"  valid  ","id":" same ","index":9}\n', encoding="utf-8")
            attack.write_text('{"query":"candidate","id":"same","index":9}\n', encoding="utf-8")
            rows = load_rows(normal, attack)
            self.assertEqual(rows, (TrafficRow("same", 9, "valid", "benign"), TrafficRow("same", 9, "candidate", "attack")))
            for bad_row in ('{"query":"q"}', '{"query":"q","id":"same","index":true}', '{garbage'):
                with self.subTest(bad_row=bad_row):
                    attack.write_text(bad_row, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, r"attack.jsonl:1"):
                        load_rows(normal, attack)

    def test_group_isolation_and_deduplication(self):
        rows = fixture_rows()
        split = split_reference(rows, 1)
        self.assertEqual(split.audit["cross_label_rows_removed"], 2)
        self.assertEqual(split.audit["same_label_duplicates_removed"], 1)
        self.assertEqual(split.audit["reference_targets"], {"train": 0.4, "calibration": 0.1, "holdout": 0.5})
        membership = split.audit["group_membership"]
        self.assertIn({1, 2, 82, 83}, [set(group) for groups in membership.values() for group in groups])
        self.assertFalse({3, 80, 84} & {i for groups in membership.values() for group in groups for i in group})
        reference = np.concatenate((split.train, split.calibration, split.holdout))
        self.assertTrue(all(rows[i].label == "benign" for i in reference))
        self.assertEqual(len(reference), split.audit["eligible_development_benign"])
        self.assertEqual(split.audit, split_reference(rows, 1).audit)
        locked = {"benign": split.benign_test[::-1], "attack": split.attack_test}
        np.testing.assert_array_equal(split_reference(rows, 1, locked_test=locked).benign_test, locked["benign"])
        locked["attack"] = locked["attack"][:-1]
        with self.assertRaisesRegex(ValueError, "test partition disagrees"):
            split_reference(rows, 1, locked_test=locked)

    def test_exact_windows_are_deterministic_distinct_and_capacity_checked(self):
        rows = fixture_rows()
        split = split_reference(rows, 1)
        grid = draw_windows(split, 1, 10, (0, 0.01, 0.1, 0.5, 1), 6, minimum_one=True)
        self.assertIsNone(grid[1].windows)
        self.assertIn("exactly representable", grid[1].reason)
        self.assertIn("duplicate", grid[-1].reason)
        for cell in (grid[0], grid[2], grid[3], grid[4]):
            self.assertIsNone(cell.reason)
            self.assertEqual(cell.windows.shape, (6, 10))
            for window in cell.windows:
                self.assertEqual(len(set(window)), 10)
                self.assertEqual(sum(rows[i].label == "attack" for i in window), cell.attack_count)
        minimum_one, = draw_windows(split, 1, 10, (), 6, minimum_one=True)
        self.assertEqual(minimum_one.condition, "minimum-one")
        self.assertEqual(minimum_one.actual_fraction, 0.1)
        np.testing.assert_array_equal(minimum_one.windows, grid[2].windows)
        oversized, = draw_windows(split, 1, 80, (0.5,), 6)
        self.assertIsNone(oversized.windows)
        self.assertIn("test capacity", oversized.reason)

    def test_locked_embeddings_bind_literal_order_identity_integrity_and_normalization(self):
        rows = (TrafficRow("0", 1, "z benign", "benign"), TrafficRow("0", 1, "a candidate", "attack"))
        with TemporaryDirectory() as path:
            root = Path(path)
            locked_fixture(rows, root)
            features, provenance = load_locked_embeddings(rows, root)
            self.assertEqual(np.argmax(features, axis=1).tolist(), [1, 0])
            self.assertEqual(provenance["encoder"]["local_files_sha256"], COMPARATOR_BGE_SHA256)
            changed = (TrafficRow("0", 1, "changed", "benign"), rows[1])
            with self.assertRaisesRegex(ValueError, "content or order"):
                load_locked_embeddings(changed, root)
            with (root / "embeddings.npy").open("ab") as handle:
                handle.write(b"junk")
            with self.assertRaisesRegex(ValueError, "integrity"):
                load_locked_embeddings(rows, root)
        with TemporaryDirectory() as path:
            root = Path(path)
            locked_fixture(rows, root, reverse=True)
            with self.assertRaisesRegex(ValueError, "literal-text order"):
                load_locked_embeddings(rows, root)
        with TemporaryDirectory() as path:
            root = Path(path)
            locked_fixture(rows, root, normalized=False)
            with self.assertRaisesRegex(ValueError, "normalized"):
                load_locked_embeddings(rows, root)


    def test_locked_embeddings_require_a_genuine_vector_for_discarded_rows(self):
        rows = (
            TrafficRow("0", 1, "common", "benign"),
            TrafficRow("0", 1, "COMMON", "attack"),
            TrafficRow("1", 2, "reference", "benign"),
            TrafficRow("1", 2, "candidate", "attack"),
        )
        with TemporaryDirectory() as path:
            root = Path(path)
            locked_fixture(rows, root, omit=("COMMON",))
            features, _ = load_locked_embeddings(rows, root)
            np.testing.assert_array_equal(features[0], features[1])
        with TemporaryDirectory() as path:
            root = Path(path)
            locked_fixture(rows, root, omit=("common", "COMMON"))
            with self.assertRaisesRegex(ValueError, "cannot align a discarded query"):
                load_locked_embeddings(rows, root)


if __name__ == "__main__":
    unittest.main()
