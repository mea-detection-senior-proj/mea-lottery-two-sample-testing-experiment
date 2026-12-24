import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lott.mea_blockwise import BlockwiseLOF, InvalidDistances, _select, distance_blocks, exact_bandwidth, pair_population
from lott.mea_detector import ReferenceDetector, UnsupportedDetector
from lott.mea_execution import CapacityError, EXACT_BLOCKWISE, FULL_MATRIX, Execution, resolve_fit
from lott.rdr import LOF_RDR


class BlockwiseTests(unittest.TestCase):
    def setUp(self):
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old_threads)
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.execution = Execution(EXACT_BLOCKWISE, fit_rows=7, selection_values=13, scratch=self.root)

    def test_median_exact_for_generated_ordered_pairs(self):
        for n in (23, 28, 29):
            with self.subTest(n=n):
                reference = torch.randn((n, 12), generator=torch.Generator().manual_seed(n), dtype=torch.float64)
                reference[1] = reference[0]
                actual, evidence = exact_bandwidth(reference, self.execution)
                blocks = torch.cat([block for _, block in distance_blocks(reference, 7)])
                self.assertEqual(actual, float(blocks.median()))
                self.assertAlmostEqual(actual, float(torch.cdist(reference, reference).median()), places=10)
                self.assertEqual((evidence["distance_count"], evidence["rank"]), pair_population(n))
                self.assertEqual(evidence["peak_scratch_bytes"], n * n * 8)
                self.assertFalse(list(self.root.iterdir()))
        self.assertEqual(pair_population(125_668), (15_792_446_224, 7_896_223_111))

    def test_selection_ties_and_truncated_population(self):
        path = self.root / "ordered.f64"
        np.array([2, 0, 0, 3, 4, 2], dtype="<f8").tofile(path)
        self.assertEqual(_select(path, 6, 1, 2), 0)
        self.assertEqual(_select(path, 6, 2, 2), 2)
        with self.assertRaisesRegex(InvalidDistances, "Incomplete"):
            _select(path, 7, 3, 2)

    def test_disk_failure_and_interruption_clean_owned_files(self):
        reference = torch.randn((29, 5), dtype=torch.float64)
        keep = self.root / "unrelated"
        keep.touch()
        with self.assertRaises(CapacityError):
            exact_bandwidth(reference, Execution(EXACT_BLOCKWISE, disk_bytes=1, scratch=self.root))
        with patch("lott.mea_blockwise._select", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                exact_bandwidth(reference, self.execution)
        reference[0, 0] = float("nan")
        with self.assertRaises(InvalidDistances):
            exact_bandwidth(reference, self.execution)
        self.assertEqual(list(self.root.iterdir()), [keep])

    def test_geometry_and_scores_with_uneven_tail_and_duplicates(self):
        generator = np.random.default_rng(42)
        reference = generator.normal(size=(57, 384))
        reference[1] = reference[0]
        reference /= np.linalg.norm(reference, axis=1, keepdims=True)
        calibration = generator.normal(size=(35, 384))
        calibration /= np.linalg.norm(calibration, axis=1, keepdims=True)
        query = generator.normal(size=(13, 384))
        query /= np.linalg.norm(query, axis=1, keepdims=True)
        old = ReferenceDetector.fit(reference, calibration, execution=Execution(FULL_MATRIX))
        new = ReferenceDetector.fit(reference, calibration, execution=self.execution)
        np.testing.assert_allclose(old._rdrs[0].mean_K_xx, new._rdrs[0].mean_K_xx, rtol=1e-10, atol=1e-10)
        for field in ("k_dist_ref", "lrd_ref"):
            torch.testing.assert_close(getattr(old._rdrs[1], field), getattr(new._rdrs[1], field),
                                       rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(old.raw_scores(query), new.raw_scores(query), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(old.score(query), new.score(query), rtol=1e-10, atol=1e-10)
        with self.assertRaisesRegex(UnsupportedDetector, "duplicate training rows"):
            ReferenceDetector.fit(np.repeat(reference[:1], len(reference), axis=0), calibration,
                                  execution=self.execution)

    def test_resource_estimator_without_matrix_allocation(self):
        with patch("lott.mea_execution.available_ram", return_value=8 * 1024 ** 3):
            resolved, info = resolve_fit(Execution(EXACT_BLOCKWISE, ram_bytes=6 * 1024 ** 3), 125_668, 384)
            self.assertLess(resolved.fit_rows, 512)
            self.assertLessEqual(info["fit_peak_bytes"], resolved.ram_bytes)
            with self.assertRaises(CapacityError):
                resolve_fit(Execution(EXACT_BLOCKWISE, ram_bytes=1), 125_668, 384)

    def test_lof_uses_full_row_topk_tie_and_drop_first_conventions(self):
        reference = torch.tensor([(x, y) for x in range(-3, 4) for y in range(-2, 3)], dtype=torch.float64)
        reference[0] = reference[1]
        query = torch.tensor([[0., 0.], [0.5, 0.5], [0., 2.], [9., 9.]], dtype=torch.float64)
        control = LOF_RDR(reference, k=20)
        for rows in (1, 7, 17):
            with self.subTest(rows=rows):
                candidate = BlockwiseLOF(reference, 20, rows)
                torch.testing.assert_close(control.k_dist_ref, candidate.k_dist_ref, rtol=0, atol=0)
                torch.testing.assert_close(control.lrd_ref, candidate.lrd_ref, rtol=0, atol=0)
                torch.testing.assert_close(control(query), candidate(query), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
