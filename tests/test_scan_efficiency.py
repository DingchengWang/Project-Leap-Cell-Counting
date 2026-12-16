"""Exact statistics and per-scan count ownership using synthetic TIFFs only."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tifffile as tf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'engine'))
from leap_cell_counting import source_scan, statistics
from leap_cell_counting.errors import CountingCancelled, CountingError
from leap_cell_counting.imaging import PlaneReader


def close_scan(result):
    for groups in result['moments'].values():
        for values in groups.values():
            for array in values.values():
                array._mmap.close()


def file_hashes(root):
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.rglob('*.npy'))}


def expected_grid(data, block):
    shape = tuple((n + block - 1) // block for n in data.shape)
    small = data.dtype.itemsize == 1
    result = {'sum': np.empty(shape, np.uint16 if small else np.uint32),
              'sum_sq': np.empty(shape, np.uint32 if small else np.uint64),
              'max': np.empty(shape, np.uint8 if small else np.uint16),
              'count': np.empty(shape, np.uint16)}
    for y in range(shape[0]):
        for x in range(shape[1]):
            region = data[y * block:(y + 1) * block, x * block:(x + 1) * block].astype(np.uint64)
            result['sum'][y, x] = region.sum()
            result['sum_sq'][y, x] = (region * region).sum()
            result['max'][y, x] = region.max()
            result['count'][y, x] = region.size
    return result


class ScanEfficiencyTests(unittest.TestCase):
    def setUp(self):
        # The configured signed kernel is required; no numerical fallback.
        statistics.library_path()
        temporary = tempfile.TemporaryDirectory(prefix='leap-scan-test-', dir='/private/tmp')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def source(self, shape=(3, 3, 35, 41), dtype='<u2', *, compression=None, truncate=False):
        data = np.random.default_rng(431).integers(0, np.iinfo(np.dtype(dtype)).max + 1,
                                                 shape, dtype=np.uint16).astype(dtype)
        source = self.root / 'synthetic.tif'
        tf.imwrite(source, data, imagej=True, photometric='minisblack',
                   byteorder=np.dtype(dtype).byteorder if np.dtype(dtype).byteorder in '<>' else None,
                   compression=compression, truncate=truncate,
                   metadata={'axes': 'ZCYX', 'unit': 'um', 'spacing': .3,
                             'Info': json.dumps({'pixel_um': [.2, .2, .3]})})
        return source, data

    def test_grid_values_extremes_edges_endian_and_independent_api_ownership(self):
        shapes = ((1, 1), (8, 8), (9, 9), (16, 24), (17, 24), (24, 17), (17, 17), (35, 41))
        for dtype in ('u1', '<u2', '>u2'):
            for shape in shapes:
                with self.subTest(dtype=dtype, shape=shape):
                    raw = np.full(shape, np.iinfo(np.dtype(dtype)).max, dtype=dtype)
                    raw[::3, ::4] = 0
                    before = raw.tobytes()
                    raw.flags.writeable = False
                    fine = statistics.summarize_plane(raw)
                    coarse = statistics.combine_2x2(fine)
                    for block, result in ((8, fine), (16, coarse)):
                        for name, expected in expected_grid(raw, block).items():
                            np.testing.assert_array_equal(result[name], expected)
                            self.assertEqual(result[name].dtype, expected.dtype)
                    histogram = np.bincount(raw.astype(np.int64).ravel(), minlength=256 if dtype == 'u1' else 65536)
                    np.testing.assert_array_equal(fine['histogram'], histogram)
                    self.assertEqual(raw.tobytes(), before)
                    other = statistics.summarize_plane(raw)
                    other_coarse = statistics.combine_2x2(fine)
                    for result, independent in ((fine, other), (coarse, other_coarse)):
                        self.assertFalse(np.shares_memory(result['count'], independent['count']))
                        result['count'][0, 0] = 0
                        self.assertGreater(independent['count'][0, 0], 0)

    def test_even_grids_avoid_padding_and_odd_edges_keep_original_padding(self):
        for shape in ((16, 16), (17, 16), (16, 17), (17, 17)):
            fine = statistics.summarize_plane(np.ones(shape, np.uint16))
            original = np.pad
            with patch.object(statistics.np, 'pad', wraps=original) as padding:
                result = statistics.combine_2x2(fine)
            self.assertEqual(padding.call_count, 0 if shape == (16, 16) else 4)
            np.testing.assert_array_equal(result['count'], expected_grid(np.ones(shape, np.uint16), 16)['count'])

    def test_readonly_strided_plane_and_invalid_inputs_keep_contract(self):
        raw = np.arange(31 * 43, dtype='>u2').reshape(31, 43)
        raw.flags.writeable = False
        view = raw[2:24, 3:29]
        fine = statistics.summarize_plane(view, workers=1)
        np.testing.assert_array_equal(fine['sum'], expected_grid(view, 8)['sum'])
        for invalid in (raw.T, raw[::-1], raw[:, ::2], np.zeros((3, 3), np.float32)):
            with self.assertRaises(CountingError):
                statistics.summarize_plane(invalid)
        for workers in (0, 33, True, 1.5):
            with self.assertRaises(CountingError):
                statistics.summarize_plane(raw, workers=workers)

    def test_scan_reuses_only_its_first_exact_count_grids_and_preserves_files(self):
        for dtype, truncate, compression in (('u1', True, None), ('>u2', True, None), ('<u2', False, 'deflate')):
            with self.subTest(dtype=dtype, compression=compression):
                source, data = self.source(dtype=dtype, compression=compression, truncate=truncate)
                before = hashlib.sha256(source.read_bytes()).hexdigest()
                fine_counts, coarse_counts, progress = [], [], []
                original_fine, original_coarse = source_scan._summarize_plane, source_scan._combine_2x2
                def fine(*args, **kwargs):
                    result = original_fine(*args, **kwargs)
                    fine_counts.append((kwargs['count'], result['count']))
                    return result
                def coarse(*args, **kwargs):
                    result = original_coarse(*args, **kwargs)
                    coarse_counts.append((kwargs['count'], result['count']))
                    return result
                first = self.root / ('first-' + dtype.replace('>', 'big').replace('<', 'little'))
                with PlaneReader(source) as reader, patch.object(source_scan, '_summarize_plane', side_effect=fine), \
                        patch.object(source_scan, '_combine_2x2', side_effect=coarse):
                    result = source_scan.scan_source(reader, first, 0, 1, [0, 1, 2], progress=lambda *v: progress.append(v))
                try:
                    for grid, calls in ((8, fine_counts), (16, coarse_counts)):
                        self.assertEqual(len(calls), 6)
                        self.assertIsNone(calls[0][0])
                        self.assertTrue(all(given is calls[0][1] and returned is calls[0][1] for given, returned in calls[1:]))
                        self.assertIs(result['counts'][grid], calls[0][1])
                        for channel, name in ((0, 'dapi'), (1, 'support')):
                            for z in range(3):
                                for key in ('sum', 'sum_sq', 'max'):
                                    np.testing.assert_array_equal(result['moments'][grid][name][key][z], expected_grid(data[z, channel], grid)[key])
                    for channel in range(3):
                        np.testing.assert_array_equal(result['projections'][channel], data[:, channel].max(axis=0))
                    self.assertEqual(progress, [(1, 3), (2, 3), (3, 3)])
                finally:
                    close_scan(result)
                second = first.with_name(first.name + '-second')
                with PlaneReader(source) as reader:
                    repeated = source_scan.scan_source(reader, second, 0, 1, [0, 1, 2])
                close_scan(repeated)
                self.assertEqual(file_hashes(first), file_hashes(second))
                self.assertEqual(len(file_hashes(first)), 16)
                self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), before)

    def test_parallel_scans_do_not_share_count_arrays(self):
        source, _ = self.source()
        def scan(index):
            with PlaneReader(source) as reader:
                return source_scan.scan_source(reader, self.root / str(index), 0, 1, [0])
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(scan, (0, 1)))
        try:
            for grid in (8, 16):
                self.assertFalse(np.shares_memory(results[0]['counts'][grid], results[1]['counts'][grid]))
                results[0]['counts'][grid][0, 0] = 0
                self.assertGreater(results[1]['counts'][grid][0, 0], 0)
            self.assertEqual(file_hashes(self.root / '0'), file_hashes(self.root / '1'))
        finally:
            for result in results:
                close_scan(result)

    def test_cancellation_precedes_remaining_planes_and_final_count_writes(self):
        source, _ = self.source()
        progress = []
        def cancel():
            if len(progress) == 1:
                raise CountingCancelled()
        with PlaneReader(source) as reader, self.assertRaises(CountingCancelled):
            source_scan.scan_source(reader, self.root / 'cancelled', 0, 1, [0],
                                    progress=lambda *v: progress.append(v), check_cancel=cancel)
        self.assertEqual(progress, [(1, 3)])
        self.assertFalse((self.root / 'cancelled/summary/count.npy').exists())
        self.assertFalse((self.root / 'cancelled/dapi-histogram.npy').exists())


if __name__ == '__main__':
    unittest.main()
