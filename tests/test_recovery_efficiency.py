"""Integer fast-path equivalence and unchanged floating-point validation."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
from leap_cell_counting import native_recovery, support_discovery


def assert_exact(test, before, after):
    if isinstance(before, np.ndarray):
        test.assertEqual(before.shape, after.shape)
        test.assertEqual(before.dtype, after.dtype)
        test.assertEqual(before.tobytes(), after.tobytes())
    elif isinstance(before, dict):
        test.assertEqual(list(before), list(after))
        for key in before:
            assert_exact(test, before[key], after[key])
    elif isinstance(before, (list, tuple)):
        test.assertEqual(type(before), type(after))
        test.assertEqual(len(before), len(after))
        for left, right in zip(before, after):
            assert_exact(test, left, right)
    elif isinstance(before, float):
        test.assertEqual(before.hex(), after.hex())
    else:
        test.assertEqual(before, after)


def fixture():
    z, y, x = np.ogrid[:41, :57, :57]
    cloud = ((z-20)/8)**2 + ((y-28)/9)**2 + ((x-28)/9)**2 < 1
    raw = np.where(cloud, 18, 2).astype(np.uint16)
    cp = (((y[0]-28)**2 + (x[0]-28)**2) < 13**2).astype(np.uint16)
    return raw, cp


def body_arguments(raw, *, trigger=True):
    foreground = np.full(raw.shape, trigger, bool)
    return dict(spacing_xyz=(.2, .2, .4), origin_zyx=(0, 0, 0), source_shape_zyx=raw.shape,
                discovery_foreground_zyx=foreground, discovery_grid_xy=1,
                intensity_reference={"domain_labels_zyx": foreground.astype(np.uint16),
                    "peak_excess_by_id": np.array([0., 16.], np.float32), "grid_xy": 1,
                    "domain_is_cell_id": False, "amplitude_source": "synthetic fixture"})


class RecoveryEfficiencyTests(unittest.TestCase):
    def test_integer_native_results_match_exactly_representable_float_inputs(self):
        raw, cp = fixture()
        arguments = dict(spacing_xyz=(.2, .2, .4), xy_labels=cp,
                         config={"cp_source_z_bounds_local": [12, 29]}, diagnostics=True)
        expected = native_recovery.recover_native_3d(raw.astype(np.float64), **arguments)
        self.assertTrue(expected["objects"])
        for dtype in (np.uint8, np.uint16, np.int16, np.int32, np.uint64, ">u2"):
            source = raw.astype(dtype)
            source.flags.writeable = False
            before = source.tobytes()
            with self.subTest(dtype=dtype):
                assert_exact(self, expected, native_recovery.recover_native_3d(source, **arguments))
                self.assertEqual(source.tobytes(), before)

    def test_integer_support_results_match_exactly_representable_float_inputs(self):
        raw, _ = fixture()
        arguments = body_arguments(raw)
        expected = support_discovery.discover_support_bodies(raw.astype(np.float64), **arguments)
        self.assertTrue(expected["objects"])
        for dtype in (np.uint8, np.uint16, np.int16, ">u2"):
            source = raw.astype(dtype)
            source.flags.writeable = False
            before = source.tobytes()
            with self.subTest(dtype=dtype):
                assert_exact(self, expected, support_discovery.discover_support_bodies(source, **arguments))
                self.assertEqual(source.tobytes(), before)

    def test_integer_finiteness_is_known_but_float_inputs_are_still_scanned(self):
        raw, cp = fixture()
        original = np.isfinite
        for dtype in (np.uint16, np.int16, np.float32, np.float64):
            source = raw.astype(dtype)
            calls = []
            def observe(value, *args, **kwargs):
                if value is source:
                    calls.append(value.shape)
                return original(value, *args, **kwargs)
            with self.subTest(dtype=dtype), patch.object(np, "isfinite", side_effect=observe):
                native_recovery.recover_native_3d(source, (.2, .2, .4), cp)
                support_discovery.discover_support_bodies(source, **body_arguments(source, trigger=False))
            self.assertEqual(len(calls), 2 if np.dtype(dtype).kind == "f" else 0)

    def test_nonfinite_float_and_unsupported_inputs_keep_validation(self):
        raw, cp = fixture()
        for value in (np.nan, np.inf, -np.inf):
            source = raw.astype(np.float64)
            source[0, 0, 0] = value
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "Finite native DAPI"):
                    native_recovery.recover_native_3d(source, (.2, .2, .4), cp)
                with self.assertRaisesRegex(ValueError, "finite nonempty native ZYX"):
                    support_discovery.discover_support_bodies(source, **body_arguments(source))
        objects = raw.astype(object)
        with self.assertRaises(TypeError):
            native_recovery.recover_native_3d(objects, (.2, .2, .4), cp)
        with self.assertRaises(ValueError):
            support_discovery.discover_support_bodies(objects, **body_arguments(objects))


if __name__ == "__main__":
    unittest.main()
