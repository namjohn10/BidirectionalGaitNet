import tempfile
import unittest
from pathlib import Path

import c3d
import numpy as np

from python.c3dTobvh import load_c3d


class PointUnitTests(unittest.TestCase):
    def read_point(self, units, scale):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'walk.c3d'
            writer = c3d.Writer(point_rate=100, point_units=units)
            writer.set_point_labels(['HEEL'])
            points = np.array([[scale, 2 * scale, 3 * scale, 0, 1]], dtype=float)
            writer.add_frames([(points, np.empty((0, 0)))])
            with path.open('wb') as handle:
                writer.write(handle)
            return load_c3d(path)

    def test_metric_units_preserve_axis_order_in_metres(self):
        for unit, scale in [('mm  ', 1000), ('CM', 100), ('m', 1)]:
            with self.subTest(unit=unit):
                labels, frames, rate = self.read_point(unit, scale)
                self.assertEqual(labels[0].strip(), 'HEEL')
                self.assertEqual(rate, 100)
                np.testing.assert_allclose(frames[0][0], [2, 3, 1])

    def test_unsupported_unit_is_not_silently_treated_as_mm(self):
        with self.assertRaisesRegex(ValueError, 'POINT:UNITS'):
            self.read_point('feet', 1)
