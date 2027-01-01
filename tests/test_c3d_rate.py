import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import c3d
import numpy as np

from python.c3dTobvh import load_c3d


class C3DRateTests(unittest.TestCase):
    def test_preserve_point_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'walk.c3d'
            for rate in (30, 59.94, 100, 119.88):
                with self.subTest(rate=rate):
                    writer = c3d.Writer(point_rate=rate)
                    writer.set_point_labels(['HEEL'])
                    points = np.array([[100, 200, 300, 0, 1]], dtype=float)
                    writer.add_frames([(points, np.empty((0, 0)))])
                    with path.open('wb') as handle:
                        writer.write(handle)
                    _, _, loaded = load_c3d(path)
                    self.assertAlmostEqual(loaded, rate, places=5)

    def test_reject_invalid_rates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'walk.c3d'
            path.touch()
            with patch.object(c3d, 'Reader') as reader:
                reader.return_value.get.return_value = None
                for rate in (0, -1, float('nan'), float('inf')):
                    reader.return_value.header.frame_rate = rate
                    with self.subTest(rate=rate), self.assertRaisesRegex(ValueError, 'point rate'):
                        load_c3d(path)
