import tempfile
import unittest
from pathlib import Path

import numpy as np

from python.motion_batches import save_motion_batches


class MotionBatchTests(unittest.TestCase):
    def test_batch_boundaries_and_pairing(self):
        for count, sizes in [(0, []), (1, [1]), (4096, [4096]),
                             (4097, [4096, 1]), (8194, [4096, 4096, 2])]:
            with self.subTest(count=count), tempfile.TemporaryDirectory() as folder:
                records = (([[i, i + 1]], [-i]) for i in range(count))
                save_motion_batches(records, folder, "trial", start_index=176)
                files = sorted(Path(folder).glob("*.npz"))
                self.assertEqual(len(files), len(sizes))
                offset = 0
                for index, (path, size) in enumerate(zip(files, sizes), 176):
                    self.assertEqual(path.name, f"trial_{index}.npz")
                    ids = np.arange(offset, offset + size)
                    with np.load(path) as data:
                        self.assertEqual(data["motions"].shape, (size, 1, 2))
                        np.testing.assert_array_equal(data["motions"][:, 0, 0], ids)
                        np.testing.assert_array_equal(data["params"][:, 0], -ids)
                    offset += size
