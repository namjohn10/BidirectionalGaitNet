import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from python import augument_raw_data


class AugmentedMotionTest(unittest.TestCase):
    def test_conditions_stay_in_the_per_trial_parameters(self):
        # Five cycles, with the first pose coordinate recording the frame.
        motion = np.zeros((150, 10))
        motion[:, 0] = np.arange(150)
        motion[:, -1] = np.arange(150) % 30 / 30
        params = np.array([[1.2, 0.9, 0.7]])
        adapter = SimpleNamespace(posToSixDof=lambda pose: pose.astype(np.float32))

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'trial.npz'
            np.savez(path, lengths=[len(motion)], params=params, motions=motion)
            with patch.object(augument_raw_data, 'env', adapter, create=True):
                for known in (0, 2):
                    with self.subTest(known=known):
                        [(poses, conditions)] = augument_raw_data.convertToRefinedMotion(path, known)
                        self.assertEqual(np.asarray(poses).dtype, np.float32)
                        np.testing.assert_allclose(poses, motion[30:90, :-1])
                        np.testing.assert_array_equal(conditions, params[0])
