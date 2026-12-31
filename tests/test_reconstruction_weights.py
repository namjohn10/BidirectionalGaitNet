from unittest import TestCase

import torch

from train_backward_gaitnet import VAELearner, w_arm, w_toe, w_v


class TestReconstructionWeights(TestCase):
    @staticmethod
    def weights(frames):
        learner = VAELearner(
            device=torch.device("cpu"), pose_dof=70, frame_num=frames,
            num_paramstate=2, num_known_param=1, Forward_GaitNet=None,
            model=torch.nn.Linear(1, 1),
        )
        return learner.init_w

    def test_default_weights_follow_frame_major_layout(self):
        expected = torch.ones(70)
        expected[[6, 8]] = w_v
        expected[[22, 23, 35, 36]] = w_toe
        expected[63:] = w_arm
        weights = self.weights(60).view(60, 70)
        self.assertTrue(torch.equal(weights, expected.expand_as(weights)))

    def test_same_joint_has_same_weight_in_each_frame(self):
        frames = 3
        weights = self.weights(frames)
        self.assertEqual(weights.numel(), frames * 70)
        # Reproduce the training input layout: flatten a [frame, DoF] matrix.
        for frame in range(frames):
            diff = torch.zeros(frames, 70)
            diff[frame, 6] = 1
            squared_error = (diff.flatten() * weights).square().sum()
            self.assertAlmostEqual(squared_error.item(), w_v ** 2)
