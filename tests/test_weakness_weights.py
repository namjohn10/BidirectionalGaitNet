from unittest import TestCase

import torch

from train_backward_gaitnet import VAELearner, w_weakness


class TestWeaknessWeights(TestCase):
    @staticmethod
    def learner(names):
        return VAELearner(
            device=torch.device("cpu"), pose_dof=70, frame_num=60,
            num_paramstate=5, num_known_param=1, Forward_GaitNet=None,
            model=torch.nn.Linear(1, 1), param_names=names,
        )

    def test_unequal_groups_with_known_prefix(self):
        learner = self.learner([
            "gait_stride", "muscle_length_a", "muscle_length_b",
            "muscle_length_c", "muscle_force_a",
        ])
        conditions = torch.zeros(1, 5, requires_grad=True)
        loss = learner.condition_loss(conditions)
        loss.backward()
        weights = torch.tensor([[1., 1., 1., 1., w_weakness ** 2]])
        self.assertAlmostEqual(loss.item(), weights.mean().item())
        self.assertTrue(torch.allclose(conditions.grad, -2 * weights / 5))

    def test_force_group_before_length_group(self):
        learner = self.learner([
            "gait_stride", "muscle_force_a", "muscle_force_b",
            "muscle_length_a", "muscle_length_b",
        ])
        conditions = torch.eye(5)
        expected = torch.tensor([1., w_weakness ** 2, w_weakness ** 2, 1., 1.])
        for row, weight in zip(conditions, expected):
            self.assertAlmostEqual(learner.condition_loss(1 - row).item(), weight.item() / 5)

    def test_parameter_count_mismatch(self):
        with self.assertRaisesRegex(ValueError, "one parameter name"):
            self.learner(["gait_stride"])
