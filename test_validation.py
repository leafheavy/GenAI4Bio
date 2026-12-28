"""Small checks for best-epoch restoration and the shared imputation gate."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from source_flow import score_validation_draws


class ValidationTests(unittest.TestCase):
    def test_training_mean_gate(self):
        y = torch.tensor([[-1.], [-.2], [.3], [.9]])
        for prediction, expected in ((y, True), (-y, False)):
            score = score_validation_draws(
                prediction, y, torch.tensor([0]), y.mean(0), ["g"], range(4),
                validation_loss=.3, num_noise_samples=16, batch_size=32,
            )
            self.assertEqual(score["passed"], expected)
            self.assertEqual(score["num_noise_samples"], 16)

    def test_stdiff_restores_best_model_and_optimizer(self):
        try:
            import training
            from stdiff_protocol import completed_stdiff_epoch, require_stdiff_performance
        except ModuleNotFoundError as exc:
            if exc.name not in {"scanpy", "anndata"}:
                raise
            self.skipTest(str(exc))
        model = training.build_model("stdiff", input_size=3, hidden_size=8, depth=1, num_heads=2)
        snapshots = []

        def validate(net, *args):
            snapshots.append({k: v.detach().clone() for k, v in net.state_dict().items()})
            return [0.8, 0.2, 0.5][len(snapshots) - 1]

        x = torch.rand(4, 3)
        with patch.object(training, "_stdiff_validation_loss", side_effect=validate):
            history, optimizer = training.train_one_fold(
                model, [(x, x)], method="stdiff", mask=np.array([1., 0., 1.]), learning_rate=.001,
                epochs=3, diffusion_steps=4, device=torch.device("cpu"), show_progress=False,
                validation_loader=[(x, x)],
            )
        self.assertEqual([r["selected_checkpoint"] for r in history], [0, 1, 0])
        for k, value in model.state_dict().items():
            torch.testing.assert_close(value, snapshots[1][k], rtol=0, atol=0)
        self.assertEqual({int(v["step"]) for v in optimizer.state.values()}, {2})
        ckpt = dict(epoch=2, training_stopped_epoch=3, validation_loss=.2,
                    checkpoint_selection="best_source_validation_loss")
        self.assertTrue(completed_stdiff_epoch(ckpt, 3))
        self.assertFalse(completed_stdiff_epoch(ckpt, 4))
        with self.assertRaises(ValueError):
            require_stdiff_performance(ckpt, 16)
        self.assertTrue(completed_stdiff_epoch({"epoch": 3}, 3))
