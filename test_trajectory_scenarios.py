"""Numerical controls for three paths using a single frozen model and paired noise."""

from types import SimpleNamespace
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

import experiment_b as paired
import trajectory_scenarios as scenarios


class ScenarioTests(unittest.TestCase):
    def test_displacements_and_flow_chain_rule(self):
        t = np.linspace(0., 1., 9)
        x = np.zeros((len(t), 4, 2))
        for case, offset, rate in (
            ("A", np.full_like(t, .2), np.zeros_like(t)),
            ("B", .2 * t, np.full_like(t, .2)),
            ("C", .2 * np.sin(2 * np.pi * t), .4 * np.pi * np.cos(2 * np.pi * t)),
        ):
            states, velocity = scenarios.reference_path(case, (x, x + 1), t, .2)
            np.testing.assert_allclose(states[:, 0, 0], offset, atol=1e-12)
            np.testing.assert_allclose(velocity[:, 0, 0], 1 + rate)
            np.testing.assert_array_equal(scenarios.reference_path(case, x, t, .2), states)
        np.testing.assert_array_equal(scenarios.reference_path("C", x, t, .2)[[0, -1]], x[[0, -1]])
        np.testing.assert_array_equal(x, 0.)

    def test_three_cases_share_draws_and_keep_endpoints_distinct_from_risk(self):
        args = SimpleNamespace(
            cases=list("ABC"), delta=.25, fold=1, num_times=8, fit_samples=8, evaluation_samples=8,
            seed=1202, batch_size=16, max_spots=0, rff_features=0, ridge=1e-8, no_progress=True,
        )
        x = torch.tensor([[-.5, -.5], [0., .125], [.5, .25]])
        source = SimpleNamespace(
            sampler=object(), observed_mask=torch.tensor([True, False]), missing_mask=torch.tensor([False, True]),
            genes=("o", "m"), spot_names=("x", "y", "z"), target_expression=x,
        )
        calls = []

        def draw(model, condition, missing, noise, times, batch_size, *, calibration, include_endpoint):
            self.assertIs(model, source.sampler)
            self.assertEqual(condition[1], -1.)
            calls.append((condition[0].item(), noise.clone()))
            observed = condition[0] if calibration is None else calibration.inverse_condition(condition[0])
            y = noise[:, 1:].numpy() * .1 + observed.item()
            if calibration:
                y = calibration.forward_missing(y)
            path = np.repeat(y[None], len(times), axis=0)
            return path, np.zeros_like(path), y

        with TemporaryDirectory() as directory, patch("experiment_b._path_samples", side_effect=draw):
            resume = paired._SpotResume(Path(directory), {}, group_key="case")
            result = scenarios.evaluate_paths(args, source, [0, 1, 2], "source_flow", resume)
            replay = scenarios.evaluate_paths(args, source, [0, 1, 2], "source_flow", resume)
            self.assertEqual(len(calls), 9)
            self.assertTrue(result[3].equals(replay[3]))
        for i in range(3):
            unshifted, baseline, plugin = calls[3*i:3*i+3]
            self.assertEqual(baseline[0], unshifted[0] + args.delta)
            self.assertEqual(baseline[0], plugin[0])
            torch.testing.assert_close(unshifted[1], baseline[1])
            torch.testing.assert_close(unshifted[1], plugin[1])
        a, b, c = result[-1]
        self.assertAlmostEqual(a["L_path_calibrated"], 0.)
        self.assertAlmostEqual(b["L_path_calibrated"], .25**2 / 2)
        self.assertAlmostEqual(c["L_path_base"], (.25 * np.pi)**2, places=5)
        self.assertAlmostEqual(c["G_dyn"], 0.)
        for row in (a, b, c):
            self.assertAlmostEqual(row["reference_mse_calibrated"], 0.)
        for key in paired.METRICS:
            self.assertEqual(a[key + "_delta"], b[key + "_delta"])
            self.assertEqual(c[key + "_delta"], 0.)

    def test_returning_snapshots_preserve_the_endpoint_and_move_in_between(self):
        t = np.linspace(0, 1, 65)
        stationary = np.broadcast_to(np.linspace(-1, 1, 64)[None, :, None], (65, 64, 1))
        target = scenarios.reference_path("C", stationary, t, .2)
        result, _ = paired.compare_snapshots(
            t, stationary, stationary, target, fit_draws=32, n_waves=0, ridge=1e-8,
        )
        self.assertAlmostEqual(result["path_base"], (.2 * np.pi)**2, places=3)
        self.assertEqual(result["path_gain"], 0.)
        np.testing.assert_array_equal(target[-1], stationary[-1])


if __name__ == "__main__":
    unittest.main()
