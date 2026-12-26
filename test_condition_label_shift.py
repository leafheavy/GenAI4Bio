"""Small algebraic checks independent of training data and GPU availability."""

from importlib import import_module
import unittest

import numpy as np
import torch

from calibration_method import CALIBRATION_METHODS, SharedTranslation, read_selected_calibration
from experiment_b import StDiffPathSource

controlled = import_module("Condition&LabelDomainShift")


class ConditionLabelShiftTests(unittest.TestCase):
    def test_alpha_scales_both_sides_of_a_frozen_translation(self):
        method = CALIBRATION_METHODS["translation"]
        metadata = {"selected_delta": -0.25}
        self.assertEqual(read_selected_calibration(method, metadata), method.read_selected(metadata))
        self.assertIsNone(read_selected_calibration(method, metadata, 0)[0])
        for alpha in controlled.SWEEP:
            adapter, report = read_selected_calibration(method, metadata, alpha)
            self.assertEqual(report["selected_delta"], -0.25)
            if alpha == 0:
                continue
            x = torch.tensor([0.5, -0.125])
            v = torch.ones_like(x)
            shifted, velocity = adapter.push_forward(x, v)
            torch.testing.assert_close(shifted, x - 0.25 * alpha)
            torch.testing.assert_close(velocity, v)
            torch.testing.assert_close(adapter.inverse_condition(shifted), x)
            np.testing.assert_array_equal(adapter.forward_missing(x.numpy()), shifted.numpy())
        self.assertEqual(metadata, {"selected_delta": -0.25})

    def test_invalid_strengths_and_other_maps(self):
        for alpha in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                SharedTranslation(0.5, alpha)
        with self.assertRaisesRegex(ValueError, "Translation"):
            read_selected_calibration(CALIBRATION_METHODS["multiplication"], {"selected_scale": 2}, 0.5)

    def test_same_condition_worlds_have_different_hidden_labels(self):
        x = torch.tensor([[0.5, -1., -0.5], [0., 0.5, 1.]])
        observed = torch.tensor([True, False, True])
        source = StDiffPathSource(None, x.clone(), observed, ~observed, ("o", "m", "p"), ("1", "2"), {})
        expected = [(0, 0), (.2, .2), (.2, .1), (.2, 0), (.2, -.2), (0, .2)]
        for case, (a, b) in zip("ABCDEF", expected):
            shifted, reference = controlled.shift_target(source, case)
            y = shifted.target_expression
            torch.testing.assert_close(y[:, observed], x[:, observed] + a)
            torch.testing.assert_close(y[:, ~observed], x[:, ~observed] + b)
            torch.testing.assert_close(reference.inverse_condition(y[:, observed]), x[:, observed])
            torch.testing.assert_close(reference.forward_missing(x[:, ~observed]), y[:, ~observed])
            states, velocity = reference.push_forward(x, x)
            torch.testing.assert_close(states, y)
            torch.testing.assert_close(velocity, x)
        torch.testing.assert_close(source.target_expression, x)
