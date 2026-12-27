"""Small algebraic checks independent of training data and GPU availability."""

from importlib import import_module
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from calibration_method import CALIBRATION_METHODS, SharedTranslation, read_selected_calibration
from experiment_b import StDiffPathSource

controlled = import_module("Condition&LabelDomainShift")


class ConditionLabelShiftTests(unittest.TestCase):
    def test_reuse_preserves_float32_label_transport_and_separates_models(self):
        observed = torch.tensor([True, False])
        raw = np.array([0.125, -0.33333], dtype=np.float32).reshape(2, 1)
        source, target = object(), object()
        calls = []

        def generate(model, transform):
            calls.append((model, transform))
            states = raw if transform is None else transform.forward_missing(raw)
            path = states[None]
            if flow:
                path = (path.astype(np.float64), np.ones_like(path, dtype=np.float64))
            return path, states

        for flow in (True, False):
            calls.clear()
            with TemporaryDirectory() as directory:
                cache = controlled._FoldSamples(directory, observed)
                for case, (a, b) in controlled.CASES.items():
                    shift = controlled.ReferenceShift(case, a, b, torch.tensor([a, b]))
                    sample = cache.for_shift(shift)
                    for model, transform, offset in (
                        (source, None, 0), (source, SharedTranslation(.1), .1),
                        (source, SharedTranslation(.1, .5), .05), (target, shift, b),
                    ):
                        path, draws = sample(3, model, transform, generate)
                        expected = raw + offset
                        np.testing.assert_array_equal(draws, expected)
                        if flow:
                            path, velocity = path
                            np.testing.assert_array_equal(velocity, np.ones_like(path))
                            self.assertEqual(path.dtype, np.float64)
                        np.testing.assert_array_equal(path, expected[None])
                self.assertEqual(len(calls), 2 * 4)
                sample(4, source, None, generate)
                self.assertEqual(len(calls), 9)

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
