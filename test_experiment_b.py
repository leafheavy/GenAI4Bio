"""Numerical and pairing checks for Experiment B's shared path protocol."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from calibration_method import SharedTranslation
from experiment_b import (
    METRICS, RISK_COLUMNS, _SpotResume, _evaluate_paths, _paired_completion, _translation_observed_diagnostics, summarize,
)
from metric import unit_expression
from snapshot_path import compare_snapshots
from source_flow import TARGET_ALL_SPOTS, TARGET_HELD_OUT_SPOTS
from source_flow_training import split_target_spots, validate_heldout_target_split
from utils import load_json, save_json


class ExperimentBTests(unittest.TestCase):
    def test_path_gain_can_be_negative_with_exact_calibrated_endpoint(self):
        rng = np.random.default_rng(4321)
        time = np.linspace(0, 1, 21)
        z = rng.normal(size=(1, 128, 1))
        base = z + 0.1 + time[:, None, None] * 0.3
        calibrated = z + 0.3 + time[:, None, None] * 0.2
        target = z + 0.1 + time[:, None, None] * 0.4
        result, rows = compare_snapshots(time, base, calibrated, target, fit_draws=64, n_waves=0, ridge=1e-8)
        np.testing.assert_allclose(calibrated[-1], target[-1])
        np.testing.assert_allclose(
            [result["path_base"], result["path_cal"], result["path_gain"]], [0.005, 0.020, -0.015], atol=1e-8,
        )
        for row in rows:
            self.assertAlmostEqual(row["path_gain"], row["alignment"] - row["movement_cost"])

    def test_snapshot_estimator_uses_marginals_and_retains_midpath_motion(self):
        rng = np.random.default_rng(19)
        time = np.linspace(0, 1, 65)
        stationary = np.repeat(rng.standard_normal((1, 96, 1)), len(time), axis=0)
        moving = stationary + 0.2 * np.sin(2 * np.pi * time)[:, None, None]

        def evaluate(paths):
            return compare_snapshots(time, *paths, fit_draws=48, n_waves=0, ridge=1e-8)[0]

        result = evaluate((stationary, moving, moving))
        self.assertAlmostEqual(result["path_base"], (np.pi * 0.2) ** 2, places=3)
        self.assertAlmostEqual(result["path_cal"], 0)

        def permute(path):
            return np.stack([np.concatenate((rng.permutation(x[:48]), rng.permutation(x[48:]))) for x in path])

        shuffled = evaluate(tuple(permute(path) for path in (stationary, moving, moving)))
        for key in result:
            np.testing.assert_allclose(result[key], shuffled[key], atol=1e-8)

    def test_completion_deltas_use_metric_specific_paired_genes(self):
        base = pd.DataFrame({metric: [1.0, 3.0, 4.0] for metric in METRICS}, index=["A", "B", "C"])
        calibrated = base - 0.5
        calibrated.loc["B", "SPCC"] = 5.0
        calibrated.loc["A", "SPCC"] = np.nan
        base.loc["C", "SPCC"] = np.nan
        table, summary = _paired_completion(base, calibrated)
        self.assertEqual(summary["MSE"]["delta"], -0.5)
        self.assertEqual(summary["RMSE"]["delta"], -0.5)
        self.assertEqual(summary["SPCC"], {
            "base_mean": 3.0, "calibrated_mean": 5.0, "delta": 2.0, "paired_genes": 1,
        })
        self.assertTrue(np.isnan(table.loc["A", "SPCC_delta"]))

    def test_translation_endpoints_reuse_draws_and_leave_core_scores_unchanged(self):
        args = SimpleNamespace(
            fold=1, seed=0, max_spots=0, num_times=1, rff_features=0, batch_size=4,
            fit_samples=2, evaluation_samples=2, no_progress=True,
        )
        source = SimpleNamespace(
            sampler="source", missing_mask=torch.tensor([False, True]), genes=("O", "M"),
            target_expression=torch.tensor([[0.0, -0.75], [0.0, 0.25], [0.0, 0.75]]), spot_names=("a", "b", "c"),
        )
        spots = [0, 1, 2]
        base = np.array([[1.25, -0.25], [0.25, 0.75], [-0.50, 0.25]], dtype=np.float32)
        input_only = np.array([[-1.0, -0.5], [0.0, 0.25], [0.75, 1.0]], dtype=np.float32)
        translation = SharedTranslation(0.375)

        def sample(_model, _condition, _missing, spot, _times, _batch_size, *, calibration, include_endpoint):
            self.assertTrue(include_endpoint)
            endpoints = base[spot] if calibration is None else calibration.forward_condition(input_only[spot])
            return None, None, np.concatenate((np.array([5.0, -5.0], dtype=np.float32), endpoints))[:, None]

        time_row = {**dict.fromkeys(RISK_COLUMNS, 0.0), "time": 0.5, "time_weight": 1.0}
        inputs = [(spot, None, spot) for spot in spots]
        evaluate = (args, source, {1212: "target"}, [[], [], spots], "source_flow")
        device = torch.device("cpu")
        with (
            patch("experiment_b._spot_inputs", return_value=inputs),
            patch("experiment_b._path_samples", side_effect=sample) as sampler,
            patch("experiment_b._flow_time_scores", return_value=[time_row]),
        ):
            original = _evaluate_paths(*evaluate, translation, device)
            original_calls = sampler.call_count
            sampler.reset_mock()
            paired = _evaluate_paths(*evaluate, translation, device, translation_diagnostics=True)
            self.assertEqual(sampler.call_count, original_calls)
            sampler.reset_mock()
            identity = _evaluate_paths(*evaluate, None, device, translation_diagnostics=True)
            self.assertEqual(sampler.call_count, 2 * len(spots))

        self.assertIsNone(original[-1])
        for index in (2, 3, 4, 6):
            pd.testing.assert_frame_equal(original[index], paired[index])
        self.assertEqual(original[5], paired[5])
        self.assertEqual(paired[-1]["first_evaluation_draw_index"], args.fit_samples)
        first, mean = paired[-1]["by_k"]
        self.assertEqual([first["k"], mean["k"]], [1, 2])
        self.assertEqual(mean["arms"]["full_translation"]["paired_completion"], paired[5])

        truth = unit_expression(source.target_expression[:, 1].numpy())
        expected = {
            "baseline": base, "input_only": input_only,
            "output_only": translation.forward_condition(base),
            "full_translation": translation.forward_condition(input_only),
        }
        for report in (first, mean):
            for arm, values in expected.items():
                prediction = values[:, :report["k"]].mean(axis=1, dtype=np.float64)
                mse = float(np.mean((unit_expression(prediction) - truth) ** 2))
                arm_report = report["arms"][arm]
                self.assertAlmostEqual(arm_report["paired_completion"]["MSE"]["calibrated_mean"], mse)
                self.assertEqual(arm_report["preclip_outside_fraction"], np.mean(np.abs(prediction) > 1))
        for report in identity[-1]["by_k"]:
            for arm in report["arms"].values():
                self.assertEqual(arm, report["arms"]["baseline"])

    def test_observed_test_mmd_uses_only_selected_spots_and_measured_genes(self):
        source = SimpleNamespace(
            target_expression=torch.tensor([[-0.5, float("nan")], [0.9, float("nan")], [0.5, float("nan")]]),
            observed_mask=torch.tensor([True, False]),
        )
        source_test = np.array([[-0.75], [0.25]], dtype=np.float32)
        report = _translation_observed_diagnostics(source, np.array([0, 2]), source_test, bandwidth=0.5, delta=0.25)
        mmd = report["observed_test_mmd_squared"]
        self.assertEqual((mmd["source_rows"], mmd["target_spots"]), (2, 2))
        self.assertGreater(mmd["base"], 0.0)
        self.assertAlmostEqual(mmd["calibrated"], 0.0)
        self.assertAlmostEqual(mmd["delta"], -mmd["base"])

    def test_spot_resume_replays_noise_and_rejects_changed_settings(self):
        args = SimpleNamespace(
            fold=1, seed=81, max_spots=0, num_times=1, rff_features=0, batch_size=4,
            fit_samples=2, evaluation_samples=2, no_progress=True,
        )
        source = SimpleNamespace(
            sampler="source", observed_mask=torch.tensor([True, False]), missing_mask=torch.tensor([False, True]),
            genes=("O", "M"), spot_names=("a", "b", "c"),
            target_expression=torch.tensor([[0.1, -0.75], [0.2, 0.25], [0.3, 0.75]]),
        )
        invocation = (args, source, {1212: "target"}, [[], [], [0, 1, 2]], "source_flow", None, torch.device("cpu"))
        time_row = {**dict.fromkeys(RISK_COLUMNS, 0.0), "time": 0.5, "time_weight": 1.0}

        def sample(_model, _condition, missing, noise, *_settings, **_options):
            return None, None, noise[:, missing].numpy() / 2

        with (
            tempfile.TemporaryDirectory() as temporary,
            patch("experiment_b._path_samples", side_effect=sample) as sampler,
            patch("experiment_b._flow_time_scores", return_value=[time_row]),
        ):
            baseline = _evaluate_paths(*invocation, translation_diagnostics=True)
            sampler.reset_mock()

            def interrupt(*parameters, **kwargs):
                if sampler.call_count == 3:
                    raise InterruptedError("simulated shutdown")
                return sample(*parameters, **kwargs)

            sampler.side_effect = interrupt
            directory = Path(temporary) / "cache"
            metadata = {"settings": {"seed": args.seed}}
            partial = _SpotResume(directory, metadata)
            with partial.lock(), self.assertRaises(InterruptedError):
                _evaluate_paths(*invocation, translation_diagnostics=True, resume=partial)
            self.assertEqual(len(list(directory.glob("spot-*.npz"))), 1)

            changed = _SpotResume(directory, {"settings": {"seed": args.seed + 1}})
            with changed.lock(), self.assertRaisesRegex(ValueError, "metadata differs in settings"):
                _evaluate_paths(*invocation, translation_diagnostics=True, resume=changed)

            sampler.reset_mock(side_effect=True)
            sampler.side_effect = sample
            resume = _SpotResume(directory, metadata)
            with resume.lock():
                result = _evaluate_paths(*invocation, translation_diagnostics=True, resume=resume)
            self.assertEqual(sampler.call_count, 4)
            for index in (2, 3, 4, 6):
                pd.testing.assert_frame_equal(baseline[index], result[index], check_exact=True)
            self.assertEqual(baseline[5], result[5])
            self.assertEqual(baseline[-1], result[-1])

    def test_target_spot_protocol_requires_complete_split(self):
        train, validation, test = split_target_spots(20, seed=5)
        experiment = {
            "training_domain": "target", "settings": {"split_seed": 5},
            "target_spot_split": {"protocol": TARGET_HELD_OUT_SPOTS, "seed": 5},
        }
        checkpoint = {
            "training_domain": "target", "training_settings": {"split_seed": 5},
            "target_spot_protocol": TARGET_HELD_OUT_SPOTS,
            "train_indices": train, "validation_indices": validation, "target_transfer_spot_indices": test,
        }
        actual = validate_heldout_target_split(checkpoint, experiment, 20, split_seed=5)
        np.testing.assert_array_equal(actual[0], train.numpy())
        with self.assertRaises(ValueError):
            validate_heldout_target_split(dict(checkpoint, validation_indices=validation[:-1]), experiment, 20, split_seed=5)
        with self.assertRaises(ValueError):
            validate_heldout_target_split(dict(checkpoint, target_spot_protocol=TARGET_ALL_SPOTS), experiment, 20, split_seed=5)

    def test_five_fold_summary_preserves_target_seed_replicates_and_fold_weights(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            genes = list("abcdef")
            directories = []
            for fold, missing in enumerate([genes[:2], genes[2:3], genes[3:4], genes[4:5], genes[5:]], 1):
                reference = {
                    "protocol_version": 1, "method": "source_flow", "dataset": "synthetic", "fold": fold,
                    "split_seed": 0, "source_run_dir": "source", "data_hashes": {}, "genes": genes,
                    "missing_genes": missing, "settings": {}, "target_spot_protocol": TARGET_HELD_OUT_SPOTS,
                    "target_split": {}, "evaluated_spot_indices": [1, 2], "path_estimator": "ode_galerkin_midpoint",
                    "model_config": {}, "flow_mode": "missing-only", "time_grid": [0.5], "endpoint_scale": "unit",
                    "target_runs": [{"model_seed": seed, "run_dir": str(seed)} for seed in (1, 2)],
                    "calibration": {"method": "translation", "seed": 0, "max_fit_rows": 0},
                    "path_by_seed": [{"target_seed": seed, **dict.fromkeys(RISK_COLUMNS, float(fold * seed))} for seed in (1, 2)],
                    "paired_completion": {metric: {
                        "base_mean": float(fold), "calibrated_mean": float(2 * fold), "delta": float(fold),
                        "paired_genes": len(missing),
                    } for metric in METRICS},
                }
                directories.append(root / str(fold))
                save_json(reference, directories[-1] / "summary.json")
            summarize(directories, root / "aggregate")
            summarize(directories, root / "aggregate")  # A verified rerun can regenerate grid tables.
            summary = load_json(root / "aggregate" / "summary.json")
            self.assertEqual(summary["paired_completion"]["MSE"]["delta"], 3.0)
            self.assertEqual(summary["path_across_target_seeds"]["G_dyn"]["mean"], 4.5)
            self.assertAlmostEqual(summary["path_across_target_seeds"]["G_dyn"]["sample_std"], np.sqrt(4.5))
            with self.assertRaises(ValueError):
                summarize(directories[:-1], root / "incomplete")

    def test_stdiff_snapshot_callback_preserves_original_chain(self):
        try:
            from Dataloader import get_data_loader
            from inference import sample_stdiff
            from model import build_model, build_noise_scheduler
        except ModuleNotFoundError as error:
            self.skipTest(str(error))
        mask = np.array([1.0, 0.0, 1.0], dtype=np.float32)
        condition = np.array([[0.2, -1.0, 0.7], [-0.4, -1.0, 0.1]], dtype=np.float32)
        device = torch.device("cpu")
        model = build_model("stdiff", input_size=3, hidden_size=8, depth=1, num_heads=2)
        scheduler = build_noise_scheduler("stdiff", 4)
        snapshots = []

        def sample(callback=None):
            loader = get_data_loader(condition, condition, batch_size=2, is_shuffle=False)
            return sample_stdiff(
                model, loader, scheduler, mask=mask, ground_truth=condition, device=device,
                num_steps=4, sample_shape=condition.shape, show_progress=False,
                generator=torch.Generator().manual_seed(11), snapshot_callback=callback,
            )

        endpoint = sample()
        observed = sample(lambda step, state: snapshots.append((step, state.clone().numpy())))
        np.testing.assert_array_equal(endpoint, observed)
        np.testing.assert_array_equal(endpoint, snapshots[-1][1])
        self.assertEqual([step for step, _ in snapshots], list(range(5)))
        for _, states in snapshots:
            np.testing.assert_array_equal(states[:, mask.astype(bool)], condition[:, mask.astype(bool)])


if __name__ == "__main__":
    unittest.main()
