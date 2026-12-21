"""Checks for gene-level SpaDiT training and frozen, paired SC calibration."""

import contextlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

try:
    from anndata import AnnData
    from Dataloader import build_fold_data, build_gene_folds, preprocess_pair, scale_gene_local
    from calibration_method import SharedRotation
    import inference
    from metric import score_completion
    from prepare_observed_calibration import main as prepare
    from training import train_experiment
    from utils import load_json
except ModuleNotFoundError as error:
    raise unittest.SkipTest(f"SpaDiT dependencies unavailable: {error}") from error


class SpaDiTTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(13)
        self.sc = AnnData(rng.poisson(1, (11, 7)).astype(np.float32))
        self.st = AnnData(rng.poisson(4, (9, 7)).astype(np.float32))
        self.fold = build_gene_folds(self.sc.var_names, n_splits=2)[0]

    def fold_data(self):
        prepared = preprocess_pair(self.sc, self.st, method="spadit")
        return build_fold_data(prepared, self.fold, method="spadit")

    def test_held_out_spatial_values_only_affect_scoring(self):
        data = self.fold_data()
        observed = self.fold.train_indices
        np.testing.assert_array_equal(data.train_expression, data.spatial_expression[:, observed].T)
        np.testing.assert_array_equal(data.train_condition, data.spatial_condition[:, observed].T)
        self.st.X[:, self.fold.test_indices] += 1000
        changed = self.fold_data()
        self.assertFalse(np.array_equal(changed.spatial_expression, data.spatial_expression))
        for key in ("train_expression", "train_condition", "spatial_ground_truth", "spatial_condition"):
            np.testing.assert_array_equal(getattr(data, key), getattr(changed, key))

    def test_both_sc_inputs_are_mapped_before_pooling_and_noise_is_replayed(self):
        calls = []

        class Recorder(torch.nn.Module):
            input_size = 9

            def forward(self, state, t, profile, mean):
                calls.append((state.clone(), t, profile, mean))
                return profile[:, :self.input_size]

        data, fold = self.fold_data(), self.fold
        adapter = SharedRotation(0.2)
        spots = np.array([0, 3, 4, 6, 8])
        calibration = inference.FoldCalibration(adapter, spots, {})
        report, _ = inference._evaluate_spadit_completion(
            Recorder(), fold, data, calibration, seed=12, batch_size=3, num_steps=2,
            device=torch.device("cpu"), show_progress=False,
        )
        # Four missing genes in batches of three and one, two time steps per arm.
        self.assertEqual(len(calls), 8)
        noise = torch.randn(4, 9, generator=torch.Generator().manual_seed(12))
        sc = data.spatial_condition
        for offset, reference, row in zip((0, 4), (sc, adapter.forward_condition(sc)), report["by_method"]):
            initial = calls[offset:offset + 2]
            torch.testing.assert_close(torch.cat([c[0] for c in initial]), noise, rtol=0, atol=0)
            profiles = reference[:, fold.test_indices].T
            np.testing.assert_allclose(torch.cat([c[2] for c in initial]), profiles)
            np.testing.assert_allclose(initial[0][3], reference.mean(axis=0))
            expected = profiles[:, spots].T
            actual = data.spatial_expression[np.ix_(spots, fold.test_indices)]
            self.assertAlmostEqual(row["mse"], float(np.mean(((expected - actual) / 2) ** 2)), places=6)

    def test_training_preparation_and_paired_report_match_plain_inference(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.chdir(directory):
            root = Path(directory)
            evaluation = root / "results" / "spaDiT_evaluation_full_test"
            for module in ("prepare_observed_calibration", "inference"):
                self.enterContext(patch(f"{module}.DEFAULT_SPADIT_EVALUATION_DIR", evaluation))
            self.sc.write_h5ad(root / "sc.h5ad")
            self.st.write_h5ad(root / "st.h5ad")
            run = train_experiment(
                "spadit", sc_path=root / "sc.h5ad",
                spatial_path=root / "st.h5ad", device="cpu",
                train_params=dict(n_splits=2, epochs=2, batch_size=3, hidden_size=8, depth=1,
                                  num_heads=2, diffusion_steps=3, make_plots=False, show_progress=False),
            )
            self.assertEqual(run.relative_to(root).as_posix(), "results/spaDiT/dataset5_seed0")
            self.assertTrue((run / "checkpoints" / "fold_01.pt").is_file())
            self.assertFalse(evaluation.exists())
            calibration = evaluation / "calibration" / "dataset5_seed0_fold1"
            prepare(["--source-run-dir", str(run), "--device", "cpu"])
            self.assertTrue((calibration / "calibration.json").is_file())
            options = dict(checkpoint_dir=run / "checkpoints", device="cpu", show_progress=False)
            plain = inference.run_inference(**options)
            self.assertTrue((evaluation / run.name / "inference" / "prediction.csv").is_file())
            scores = inference.run_inference(**options, calibration_dirs=[calibration])
            directory = evaluation / "completion_metrics" / "dataset5_seed0_fold1"
            report = load_json(directory / "completion_summary.json")
            self.assertTrue((directory / "gene_metrics.csv").is_file())
            self.assertEqual(report["calibration_scope"], "sc_input_only")
            self.assertEqual(report["missing_genes"], list(self.fold.test_genes))
            self.assertEqual(set(scores.method), {"source_identity", "source_mmd"})
            missing = self.fold.test_indices
            truth = scale_gene_local(self.st.copy()).X
            mse, _ = score_completion(
                truth[:, missing], plain.values[:, missing], genes=self.fold.test_genes,
            )
            baseline, calibrated = report["by_method"]
            self.assertAlmostEqual(baseline["mse"], mse, places=6)
            self.assertAlmostEqual(
                report["paired_source_mmd_vs_identity"]["delta_mse"], mse - calibrated["mse"], places=6,
            )
            with self.assertRaisesRegex(ValueError, "duplicate"):
                inference.run_inference(**options, calibration_dirs=[calibration, calibration])

            other = root / "other"
            prepare(["--source-run-dir", str(run), "--fold", "2", "--output-dir", str(other), "--device", "cpu"])
            combined = root / "combined"
            inference.run_inference(**options, calibration_dirs=[other, calibration], output_dir=combined)
            summary = load_json(combined / "completion_summary.json")
            self.assertEqual([f["fold"] for f in summary["folds"]], [1, 2])
            overall = summary["overall"]["by_method"][0]
            expected = np.mean((plain.values - truth) ** 2)
            self.assertAlmostEqual(overall["mse"], float(expected), places=6)
            self.assertEqual(overall["gene_metrics"]["SPCC"]["defined_genes"], self.st.n_vars)
