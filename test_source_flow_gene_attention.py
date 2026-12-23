"""Architecture and row-separability checks for the source-flow backbone."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

try:
    from .calibration_method import (
        CALIBRATION_METHODS, SharedMultiplication, calibration_filename, calibration_outputs, freeze_observed_calibration,
        prepared_calibration_method,
    )
    from .metric import calibration_rank_correlations, fixed_rbf_mmd_squared, summarize_cross_dataset_correlations
    from .source_flow import (
        FULL_GENE_FLOW,
        GENE_ATTENTION_ARCHITECTURE,
        LEGACY_BATCH_ATTENTION_ARCHITECTURE,
        MISSING_ONLY_FLOW,
        SourceFlowODESampler,
        build_source_flow_model,
        conditional_flow_matching_loss,
        load_source_flow_checkpoint,
        source_flow_architecture,
        source_flow_model_config_from_checkpoint,
    )
    from .source_flow_gene_attention import (
        GeneAttention,
        GeneAttentionSourceFlowBackbone,
    )
except ImportError:
    from calibration_method import (
        CALIBRATION_METHODS, SharedMultiplication, calibration_filename, calibration_outputs, freeze_observed_calibration,
        prepared_calibration_method,
    )
    from metric import calibration_rank_correlations, fixed_rbf_mmd_squared, summarize_cross_dataset_correlations
    from source_flow import (
        FULL_GENE_FLOW,
        GENE_ATTENTION_ARCHITECTURE,
        LEGACY_BATCH_ATTENTION_ARCHITECTURE,
        MISSING_ONLY_FLOW,
        SourceFlowODESampler,
        build_source_flow_model,
        conditional_flow_matching_loss,
        load_source_flow_checkpoint,
        source_flow_architecture,
        source_flow_model_config_from_checkpoint,
    )
    from source_flow_gene_attention import GeneAttention, GeneAttentionSourceFlowBackbone


def small_gene_attention_config() -> dict[str, object]:
    return {
        "architecture": GENE_ATTENTION_ARCHITECTURE,
        "input_size": 5,
        "condition_size": 5,
        "hidden_size": 12,
        "depth": 2,
        "num_heads": 3,
        "mlp_ratio": 2.0,
        "time_embedding_scale": 1000.0,
    }


def randomize_parameters(model: torch.nn.Module, seed: int = 7) -> None:
    """Make every path non-trivial; DiT output/gates start at exactly zero."""

    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(mean=0.0, std=0.12, generator=generator)


def passing_source_performance() -> dict[str, object]:
    return {
        "passed": True,
        "validation_cfm_loss": 0.5,
        "relative_mse": 0.8,
        "median_SPCC": 0.2,
        "quality_thresholds": {
            "max_relative_mse": 1.0,
            "min_median_SPCC": 0.0,
        },
        "context": {"evaluation_domain": "source_validation"},
    }


class GeneAttentionArchitectureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = small_gene_attention_config()
        self.model = build_source_flow_model(self.config).eval()
        randomize_parameters(self.model)

    def test_builder_selects_gene_attention_explicitly(self) -> None:
        self.assertEqual(self.model.architecture, GENE_ATTENTION_ARCHITECTURE)
        self.assertTrue(self.model.row_separable)
        self.assertIsInstance(
            self.model.backbone, GeneAttentionSourceFlowBackbone
        )
        self.assertEqual(self.model.backbone.attention_axis, "genes")
        self.assertTrue(
            any(
                key.startswith("backbone.blks.0.attn.qkv.")
                for key in self.model.state_dict()
            )
        )

    def test_sdpa_matches_explicit_scaled_softmax_attention(self) -> None:
        attention = GeneAttention(hidden_size=12, num_heads=3).eval()
        randomize_parameters(attention, seed=11)
        tokens = torch.randn(2, 5, 12, generator=torch.Generator().manual_seed(13))

        actual = attention(tokens)
        batch, genes, hidden = tokens.shape
        qkv = attention.qkv(tokens).reshape(
            batch, genes, 3, attention.num_heads, attention.head_size
        )
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        weights = torch.softmax(
            (query @ key.transpose(-2, -1)) * attention.scale,
            dim=-1,
        )
        expected = attention.proj(
            (weights @ value).transpose(1, 2).reshape(batch, genes, hidden)
        )

        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_one_spot_does_not_depend_on_other_batch_rows(self) -> None:
        generator = torch.Generator().manual_seed(19)
        anchor_x = torch.randn(1, 5, generator=generator)
        anchor_condition = torch.randn(1, 5, generator=generator)
        peers_x = torch.randn(4, 5, generator=generator)
        peers_condition = torch.randn(4, 5, generator=generator)

        single = self.model(
            anchor_x,
            torch.tensor([0.37]),
            anchor_condition,
        )
        combined = self.model(
            torch.cat((anchor_x, peers_x), dim=0),
            torch.tensor([0.37, 0.01, 0.29, 0.68, 0.93]),
            torch.cat((anchor_condition, peers_condition), dim=0),
        )
        torch.testing.assert_close(single[0], combined[0], rtol=1e-6, atol=1e-6)

    def test_batch_permutation_and_chunking_do_not_change_outputs(self) -> None:
        generator = torch.Generator().manual_seed(23)
        x = torch.randn(7, 5, generator=generator)
        condition = torch.randn(7, 5, generator=generator)
        times = torch.rand(7, generator=generator)
        expected = self.model(x, times, condition)

        permutation = torch.tensor([5, 2, 0, 6, 1, 4, 3])
        permuted = self.model(
            x[permutation], times[permutation], condition[permutation]
        )
        torch.testing.assert_close(
            permuted, expected[permutation], rtol=1e-6, atol=1e-6
        )

        chunked = torch.cat(
            (
                self.model(x[:2], times[:2], condition[:2]),
                self.model(x[2:6], times[2:6], condition[2:6]),
                self.model(x[6:], times[6:], condition[6:]),
            ),
            dim=0,
        )
        torch.testing.assert_close(chunked, expected, rtol=1e-6, atol=1e-6)

    def test_cross_spot_input_gradients_are_zero(self) -> None:
        generator = torch.Generator().manual_seed(29)
        x = torch.randn(4, 5, generator=generator, requires_grad=True)
        condition = torch.randn(4, 5, generator=generator)
        times = torch.rand(4, generator=generator)
        self.model(x, times, condition)[1].sum().backward()

        self.assertGreater(float(x.grad[1].abs().sum()), 0.0)
        torch.testing.assert_close(x.grad[0], torch.zeros_like(x.grad[0]))
        torch.testing.assert_close(x.grad[2:], torch.zeros_like(x.grad[2:]))

    def test_flow_matching_training_path_backpropagates(self) -> None:
        train_model = build_source_flow_model(self.config)
        target = torch.randn(3, 5)
        condition = torch.randn(3, 5)
        loss, details = conditional_flow_matching_loss(
            train_model, target, condition
        )
        loss.backward()

        self.assertEqual(tuple(details["predicted_velocity"].shape), (3, 5))
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(
            any(
                parameter.grad is not None
                and bool(torch.isfinite(parameter.grad).all())
                for parameter in train_model.parameters()
            )
        )

    def test_gene_aligned_multichannel_condition_is_supported(self) -> None:
        config = small_gene_attention_config()
        config["condition_size"] = 10
        model = build_source_flow_model(config)
        output = model(
            torch.randn(3, 5),
            torch.rand(3),
            torch.randn(3, 10),
        )
        self.assertEqual(tuple(output.shape), (3, 5))
        self.assertEqual(model.backbone.condition_channels, 2)


class SourceFlowCheckpointArchitectureTests(unittest.TestCase):
    def test_untagged_gene_checkpoint_is_inferred_from_state_dict(self) -> None:
        config = small_gene_attention_config()
        model = build_source_flow_model(config)
        untagged = dict(config)
        del untagged["architecture"]
        resolved = source_flow_model_config_from_checkpoint(
            {
                "model_config": untagged,
                "model_state_dict": model.state_dict(),
            }
        )
        self.assertEqual(resolved["architecture"], GENE_ATTENTION_ARCHITECTURE)

    def test_untagged_gene_checkpoint_loads_strictly_and_passes_boundary_gate(
        self,
    ) -> None:
        config = small_gene_attention_config()
        original = build_source_flow_model(config)
        untagged = dict(config)
        del untagged["architecture"]
        checkpoint = {
            "method": "source_flow",
            "model_config": untagged,
            "model_state_dict": original.state_dict(),
            "source_performance": passing_source_performance(),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gene.pt"
            torch.save(checkpoint, path)
            sampler, restored, loaded = load_source_flow_checkpoint(
                str(path),
                device=torch.device("cpu"),
                require_row_separable=True,
            )

        self.assertTrue(sampler.row_separable)
        self.assertTrue(restored.row_separable)
        self.assertEqual(restored.flow_mode, FULL_GENE_FLOW)
        self.assertIsNone(restored.observed_mask)
        self.assertEqual(
            loaded["model_config"]["architecture"],
            GENE_ATTENTION_ARCHITECTURE,
        )
        for expected, actual in zip(
            original.state_dict().values(), restored.state_dict().values()
        ):
            torch.testing.assert_close(actual, expected)

    def test_declared_architecture_must_match_state_dict(self) -> None:
        model = build_source_flow_model(small_gene_attention_config())
        wrong_config = small_gene_attention_config()
        wrong_config["architecture"] = LEGACY_BATCH_ATTENTION_ARCHITECTURE
        with self.assertRaisesRegex(ValueError, "metadata disagrees"):
            source_flow_model_config_from_checkpoint(
                {
                    "model_config": wrong_config,
                    "model_state_dict": model.state_dict(),
                }
            )

    def test_missing_architecture_defaults_to_legacy_batch_attention(self) -> None:
        self.assertEqual(
            source_flow_architecture({}), LEGACY_BATCH_ATTENTION_ARCHITECTURE
        )

    def test_boundary_gate_rejects_legacy_checkpoint_before_model_import(self) -> None:
        checkpoint = {
            "method": "source_flow",
            "model_config": {
                "architecture": LEGACY_BATCH_ATTENTION_ARCHITECTURE,
                "input_size": 5,
                "hidden_size": 12,
            },
            "model_state_dict": {
                "backbone.in_layer.0.weight": torch.zeros(12, 5)
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.pt"
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "row-separable"):
                load_source_flow_checkpoint(
                    str(path),
                    device=torch.device("cpu"),
                    require_row_separable=True,
                )


class MissingOnlyFlowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.mask = torch.tensor([True, False, True, True, False])
        self.config = {**small_gene_attention_config(), "flow_mode": MISSING_ONLY_FLOW}
        self.model = build_source_flow_model(self.config, observed_mask=self.mask)
        randomize_parameters(self.model)
        self.target = torch.tensor([
            [-1.0, 0.3, 0.8, 0.6, -0.7],
            [0.2, -0.6, -0.3, 0.1, 0.9],
        ])
        self.condition = torch.where(self.mask, self.target, -1.0)
        self.noise = torch.randn(self.target.shape, generator=torch.Generator().manual_seed(31))

    def test_default_mode_and_full_gene_option(self) -> None:
        try:
            from .source_flow_training import SourceFlowTrainSettings, _build_parser
        except ImportError:
            from source_flow_training import SourceFlowTrainSettings, _build_parser

        self.assertEqual(SourceFlowTrainSettings().flow_mode, MISSING_ONLY_FLOW)
        parser = _build_parser()
        args = ["--output-dir", "unused"]
        self.assertEqual(parser.parse_args(args).flow_mode, MISSING_ONLY_FLOW)
        self.assertEqual(
            parser.parse_args(args + ["--flow-mode", FULL_GENE_FLOW]).flow_mode,
            FULL_GENE_FLOW,
        )
        full = build_source_flow_model(
            {**self.config, "flow_mode": FULL_GENE_FLOW}, observed_mask=self.mask
        )
        loss, details = conditional_flow_matching_loss(
            full, self.target, self.condition, source_noise=self.noise,
            times=torch.tensor([0.25, 0.75]),
        )
        torch.testing.assert_close(details["target_velocity"], self.target - self.noise)
        torch.testing.assert_close(loss, (details["predicted_velocity"] - details["target_velocity"]).square().mean())
        self.assertIsNone(full.observed_mask)

    def test_loss_and_path_are_restricted_to_missing_genes(self) -> None:
        times = torch.tensor([0.25, 0.75])
        loss, details = conditional_flow_matching_loss(
            self.model, self.target, self.condition, source_noise=self.noise, times=times,
        )
        missing = ~self.mask
        for key in ("source_noise", "state"):
            self.assertTrue(torch.equal(details[key][:, self.mask], self.condition[:, self.mask]))
        torch.testing.assert_close(
            details["state"][:, missing],
            ((1 - times[:, None]) * self.noise + times[:, None] * self.target)[:, missing],
        )
        torch.testing.assert_close(details["target_velocity"][:, missing], (self.target - self.noise)[:, missing])
        for key in ("target_velocity", "predicted_velocity"):
            self.assertEqual(torch.count_nonzero(details[key][:, self.mask]).item(), 0)
        expected = (details["predicted_velocity"] - details["target_velocity"])[:, missing].square().mean()
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue(any(
            parameter.grad is not None and parameter.grad.abs().sum() > 0
            for parameter in self.model.parameters()
        ))

    def test_endpoint_only_refills_every_internal_step(self) -> None:
        calibrated = torch.where(self.mask, self.condition - 0.25, -1.0)
        expected = calibrated[:, self.mask]
        # Force a nonzero observed proposal, even though its loss is masked.
        with torch.no_grad():
            self.model.backbone.out_layer.linear.bias.add_(2.0)
        for method, stages in (("rk4", 4), ("midpoint", 2), ("euler", 1)):
            with self.subTest(method=method):
                sampler = SourceFlowODESampler(self.model, method=method, num_steps=3)
                with patch.object(self.model, "project_observed", wraps=self.model.project_observed) as project:
                    endpoint = sampler(self.noise, calibrated)
                calls = project.call_args_list
                self.assertEqual(len(calls), 1 + 3 * (stages + 1))
                for i in range(3):
                    first = 1 + i * (stages + 1)
                    self.assertTrue(torch.equal(calls[first].args[0][:, self.mask], expected))
                    proposal = calls[first + stages].args[0]
                    self.assertFalse(torch.equal(proposal[:, self.mask], expected))
                self.assertTrue(torch.equal(endpoint[:, self.mask], expected))

    def test_refill_matches_masked_velocity_for_path_and_gradients(self) -> None:
        try:
            from torchdiffeq import odeint
        except ImportError:
            self.skipTest("torchdiffeq is unavailable.")
        times = (0.0, 0.13, 0.5, 0.51, 1.0)
        noise = self.noise.clone().requires_grad_()
        condition = torch.where(self.mask, self.condition - 0.25, -1.0).requires_grad_()

        def gradients(states):
            loss = states[..., ~self.mask].square().sum()
            return torch.autograd.grad(loss, (noise, condition))

        for method in ("rk4", "midpoint", "euler"):
            with self.subTest(method=method):
                sampler = SourceFlowODESampler(self.model, method=method, num_steps=4)
                path = sampler.integrate_trajectory(noise, condition, times)
                reference = odeint(
                    lambda t, x: self.model(x, t, condition),
                    self.model.project_observed(noise, condition),
                    torch.tensor(times), method=method, options={"step_size": 0.25},
                )
                torch.testing.assert_close(path, reference)
                torch.testing.assert_close(gradients(path), gradients(reference))

    def test_rk4_and_calibration_keep_observed_genes_fixed(self) -> None:
        try:
            from .flow_path_comparison import _path_samples
            from .calibration_method import SharedTranslation
        except ImportError:
            from flow_path_comparison import _path_samples
            from calibration_method import SharedTranslation

        sampler = SourceFlowODESampler(self.model, num_steps=4)
        calibrated = self.condition.clone()
        calibrated[:, self.mask] -= 0.25
        expected_observed = calibrated[:, self.mask]

        def check_observed(_module, args):
            self.assertTrue(torch.equal(args[0][:, self.mask], expected_observed))

        hook = self.model.backbone.register_forward_pre_hook(check_observed)
        try:
            times = (0.0, 0.5, 1.0)
            path = sampler.integrate_trajectory(self.noise, calibrated, times)
            self.assertTrue(torch.equal(path[..., self.mask], expected_observed.expand(len(times), -1, -1)))
            self.assertTrue(torch.equal(sampler.integrate_to(self.noise, calibrated, 0.0), path[0]))
            _, _, endpoints = _path_samples(
                sampler, self.condition, ~self.mask, self.noise, (0.5,), batch_size=2,
                calibration=SharedTranslation(0.25), include_endpoint=True,
            )
        finally:
            hook.remove()
        np.testing.assert_allclose(endpoints, (path[-1, :, ~self.mask] + 0.25).detach().numpy(), atol=1e-6)

    def test_checkpoint_restores_flow_mode_and_fold_mask(self) -> None:
        with self.assertRaisesRegex(ValueError, "fold mask"):
            build_source_flow_model(self.config)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing.pt"
            torch.save({
                "method": "source_flow",
                "model_config": self.config,
                "model_state_dict": self.model.state_dict(),
                "mask": self.mask.numpy(),
                "source_performance": passing_source_performance(),
            }, path)
            sampler, restored, checkpoint = load_source_flow_checkpoint(
                str(path), device=torch.device("cpu"), require_row_separable=True,
            )
        self.assertEqual(checkpoint["model_config"]["flow_mode"], MISSING_ONLY_FLOW)
        self.assertEqual(sampler.flow_mode, MISSING_ONLY_FLOW)
        self.assertTrue(torch.equal(restored.observed_mask, self.mask))
        torch.testing.assert_close(
            restored(self.noise, 0.5, self.condition), self.model(self.noise, 0.5, self.condition),
        )


class GeneLocalPreprocessingTests(unittest.TestCase):
    def test_source_augmentation_is_opt_in(self) -> None:
        try:
            import numpy as np
            from anndata import AnnData
            try:
                from .Dataloader import preprocess_pair
            except ImportError:
                from Dataloader import preprocess_pair
        except ModuleNotFoundError as error:
            self.skipTest(f"Preprocessing dependencies unavailable: {error}")

        source = AnnData(np.array([[0, 2], [3, 4], [5, 6]], dtype=np.float32))
        spatial = AnnData(np.array([[1, 2], [3, 0]], dtype=np.float32))
        default = preprocess_pair(source, spatial, method="stdiff", noise_std=10.0)
        augmented = preprocess_pair(source, spatial, method="stdiff", augment_source=True)

        self.assertEqual(default.seq_array.shape, source.shape)
        self.assertEqual(augmented.seq_array.shape[0], 2 * source.n_obs)
        np.testing.assert_array_equal(augmented.seq_array[:source.n_obs], default.seq_array)
        shifted_log = np.log1p(source.X + 10.0)
        np.testing.assert_allclose(
            augmented.seq_array[source.n_obs:], shifted_log / (1.0 + shifted_log)
        )
        np.testing.assert_array_equal(augmented.spatial_array, default.spatial_array)
        self.assertEqual(source.X[0, 0], 0.0)

    def test_hidden_raw_genes_cannot_change_kept_condition(self) -> None:
        try:
            import numpy as np
            from anndata import AnnData
            try:
                from .Dataloader import (
                    GENE_LOCAL_PREPROCESSING,
                    LEGACY_PREPROCESSING,
                    preprocess_pair,
                )
            except ImportError:
                from Dataloader import (
                    GENE_LOCAL_PREPROCESSING,
                    LEGACY_PREPROCESSING,
                    preprocess_pair,
                )
        except ModuleNotFoundError as error:
            self.skipTest(f"Preprocessing dependencies unavailable: {error}")

        def expression(values):
            adata = AnnData(np.asarray(values, dtype=np.float32))
            adata.var_names = ["keep", "pseudo", "missing"]
            adata.obs_names = ["spot_a", "spot_b"]
            return adata

        source = expression([[1, 2, 3], [4, 5, 6]])
        original = expression([[4, 8, 12], [2, 3, 5]])
        changed = expression([[4, 800, 1200], [2, 300, 500]])
        safe_a = preprocess_pair(
            source, original, method="stdiff", preprocessing=GENE_LOCAL_PREPROCESSING
        )
        safe_b = preprocess_pair(
            source, changed, method="stdiff", preprocessing=GENE_LOCAL_PREPROCESSING
        )
        np.testing.assert_array_equal(safe_a.spatial_array[:, 0], safe_b.spatial_array[:, 0])

        old_a = preprocess_pair(
            source, original, method="stdiff", preprocessing=LEGACY_PREPROCESSING
        )
        old_b = preprocess_pair(
            source, changed, method="stdiff", preprocessing=LEGACY_PREPROCESSING
        )
        self.assertFalse(np.array_equal(old_a.spatial_array[:, 0], old_b.spatial_array[:, 0]))


class FixedPathVelocityTests(unittest.TestCase):
    def test_gauge_removes_rotation_and_retains_translation(self) -> None:
        import numpy as np

        try:
            from .flow_path_comparison import _compare_time
        except ImportError:
            from flow_path_comparison import _compare_time

        # Uniform angles give zero weak moments for the tangential rotation.
        angles = np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)
        points = np.column_stack((np.cos(angles), np.sin(angles)))
        validation_angles = angles + np.pi / 128
        validation = np.column_stack((np.cos(validation_angles), np.sin(validation_angles)))
        states = np.concatenate((points, validation))
        rotation = np.column_stack((-states[:, 1], states[:, 0]))
        translation = np.broadcast_to([1.0, -2.0], states.shape)
        no_waves = np.empty((0, 2))
        result = _compare_time(
            states, rotation, states, translation, len(points), no_waves, no_waves, 1e-9
        )

        self.assertAlmostEqual(result["half_squared_velocity_gap"], 2.5, places=7)
        self.assertLess(result["source_weak_residual_rms"], 1e-8)
        self.assertLess(result["target_weak_residual_rms"], 1e-8)

    def test_calibrated_velocity_uses_the_baseline_comparison_points(self) -> None:
        import numpy as np

        try:
            from .flow_path_comparison import _compare_time
        except ImportError:
            from flow_path_comparison import _compare_time

        states = np.array([[-2.0], [-1.0], [1.0], [2.0]] * 2)
        shifted_states = states + 10.0
        no_waves = np.empty((0, 1))
        scores = _compare_time(
            states, states, states, np.zeros_like(states), 4, no_waves, no_waves, 1e-12,
            calibrated_source=(shifted_states, shifted_states),
        )

        # Both source fields are u(x)=x. Moving the midpoint would change the score.
        self.assertAlmostEqual(scores["half_squared_velocity_gap"], 1.25, places=7)
        self.assertAlmostEqual(scores["calibrated_half_squared_velocity_gap"], 1.25, places=7)
        self.assertAlmostEqual(scores["half_squared_velocity_gap_reduction"], 0.0, places=7)


class CompletionBatchingTests(unittest.TestCase):
    def test_batching_preserves_draws_conditions_spot_order_and_translation_arms(self) -> None:
        try:
            from . import flow_path_comparison as flow
        except ImportError:
            import flow_path_comparison as flow

        calls = []

        def trajectory(noise, condition, times):
            self.assertEqual(times, (0.0, 1.0))
            calls.append((noise.clone(), condition.clone()))
            return torch.stack((noise, noise / 5 + condition.roll(1, dims=1)))

        observed = torch.tensor([True, False, True, False, True])
        source = SimpleNamespace(
            genes=tuple("abcde"), observed_mask=observed, missing_mask=~observed,
            target_expression=torch.linspace(-0.9, 0.9, 35).reshape(7, 5),
            sampler=SimpleNamespace(row_separable=True, integrate_trajectory=trajectory),
        )
        spots = np.array([6, 1, 3, 5, 4, 2, 0])
        translation = flow.SharedTranslation(0.125)
        for draws, batch_size, sizes in (
            (1, 4, [4, 3]), (2, 5, [4, 4, 4, 2]), (5, 2, [2, 2, 1] * 7),
        ):
            with self.subTest(draws=draws, batch_size=batch_size):
                args = SimpleNamespace(fold=1, fit_samples=3, evaluation_samples=draws, batch_size=batch_size, seed=42)
                generator = torch.Generator().manual_seed(args.seed)
                expected_noise = torch.cat([
                    torch.randn(args.fit_samples + draws, 5, generator=generator)[args.fit_samples:] for _ in spots
                ])
                masked = torch.where(observed, source.target_expression[spots], -1.0)
                for calibration in (None, translation):
                    calls.clear()
                    result = np.stack(list(flow._completion_endpoints(
                        args, source, source.sampler, spots, calibration, progress_label="Completion",
                    )))
                    self.assertEqual([len(z) for z, _ in calls], sizes)
                    self.assertTrue(torch.equal(torch.cat([z for z, _ in calls]), expected_noise))
                    condition = masked.repeat_interleave(draws, dim=0)
                    delta = translation.delta if calibration else 0.0
                    condition[:, observed] -= delta
                    self.assertTrue(torch.equal(torch.cat([c for _, c in calls]), condition))
                    expected = (expected_noise / 5 + condition.roll(1, dims=1) + delta)[:, ~observed]
                    np.testing.assert_array_equal(result, expected.reshape(len(spots), draws, 2).numpy())

                def ablation(cap):
                    args.batch_size = cap
                    return flow._translation_ablation_predictions(
                        args, source, spots, translation, methods=flow.COMPLETION_ABLATION_METHODS,
                    )

                packed, serial = ablation(batch_size), ablation(draws)
                for method in flow.COMPLETION_ABLATION_METHODS:
                    np.testing.assert_array_equal(packed[method], serial[method])

    def test_coupled_sampler_cannot_mix_spots(self) -> None:
        try:
            from .flow_path_comparison import _completion_endpoints
        except ImportError:
            from flow_path_comparison import _completion_endpoints

        args = SimpleNamespace(evaluation_samples=1, batch_size=128)
        source = SimpleNamespace(missing_mask=torch.tensor([False, True]), target_expression=torch.zeros(2, 2))
        with self.assertRaisesRegex(ValueError, "row-separable"):
            next(_completion_endpoints(
                args, source, SimpleNamespace(row_separable=False), np.arange(2), progress_label="Completion",
            ))


class SpatialCompletionTests(unittest.TestCase):
    def test_neighbors_use_only_eligible_rows_and_count_center_once(self) -> None:
        if __package__:
            from .flow_path_comparison import _completion_neighborhood
        else:
            from flow_path_comparison import _completion_neighborhood

        xy = np.column_stack((np.arange(12, dtype=float), np.zeros(12)))
        xy[2:6] = xy[3]
        pool = np.array([10, 9, 8, 7, 6, 5, 4, 3, 2])
        centers = np.array([3, 9])
        spots, groups = _completion_neighborhood(xy, pool, centers)
        np.testing.assert_array_equal(spots[:2], centers)
        self.assertEqual(len(spots), len(np.unique(spots)))
        for center, rows in zip(centers, spots[groups]):
            self.assertEqual(rows[0], center)
            self.assertEqual(len(np.unique(rows)), 7)
            self.assertTrue(np.isin(rows, pool).all())
            distance = np.linalg.norm(xy - xy[center], axis=1)
            np.testing.assert_allclose(np.sort(distance[rows[1:]]), np.sort(distance[pool[pool != center]])[:6])
        singleton, group = _completion_neighborhood(xy, centers[:1], centers[:1])
        np.testing.assert_array_equal(singleton[group], [[3]])
        with self.assertRaisesRegex(ValueError, "coordinates"):
            _completion_neighborhood(None, pool, centers)

    def test_average_uses_masked_spot_predictions_in_st_before_clipping(self) -> None:
        if __package__:
            from .calibration_method import SharedTranslation
            from .flow_path_comparison import _completion_neighborhood, _completion_predictions
        else:
            from calibration_method import SharedTranslation
            from flow_path_comparison import _completion_neighborhood, _completion_predictions

        source = SimpleNamespace(
            target_expression=torch.tensor([[1.0, 0.2], [0.25, 0.8], [-0.5, -0.4]]),
            observed_mask=torch.tensor([True, False]), missing_mask=torch.tensor([False, True]),
            genes=("observed", "missing"),
        )
        conditions = []

        def trajectory(noise, condition, times):
            conditions.append(condition[0].tolist())
            endpoint = torch.stack((condition[:, 0], 3 * condition[:, 0]), dim=1)
            return torch.stack((noise, endpoint))

        args = SimpleNamespace(fit_samples=1, evaluation_samples=2, batch_size=2, seed=42)
        sampler = SimpleNamespace(integrate_trajectory=trajectory)
        xy = np.column_stack((np.arange(3), np.zeros(3)))
        spots, groups = _completion_neighborhood(xy, np.arange(3), np.array([2, 0]))
        predictions = _completion_predictions(
            args, source, sampler, spots, SharedTranslation(0.25), neighborhood=groups,
        )
        # Each ST endpoint is 3(x - 0.25) + 0.25. Average (2.5, 0.25, -2.0) before scoring.
        np.testing.assert_allclose(predictions, [[0.625], [0.625]])
        np.testing.assert_allclose(conditions, [[-0.75, -1.0], [0.75, -1.0], [0.0, -1.0]])
        args.batch_size = 6
        sampler.row_separable = True
        packed = _completion_predictions(
            args, source, sampler, spots, SharedTranslation(0.25), neighborhood=groups,
        )
        np.testing.assert_array_equal(packed, predictions)


class CompletionIdentityReuseTests(unittest.TestCase):
    def test_completion_reuses_saved_identity_for_legacy_and_current_reports(self) -> None:
        try:
            from . import flow_path_comparison as flow
        except ImportError:
            import flow_path_comparison as flow

        for legacy in (False, True):
            with self.subTest(legacy=legacy), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source_dir = root / "source"
                calibration_dir = root / "calibration"
                output = root / "completion"
                checkpoint = source_dir / "checkpoints" / "fold_01.pt"
                checkpoint.parent.mkdir(parents=True)
                calibration_dir.mkdir()
                checkpoint.write_bytes(b"source weights")
                hashes = {"sc_sha256": "sc", "spatial_sha256": "st"}
                (source_dir / "data_info.json").write_text(json.dumps({
                    **hashes, "sc_h5ad": str(root / "sc.h5ad"), "spatial_h5ad": str(root / "st.h5ad"),
                }), encoding="utf-8")
                metadata = {
                    **hashes, "fold": 1, "observed_genes": ["observed"],
                    "target_test_indices": [0, 1, 2], "target_spot_protocol": "all_spots",
                    "preprocessing": "gene_local_log1p_v1",
                }
                for filename, method, artifact, scale in (
                    ("calibration_multi.json", "multiplication", "shared_multiplication_v2", 1.0),
                    ("calibration_multi2.json", "multi2", "shared_multiplication_ge1.05_v1", 1.05),
                ):
                    (calibration_dir / filename).write_text(json.dumps({
                        **metadata, "calibration_method": method, "method": artifact, "selected_scale": scale,
                    }), encoding="utf-8")
                source = SimpleNamespace(
                    genes=("observed", "NA"), observed_mask=torch.tensor([True, False]),
                    missing_mask=torch.tensor([False, True]), sampler=None,
                    checkpoint={"preprocessing": metadata["preprocessing"]},
                    target_expression=torch.tensor([[-1.0, -0.6], [0.0, 0.1], [0.9, 0.5]]),
                    spatial_coordinates=np.column_stack((np.arange(3), np.zeros(3))),
                )
                identity = np.array([[0.3], [0.5], [0.7]])
                calibrated = np.array([[0.2], [0.55], [0.75]])

                def run(method, predictions, *extra):
                    pairs = iter([(source, None, None, np.arange(3), None, None)])
                    with patch.object(flow, "_load_pairs", return_value=pairs), patch.object(
                        flow, "_completion_predictions", side_effect=predictions,
                    ) as predict:
                        flow.main([
                            "--source-run-dir", str(source_dir), "--calibration-dir", str(calibration_dir),
                            "--completion-metrics", "--calibration-method", method,
                            "--output-dir", str(output), "--device", "cpu", *extra,
                        ])
                    return predict

                run("multiplication", [identity]).assert_called_once()
                baseline_path = output / "completion_summary_multi.json"
                baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
                baseline["settings"]["device"] = "cuda:0"
                if legacy:
                    baseline.pop("source_identity_inputs")
                    baseline["settings"].pop("spots_per_batch")
                else:
                    baseline["source_identity_inputs"]["device"] = "cuda:0"
                baseline_path.write_text(json.dumps(baseline), encoding="utf-8")
                snapshot = baseline_path.read_bytes()

                reuse = ("--completion-baseline-method", "multiplication")
                predict = run("multi2", [calibrated], *reuse)
                predict.assert_called_once()
                self.assertIsInstance(predict.call_args.args[4], SharedMultiplication)
                report_path = output / "completion_summary_multi2.json"
                report = json.loads(report_path.read_text(encoding="utf-8"))
                self.assertEqual(report["source_identity_reused_from"], baseline_path.name)
                self.assertEqual(report["source_identity_inputs"]["device"], "cuda:0")
                self.assertEqual(report["settings"]["device"], "cpu")
                self.assertEqual(report["selected_scale"], 1.05)
                self.assertEqual(report["by_method"][0], baseline["by_method"][0])
                self.assertGreater(report["paired_source_mmd_vs_identity"]["delta_mse"], 0)

                run("multi2", [identity, calibrated])
                fresh = json.loads(report_path.read_text(encoding="utf-8"))
                self.assertEqual(fresh["by_method"], report["by_method"])
                self.assertEqual(fresh["paired_source_mmd_vs_identity"], report["paired_source_mmd_vs_identity"])
                self.assertEqual(baseline_path.read_bytes(), snapshot)
                with self.assertRaisesRegex(ValueError, "identity evaluation differs in seed"):
                    run("multi2", [], *reuse, "--seed", "123")

                if not legacy:
                    predict = run("spatial_mean_multi2", [identity, calibrated], *reuse)
                    self.assertEqual(predict.call_count, 2)
                    report_path = output / "completion_summary_spatial_mean_multi2.json"
                    spatial_report = json.loads(report_path.read_text(encoding="utf-8"))
                    self.assertNotIn("source_identity_reused_from", spatial_report)
                    self.assertEqual(spatial_report["base_calibration_method"], "multi2")
                    self.assertEqual(spatial_report["calibration_file"], "calibration_multi2.json")
                    self.assertEqual(spatial_report["spatial_mean"]["neighbors_per_center"], 2)
                    self.assertTrue((output / "gene_metrics_spatial_mean_multi2.csv").is_file())
                    self.assertEqual(baseline_path.read_bytes(), snapshot)
                    spatial_reuse = ("--completion-baseline-method", "spatial_mean_multi2")
                    spatial_file = calibration_dir / "calibration_spatial_mean_multi2.json"
                    spatial_file.write_text(json.dumps({
                        **metadata, "calibration_method": "spatial_mean_multi2", "base_calibration_method": "multi2",
                        "method": "shared_multiplication_ge1.05_v1", "selected_scale": 1.25,
                        "spatial_mean": {"requested_neighbors": 6},
                    }), encoding="utf-8")
                    run("spatial_mean_multi2", [calibrated], *spatial_reuse).assert_called_once()
                    spatial_report = json.loads(report_path.read_text(encoding="utf-8"))
                    self.assertEqual(spatial_report["calibration_file"], spatial_file.name)
                    self.assertEqual(spatial_report["selected_scale"], 1.25)
                    spatial_report["spatial_mean"]["neighbor_rows_sha256"] = "different neighbors"
                    report_path.write_text(json.dumps(spatial_report), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "spatial_mean"):
                        run("spatial_mean_multi2", [], *spatial_reuse)

                run("multiplication", [], *reuse).assert_not_called()
                paired = json.loads(baseline_path.read_text(encoding="utf-8"))["paired_source_mmd_vs_identity"]
                self.assertEqual(paired["delta_mse"], 0.0)
                if not legacy:
                    single = ("--evaluation-samples", "1", "--batch-size")
                    run("multiplication", [identity], *single, "4").assert_called_once()
                    settings = json.loads(baseline_path.read_text(encoding="utf-8"))["settings"]
                    self.assertEqual(settings["spots_per_batch"], 3)
                    run("multiplication", [], *reuse, *single, "3").assert_not_called()
                    with self.assertRaisesRegex(ValueError, "spots_per_batch"):
                        run("multi2", [], *reuse, *single, "2")
                    checkpoint.write_bytes(b"changed source weights")
                    with self.assertRaisesRegex(ValueError, "checkpoint_sha256"):
                        run("multi2", [], *reuse, *single, "3")


class CompletionAblationTests(unittest.TestCase):
    def test_translation_ablation_reuses_draws_and_shifts_before_clipping(self) -> None:
        try:
            from . import flow_path_comparison as flow, metric
        except ImportError:
            import flow_path_comparison as flow
            import metric

        calls = []

        def trajectory(noise, condition, _times):
            calls.append((noise.clone(), condition.clone()))
            endpoint = torch.stack((noise[:, 0], 2 * condition[:, 0] + noise[:, 1] / 8), dim=1)
            return torch.stack((noise, endpoint))

        expression = torch.tensor([[-0.6, -0.8], [0.2, 0.2], [0.55, 0.4]])
        preprocessing = "gene_local_log1p_v1"
        source = SimpleNamespace(
            genes=("observed", "missing"), target_expression=expression,
            observed_mask=torch.tensor([True, False]), missing_mask=torch.tensor([False, True]),
            sampler=SimpleNamespace(integrate_trajectory=trajectory), checkpoint={"preprocessing": preprocessing},
        )
        spots = np.arange(len(expression))
        delta = 0.5
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "source" / "checkpoints" / "fold_01.pt"
            source_dir = checkpoint.parent.parent
            output = root / "completion"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"source weights")
            hashes = {"sc_sha256": "sc", "spatial_sha256": "st"}
            (source_dir / "data_info.json").write_text(json.dumps({
                **hashes, "sc_h5ad": str(root / "sc.h5ad"), "spatial_h5ad": str(root / "st.h5ad"),
            }), encoding="utf-8")
            calibration = root / "calibration.json"
            metadata = {
                **hashes, "fold": 1, "observed_genes": ["observed"], "preprocessing": preprocessing,
                "method": "shared_translation_v1", "selected_delta": delta,
                "target_spot_protocol": "all_spots", "target_test_indices": spots.tolist(),
            }
            calibration.write_text(json.dumps(metadata), encoding="utf-8")

            def evaluate(*flags):
                calls.clear()
                pairs = iter([(source, None, None, spots, None, None)])
                with patch.object(flow, "_load_pairs", return_value=pairs):
                    flow.main([
                        "--source-run-dir", str(source_dir), "--calibration-dir", str(root),
                        "--output-dir", str(output), "--device", "cpu", "--completion-metrics",
                        "--fit-samples", "1", "--evaluation-samples", "3", "--batch-size", "3", *flags,
                    ])

            evaluate("--batch-size", "5")
            standard_paths = [output / name for name in ("completion_summary.json", "gene_metrics.csv")]
            snapshots = [path.read_bytes() for path in standard_paths]
            evaluate("--completion-ablation")
            self.assertEqual(len(calls), 2 * len(spots))
            identity_calls, input_calls = calls[:len(spots)], calls[len(spots):]
            for spot, ((noise, condition), (input_noise, input_condition)) in enumerate(zip(identity_calls, input_calls)):
                torch.testing.assert_close(noise, input_noise, rtol=0, atol=0)
                torch.testing.assert_close(condition[0], torch.tensor([expression[spot, 0], -1.0]))
                torch.testing.assert_close(input_condition[0], condition[0] - torch.tensor([delta, 0.0]))

            summary_path = output / "input_output_calibration_ablation.json"
            report = json.loads(summary_path.read_text(encoding="utf-8"))
            methods = [row["method"] for row in report["by_method"]]
            self.assertEqual(methods, ["source_identity", "source_input_only", "source_output_only", "source_mmd"])
            standard = json.loads(snapshots[0])
            self.assertEqual([report["by_method"][0], report["by_method"][-1]], standard["by_method"])
            table = pd.read_csv(output / "input_output_calibration_ablation.csv")
            self.assertEqual(table["method"].tolist(), methods)
            self.assertEqual([path.read_bytes() for path in standard_paths], snapshots)

            noise_means = np.array([noise[:, 1].mean() for noise, _ in identity_calls])
            unshifted = 2 * expression[:, 0].numpy() + noise_means / 8
            truth = (expression[:, 1].numpy() + 1) / 2
            expected_endpoints = (unshifted, unshifted - 2 * delta, unshifted + delta, unshifted - delta)
            for row, raw in zip(report["by_method"], expected_endpoints):
                expected = np.clip((raw + 1) / 2, 0, 1)
                self.assertAlmostEqual(row["mse"], float(np.mean((expected - truth) ** 2)), places=7)
            self.assertAlmostEqual(
                report["paired_completion_ablation"]["full_vs_output_only"]["delta_mse"],
                report["by_method"][2]["mse"] - report["by_method"][3]["mse"],
            )

            reuse_flags = ("--completion-ablation", "--completion-baseline-method", "translation")
            for legacy in (False, True):
                with self.subTest(legacy=legacy):
                    if legacy:
                        for key in ("source_identity_inputs", "calibration_method", "calibration_artifact_method"):
                            standard.pop(key)
                        standard_paths[0].write_text(json.dumps(standard), encoding="utf-8")
                    with patch.object(metric, "gene_metrics", wraps=metric.gene_metrics) as score:
                        evaluate(*reuse_flags)
                    self.assertEqual(score.call_count, 2)
                    self.assertEqual(len(calls), 2 * len(spots))
                    reused = json.loads(summary_path.read_text(encoding="utf-8"))
                    self.assertEqual(reused["by_method"], report["by_method"])
                    self.assertEqual(reused["paired_completion_ablation"], report["paired_completion_ablation"])
                    self.assertEqual(reused["source_identity_reused_from"], "completion_summary.json")
                    self.assertEqual(reused["source_mmd_reused_from"], "completion_summary.json")
                    self.assertEqual(reused["settings"]["batch_size"], 3)
                    self.assertEqual(json.loads(standard_paths[0].read_bytes())["settings"]["batch_size"], 5)

            def merge():
                with patch.object(flow, "resolve_device", side_effect=AssertionError("Merge needs no inference device")):
                    flow.main(["--completion-ablation", "merge", "--output-dir", str(output)])

            for reuse in (True, False):
                with self.subTest(split_run_reuses_baselines=reuse):
                    combined = summary_path.read_bytes()
                    for arm, method, expected_calls in (
                        ("input-only", "source_input_only", input_calls),
                        ("output-only", "source_output_only", identity_calls),
                    ):
                        flags = reuse_flags[1:] if reuse else ()
                        with patch.object(metric, "gene_metrics", wraps=metric.gene_metrics) as score:
                            evaluate("--completion-ablation", arm, *flags)
                        self.assertEqual(score.call_count, 1 if reuse else 2)
                        self.assertEqual(len(calls), len(spots))
                        for actual, expected in zip(calls, expected_calls):
                            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                        stem = "input_output_calibration_ablation_" + arm.replace("-", "_")
                        saved = json.loads((output / f"{stem}.json").read_bytes())
                        arm_methods = [row["method"] for row in saved["by_method"]]
                        expected_methods = {method, "source_mmd" if arm == "input-only" else "source_identity"}
                        if reuse:
                            expected_methods.update(("source_identity", "source_mmd"))
                        self.assertEqual(set(arm_methods), expected_methods)
                        self.assertEqual(pd.read_csv(output / f"{stem}.csv")["method"].tolist(), arm_methods)
                        self.assertEqual(summary_path.read_bytes(), combined)

                    merge()
                    merged = json.loads(summary_path.read_bytes())
                    self.assertEqual(merged["by_method"], report["by_method"])
                    self.assertEqual(merged["paired_completion_ablation"], report["paired_completion_ablation"])
                    self.assertEqual(merged["ablation_devices"], {"input-only": "cpu", "output-only": "cpu"})
                    pd.testing.assert_frame_equal(pd.read_csv(output / "input_output_calibration_ablation.csv"), table)

            output_only_path = output / "input_output_calibration_ablation_output_only.json"
            changed_report = json.loads(output_only_path.read_bytes())
            changed_report["settings"]["seed"] += 1
            output_only_path.write_text(json.dumps(changed_report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Cannot merge ablations.*seed"):
                merge()

            with self.assertRaisesRegex(ValueError, "differs in batch_size"):
                evaluate(*reuse_flags, "--batch-size", "2")
            self.assertEqual(len(calls), 0)

            calibration.write_text(json.dumps({**metadata, "selected_delta": 0.0}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "differs in selected_delta"):
                evaluate(*reuse_flags)
            self.assertEqual(len(calls), 0)
            evaluate("--completion-ablation")
            self.assertEqual(len(calls), len(spots))
            report = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual([row["mse"] for row in report["by_method"]], [report["by_method"][0]["mse"]] * 4)
            evaluate()
            evaluate(*reuse_flags)
            self.assertEqual(len(calls), 0)


class StDiffCompletionCalibrationTests(unittest.TestCase):
    def test_paired_diffusion_replays_noise_and_refills_calibrated_observations(self) -> None:
        try:
            from Dataloader import FoldData, GeneFold
            from calibration_method import SharedTranslation
            from inference import StDiffCalibration, _evaluate_stdiff_completion
            from model import build_noise_scheduler
        except ModuleNotFoundError as error:
            self.skipTest(f"Diffusion dependencies unavailable: {error}")

        delta = 0.25
        endpoint = torch.tensor([-0.4, 0.2, 0.9]).reshape(-1, 1)
        scheduler = build_noise_scheduler("stdiff", 4)

        class RecordingDenoiser(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.inputs = []

            def forward(self, state, time, condition, **kwargs):
                self.inputs.append((state.clone(), condition.clone()))
                scale = scheduler.sqrt_inv_alphas_cumprod[time, None]
                noise_scale = scheduler.sqrt_inv_alphas_cumprod_minus_one[time, None]
                return (scale * state - endpoint) / noise_scale

        model = RecordingDenoiser()
        mask = np.array([1.0, 0.0, 1.0], dtype=np.float32)
        keep = mask.astype(bool)
        missing = np.array([1])
        expression = np.array([[-0.9, 0.0, 0.5], [0.2, 0.0, 0.3], [0.1, 0.0, -0.8]], dtype=np.float32)
        expression[:, missing] = np.clip(endpoint.numpy() + delta, -1, 1)
        observed = np.where(keep, expression, -1.0)
        fold = GeneFold(1, np.flatnonzero(keep), missing, ("a", "c"), ("b",))
        data = FoldData(mask, expression, observed, expression, observed, observed, missing)
        calibration = StDiffCalibration(SharedTranslation(delta), np.arange(len(expression)), {})
        report, _ = _evaluate_stdiff_completion(
            model, scheduler, fold, data, calibration, seed=1202, batch_size=len(expression),
            num_workers=0, num_steps=4, device=torch.device("cpu"), show_progress=False,
        )

        self.assertEqual(len(model.inputs), 8)
        for (state, condition), (mapped_state, mapped_condition) in zip(model.inputs[:4], model.inputs[4:]):
            torch.testing.assert_close(state[:, missing], mapped_state[:, missing], rtol=0, atol=0)
            torch.testing.assert_close(condition[:, missing], mapped_condition[:, missing], rtol=0, atol=0)
            torch.testing.assert_close(state[:, keep], condition[:, keep])
            torch.testing.assert_close(mapped_state[:, keep], mapped_condition[:, keep])
            torch.testing.assert_close(mapped_condition[:, keep], condition[:, keep] - delta)

        baseline, calibrated = report["by_method"]
        self.assertGreater(baseline["mse"], 0.0)
        self.assertAlmostEqual(calibrated["mse"], 0.0, places=10)


class CalibrationRankMetricTests(unittest.TestCase):
    def test_translation_fit_with_unequal_row_counts_across_blocks(self) -> None:
        source = np.random.default_rng(42).uniform(-0.6, 0.6, size=(400, 3))
        target = np.repeat(source + 0.137, 2, axis=0)
        delta = CALIBRATION_METHODS["translation"].fit(source, target, bandwidth=0.8)
        self.assertAlmostEqual(delta, 0.137, places=5)

    def test_prepare_fits_all_training_rows_and_preserves_validation(self) -> None:
        try:
            from anndata import AnnData
            if __package__:
                from . import prepare_observed_calibration as prepare
                from .Dataloader import GENE_LOCAL_PREPROCESSING
            else:
                import prepare_observed_calibration as prepare
                from Dataloader import GENE_LOCAL_PREPROCESSING
        except ModuleNotFoundError as error:
            self.skipTest(f"Preprocessing dependencies unavailable: {error}")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            genes = ["observed", "hidden"]
            info = {"genes": genes}
            for label, count in (("sc", 2600), ("spatial", 1050)):
                path = root / f"{label}.h5ad"
                data = AnnData(np.column_stack((np.arange(count, dtype=np.float32), np.zeros(count))))
                data.var_names = genes
                data.write_h5ad(path)
                info[f"{label}_h5ad"] = str(path)
                info[f"{label}_sha256"] = prepare.sha256_file(path)
            for domain in ("source", "target"):
                run = root / domain
                (run / "checkpoints").mkdir(parents=True)
                (run / "data_info.json").write_text(json.dumps(info), encoding="utf-8")
                checkpoint = dict(method="source_flow", training_domain=domain, genes=genes, fold=1,
                                  mask=[True, False], preprocessing=GENE_LOCAL_PREPROCESSING)
                if domain == "target":
                    checkpoint.update(train_indices=np.arange(630), validation_indices=np.arange(630, 840),
                                      target_transfer_spot_indices=np.arange(840, 1050))
                torch.save(checkpoint, run / "checkpoints/fold_01.pt")

            output = root / "prepared"
            args = ["--source-run-dir", str(root / "source"), "--output-dir", str(output)]
            frozen_translation = {
                "calibration_method": "translation", "method": "shared_translation_v1", "selected_delta": 0.25,
            }
            for target_args in ([], ["--target-run-dir", str(root / "target")]):
                with self.subTest(held_out_st=bool(target_args)), patch.object(
                    prepare, "freeze_observed_calibration", return_value=frozen_translation,
                ) as fit:
                    prepare.main([*args, *target_args, "--max-fit-rows", "512"])
                    _, capped_sc, capped_st, old_sc_val, old_st_val, old_bw = fit.call_args.args
                    base_file = output / "calibration.json"
                    snapshot = base_file.read_bytes()
                    spatial_file = output / "calibration_spatial_mean.json"
                    prepare.main([*args, *target_args, "--calibration_method", "spatial_mean", "--max-fit-rows", "512"])
                    fit.assert_called_once()
                    reused = json.loads(spatial_file.read_text())
                    self.assertEqual(reused["selected_delta"], frozen_translation["selected_delta"])
                    self.assertEqual(reused["source_fit_count"], 512)

                    prepare.main([*args, *target_args, "--calibration_method", "spatial_mean"])
                    self.assertEqual(fit.call_count, 2)
                    method, sc, st, sc_val, st_val, bw = fit.call_args.args
                    self.assertEqual(method, "translation")
                    report = json.loads(spatial_file.read_text())
                    self.assertEqual(report["calibration_method"], "spatial_mean")
                    self.assertEqual(report["base_calibration_method"], "translation")
                    self.assertEqual(report["spatial_mean"], {"requested_neighbors": 6})
                    self.assertEqual(base_file.read_bytes(), snapshot)
                    self.assertFalse((output / "source_observed_test_spatial_mean.npy").exists())
                    self.assertEqual((len(capped_sc), len(capped_st)), (512, 512 if target_args else 1050))
                    self.assertEqual((len(sc), len(st)), (1560, 630 if target_args else 1050))
                    self.assertEqual((report["source_fit_count"], report["target_fit_count"]), (len(sc), len(st)))
                    np.testing.assert_array_equal(sc_val, old_sc_val)
                    np.testing.assert_array_equal(st_val, old_st_val)
                    self.assertEqual(bw, old_bw)
                    sc_test = np.load(output / "source_observed_test.npy")
                    self.assertFalse(np.intersect1d(sc.astype(np.float32), sc_test).size)
                    self.assertFalse(np.intersect1d(sc, sc_val).size)
                    if target_args:
                        self.assertFalse(np.intersect1d(st, st_val).size)
                    else:
                        np.testing.assert_array_equal(st, st_val)

    def test_spline_round_trips_and_pushes_forward_velocity(self) -> None:
        method = CALIBRATION_METHODS["spline_v1"]
        coordinate = (-1.0, -1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0)
        spline = method.adapter(method.from_fit_coordinate(coordinate))
        values = torch.linspace(-1, 1, 4097)
        forward = spline.forward_condition(values)
        inverse = spline.inverse_condition(values)
        self.assertTrue((forward.diff() > 0).all())
        for result in (forward, inverse):
            torch.testing.assert_close(result[[0, -1]], values[[0, -1]], rtol=0, atol=0)
            self.assertTrue((result.abs() <= 1).all())
        torch.testing.assert_close(spline.forward_condition(inverse), values, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(spline.inverse_condition(forward), values, atol=1e-5, rtol=0)

        state = torch.tensor([[-1.5, -1.0, -0.37], [0.0, 1.0, 1.5]], dtype=torch.float64, requires_grad=True)
        velocity = torch.tensor([[2.0, -3.0, 0.0], [-1.0, 0.2, -4.0]], dtype=state.dtype)
        mapped, tangent = spline.push_forward(state, velocity)
        slope, = torch.autograd.grad(spline.forward_condition(state).sum(), state)
        self.assertTrue((slope > 0).all())
        torch.testing.assert_close(tangent, slope * velocity, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(spline.inverse_condition(mapped), state, atol=1e-12, rtol=0)
        np.testing.assert_allclose(spline.forward_condition(state.detach().numpy()), mapped.detach().numpy())
        outside = state.detach().abs() >= 1.0
        torch.testing.assert_close(mapped[outside], state[outside], atol=0, rtol=0)
        torch.testing.assert_close(tangent[outside], velocity[outside], atol=0, rtol=0)

    def test_spline_fit_serializes_selected_and_ranking_maps(self) -> None:
        source = np.random.default_rng(1212).uniform(-0.85, 0.8, (80, 3))
        target = source + 0.28 * (1.0 - source**2)
        metadata = freeze_observed_calibration("spline_v1", source[:60], target[:60], source[60:], target[60:], 1.1)
        metadata = json.loads(json.dumps(metadata))
        self.assertEqual(calibration_filename("calibration.json", "spline_v1"), "calibration_spline_v1.json")
        self.assertEqual(metadata["method"], "shared_rational_quadratic_spline_v1")
        _, method = prepared_calibration_method(metadata, "spline_v1")
        selected, parameters = method.read_selected(metadata)
        self.assertIsNotNone(selected)
        self.assertEqual(parameters["selected_spline"], metadata["selected_spline"])
        self.assertLess(
            fixed_rbf_mmd_squared(selected.forward_condition(source[60:]), target[60:], bandwidth=1.1),
            metadata["baseline_validation_mmd_squared"],
        )
        self.assertEqual(len(metadata["candidates"]), 5)
        for candidate in metadata["candidates"]:
            spline = method.read_candidate(candidate)
            endpoint = torch.tensor([-1.0, 1.0])
            torch.testing.assert_close(spline.inverse_condition(endpoint), endpoint, atol=0, rtol=0)
            self.assertEqual(candidate["validation_inverse_outside_unit_range_fraction"], 0.0)

        identity = freeze_observed_calibration("spline_v1", source[:60], source[:60], source[60:], source[60:], 1.1)
        self.assertIsNone(method.read_selected(identity)[0])
        self.assertTrue(identity["candidates"])
        with self.assertRaisesRegex(ValueError, "Invalid prepared spline"):
            method.read_candidate({"spline": {**metadata["selected_spline"], "x_knots": [-1.0, 1.0]}})

    def test_spline_v2_expands_forward_and_keeps_inverse_conditions_in_range(self) -> None:
        fixed_method = CALIBRATION_METHODS["spline_v1"]
        expanded_method = CALIBRATION_METHODS["spline_v2"]
        shape = (1.0, 1.0, -1.0, -1.0, -1.0, 1.0, -1.0, -1.0, -1.0)
        fixed = fixed_method.adapter(fixed_method.from_fit_coordinate(shape))
        zero_expansion = expanded_method.adapter(expanded_method.from_fit_coordinate((*shape, 0.0, 0.0)))
        expanded = expanded_method.adapter(expanded_method.from_fit_coordinate((*shape, 0.125, 0.5)))
        lower, upper = -1.125, 1.5
        scale = (upper - lower) / 2.0

        state = torch.tensor([-1.75, -1.0, -0.45, 0.2, 1.0, 1.75], dtype=torch.float64)
        velocity = torch.tensor([1.0, 0.25, -0.5, 0.0, 0.3, -2.0], dtype=state.dtype)
        mapped, tangent = expanded.push_forward(state, velocity)
        fixed_state, fixed_tangent = fixed.push_forward(state, velocity)
        torch.testing.assert_close(zero_expansion.forward_condition(state), fixed_state, rtol=0, atol=0)
        torch.testing.assert_close(mapped, lower + scale * (fixed_state + 1.0))
        torch.testing.assert_close(mapped[[1, 4]], state.new_tensor([lower, upper]))
        torch.testing.assert_close(tangent, scale * fixed_tangent)
        torch.testing.assert_close(expanded.inverse_condition(mapped), state, rtol=0, atol=1e-12)

        st_values = torch.linspace(-1.0, 1.0, 4097)
        sc_values = expanded.inverse_condition(st_values)
        self.assertTrue((sc_values.abs() <= 1.0).all())
        torch.testing.assert_close(expanded.forward_condition(sc_values), st_values, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(expanded.forward_condition(state.numpy()), mapped.numpy())

    def test_spline_v2_fits_and_serializes_endpoint_expansion(self) -> None:
        source = np.random.default_rng(1212).uniform(-0.76, 0.55, (80, 3))
        target = 1.25 * source + 0.18
        metadata = freeze_observed_calibration("spline_v2", source[:60], target[:60], source[60:], target[60:], 1.1)
        metadata = json.loads(json.dumps(metadata))
        _, method = prepared_calibration_method(metadata, "spline_v2")
        selected, parameters = method.read_selected(metadata)
        self.assertEqual(calibration_filename("calibration.json", "spline_v2"), "calibration_spline_v2.json")
        self.assertEqual(parameters["selected_spline"], metadata["selected_spline"])
        self.assertGreater(selected.epsilon_left + selected.epsilon_right, 0.0)
        self.assertLess(
            fixed_rbf_mmd_squared(selected.forward_condition(source[60:]), target[60:], bandwidth=1.1),
            metadata["baseline_validation_mmd_squared"],
        )
        for candidate in metadata["candidates"]:
            self.assertEqual(candidate["validation_inverse_outside_unit_range_fraction"], 0.0)
            self.assertIsNotNone(method.read_candidate(candidate))
        with self.assertRaisesRegex(ValueError, "Invalid prepared spline"):
            method.read_candidate({"spline": {**metadata["selected_spline"], "epsilon_left": -0.1}})
        expansion_only = method.from_fit_coordinate((*method.identity_coordinate[:-2], 0.0, 0.1))
        self.assertIsNotNone(method.read_selected({"selected_spline": expansion_only})[0])

    def test_multiplication_scales_model_coordinates_and_tangents(self) -> None:
        state = torch.tensor([-1.5, -1.0, 0.0, 0.5, 1.0, 2.0], dtype=torch.float64)
        velocity = torch.tensor([0.0, -2.0, 3.0, 0.0, 1.0, -1.0], dtype=state.dtype)
        for scale in (0.5, 1.0, 2.0):
            with self.subTest(scale=scale):
                adapter = SharedMultiplication(scale)
                torch.testing.assert_close(adapter.forward_condition(state), scale * state)
                torch.testing.assert_close(adapter.inverse_condition(state), state / scale)
                mapped, tangent = adapter.push_forward(state, velocity)
                torch.testing.assert_close(mapped, scale * state)
                torch.testing.assert_close(tangent, scale * velocity)

    def test_multiplication_fit_and_artifact_use_model_coordinates(self) -> None:
        source = np.array([[-0.6, 0.4], [0.0, -0.2], [0.3, 0.1], [-0.1, -0.4]])
        target = 1.5 * source
        for name, artifact in (
            ("multiplication", "shared_multiplication_v2"),
            ("multi2", "shared_multiplication_ge1.05_v1"),
        ):
            with self.subTest(name=name):
                metadata = freeze_observed_calibration(name, source, target, source, target, 0.7)
                self.assertAlmostEqual(metadata["train_scale"], 1.5, places=4)
                self.assertAlmostEqual(metadata["selected_scale"], 1.5, places=4)
                self.assertEqual(metadata["method"], artifact)
                _, method = prepared_calibration_method(metadata, name)
                adapter, _ = method.read_selected(metadata)
                np.testing.assert_allclose(adapter.forward_condition(torch.from_numpy(source)), target, atol=1e-5)
                endpoints = torch.tensor([-1.0, 1.0])
                self.assertTrue((adapter.inverse_condition(endpoints).abs() <= 1).all())
                self.assertTrue((adapter.forward_condition(endpoints).abs() > 1).all())
                with self.assertRaisesRegex(ValueError, "prepare_observed_calibration"):
                    prepared_calibration_method({**metadata, "method": "shared_multiplication_v1"}, name)

    def test_multi2_keeps_identity_as_a_baseline_and_enforces_the_lower_bound(self) -> None:
        source = np.array([[-0.6, 0.4], [0.0, -0.2], [0.3, 0.1], [-0.1, -0.4]])
        target = 0.5 * source
        unrestricted = freeze_observed_calibration("multiplication", source, target, source, target, 0.7)
        self.assertAlmostEqual(unrestricted["selected_scale"], 0.5, places=4)

        metadata = freeze_observed_calibration("multi2", source, target, source, target, 0.7)
        self.assertEqual(metadata["train_scale"], 1.05)
        self.assertEqual(metadata["selected_scale"], 1.05)
        baseline = fixed_rbf_mmd_squared(source, target, bandwidth=0.7)
        self.assertEqual(metadata["baseline_validation_mmd_squared"], baseline)
        self.assertEqual(calibration_filename("calibration.json", "multi2"), "calibration_multi2.json")
        candidates = metadata["candidates"]
        self.assertGreaterEqual(len({item["scale"] for item in candidates}), 3)
        for item in candidates:
            self.assertGreaterEqual(item["scale"], 1.05)
            self.assertGreater(item["validation_mmd_squared"], baseline)
            self.assertEqual(item["validation_inverse_outside_unit_range_fraction"], 0.0)

        _, method = prepared_calibration_method(metadata, "multi2")
        adapter, _ = method.read_selected(metadata)
        self.assertEqual(adapter.scale, 1.05)
        with self.assertRaisesRegex(ValueError, r"at least 1\.05"):
            method.read_selected({**metadata, "selected_scale": 1.0})
        with self.assertRaisesRegex(ValueError, r"at least 1\.05"):
            method.read_candidate({"scale": 1.04})

    def test_shared_output_directory_replaces_only_the_selected_method(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = ("gene_metrics.csv", "completion_summary.json")
            originals = (*names, "gene_metrics_multi.csv", "completion_summary_multi.json")
            for name in originals:
                (root / name).write_text(name, encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                with calibration_outputs(root, "multiplication", *names) as (csv_path, _):
                    csv_path.write_text("new CSV", encoding="utf-8")
            self.assertEqual({p.name: p.read_text(encoding="utf-8") for p in root.iterdir()},
                             {name: name for name in originals})

            with calibration_outputs(root, "multiplication", *names) as (csv_path, json_path):
                csv_path.write_text("new CSV", encoding="utf-8")
                json_path.write_text("new JSON", encoding="utf-8")
            self.assertEqual({p.name: p.read_text(encoding="utf-8") for p in root.iterdir()}, {
                "gene_metrics.csv": "gene_metrics.csv",
                "completion_summary.json": "completion_summary.json",
                "gene_metrics_multi.csv": "new CSV",
                "completion_summary_multi.json": "new JSON",
            })
            self.assertEqual(calibration_filename("gene_metrics.csv", "spline"), "gene_metrics_spline.csv")

    def test_cross_dataset_correlations_read_only_the_selected_method(self) -> None:
        import json

        with tempfile.TemporaryDirectory() as tmp:
            expected = [(1, "translation", 1.0), (1, "multiplication", -1.0), (2, "translation", 1.0)]
            for fold, method, direction in expected:
                directory = Path(tmp) / f"dataset2_seed0_fold{fold}"
                with calibration_outputs(directory, method, "calibration_rank_scores.csv", "summary.json") as (
                    csv_path, json_path,
                ):
                    pd.DataFrame({
                        "candidate": ["one", "two", "three"],
                        "delta_mmd_squared": [1, 2, 3],
                        "delta_path_loss": [1, 2, 3],
                        "delta_mse": [direction * value for value in (1, 2, 3)],
                    }).to_csv(csv_path, index=False)
                    json_path.write_text(json.dumps({"settings": {"fold": fold}}), encoding="utf-8")

            method = "multiplication"
            data = summarize_cross_dataset_correlations(tmp, ["dataset2"], calibration_method=method)
            folds = data["datasets"][0]["folds"]
            self.assertEqual([result["fold"] for result in folds], [1])
            self.assertAlmostEqual(folds[0]["all_candidates"]["spearman_delta_mmd_squared_vs_delta_mse"], -1)
            translation = summarize_cross_dataset_correlations(tmp, ["dataset2"])
            self.assertEqual([result["fold"] for result in translation["datasets"][0]["folds"]], [1, 2])

    def test_endpoint_mse_averages_evaluation_draws_before_clipping(self) -> None:
        try:
            from .flow_path_comparison import _endpoint_mse
        except ImportError:
            from flow_path_comparison import _endpoint_mse

        # The fit draw is excluded, and the two evaluation draws average to -1.
        samples = np.array([[5.0], [-3.0], [1.0]])
        self.assertEqual(_endpoint_mse(samples, np.array([0.0]), fit_samples=1), 0.0)

    def test_mmd_keeps_diagonal_and_uses_the_requested_bandwidth(self) -> None:
        source = np.array([[0.0]])
        target = np.array([[2.0]])
        self.assertAlmostEqual(
            fixed_rbf_mmd_squared(source, target, bandwidth=2.0),
            2 * (1 - np.exp(-0.5)),
        )
        self.assertEqual(fixed_rbf_mmd_squared(source + 2.0, target, bandwidth=2.0), 0.0)

    def test_rank_coefficients_use_both_requested_deltas(self) -> None:
        deltas = pd.DataFrame({
            "delta_mmd_squared": [0.0, 0.3, 0.1],
            "delta_path_loss": [-1.0, -4.0, -2.0],
            "delta_mse": [-1.0, 3.0, 0.0],
        })
        result = calibration_rank_correlations(deltas)
        mmd = "spearman_delta_mmd_squared_vs_delta_mse"
        path = "spearman_delta_path_loss_vs_delta_mse"
        self.assertAlmostEqual(result[mmd], 1.0)
        self.assertAlmostEqual(result[path], -1.0)

        two_candidates = calibration_rank_correlations(deltas.iloc[:2])
        self.assertIsNone(two_candidates[mmd])
        self.assertEqual(two_candidates["undefined_reasons"][mmd], "fewer_than_three_candidates")

        constant_mmd = calibration_rank_correlations(deltas.assign(delta_mmd_squared=0.0))
        self.assertIsNone(constant_mmd[mmd])
        self.assertEqual(constant_mmd["undefined_reasons"][mmd], "constant_delta")
        self.assertAlmostEqual(constant_mmd[path], -1.0)


if __name__ == "__main__":
    unittest.main()
