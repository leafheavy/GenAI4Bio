"""Compare the actual conditional paths of two independently trained CFM models."""

from __future__ import annotations

import argparse
import hashlib
import shutil
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Iterator, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from scipy.linalg import solve
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from tqdm import tqdm

try:
    from .calibration_method import (
        read_selected_calibration,
        CALIBRATION_CHOICES, CALIBRATION_METHODS, SPATIAL_MEAN_BASES, SPATIAL_MEAN_NEIGHBORS, CalibrationAdapter,
        ObservedCalibrationAdapter, SharedTranslation, calibration_filename, calibration_outputs,
        load_calibration_artifact, validate_calibration_context,
    )
    from .metric import completion_improvement, score_completion, summarize_gene_metrics, unit_expression
    from .random_re_masking import build_masked_condition
    from .source_flow import (
        FULL_GENE_FLOW, TARGET_ALL_SPOTS, TARGET_HELD_OUT_SPOTS, SourceFlowODESampler,
        load_source_flow_checkpoint, load_source_flow_run, source_flow_mode,
        target_spot_partitions as _target_partitions,
    )
    from .utils import ensure_output_dir, load_json, nearest_spatial_rows, resolve_device, save_json, sha256_file
except ImportError:
    from calibration_method import (
        read_selected_calibration,
        CALIBRATION_CHOICES, CALIBRATION_METHODS, SPATIAL_MEAN_BASES, SPATIAL_MEAN_NEIGHBORS, CalibrationAdapter,
        ObservedCalibrationAdapter, SharedTranslation, calibration_filename, calibration_outputs,
        load_calibration_artifact, validate_calibration_context,
    )
    from metric import completion_improvement, score_completion, summarize_gene_metrics, unit_expression
    from random_re_masking import build_masked_condition
    from source_flow import (
        FULL_GENE_FLOW, TARGET_ALL_SPOTS, TARGET_HELD_OUT_SPOTS, SourceFlowODESampler,
        load_source_flow_checkpoint, load_source_flow_run, source_flow_mode,
        target_spot_partitions as _target_partitions,
    )
    from utils import ensure_output_dir, load_json, nearest_spatial_rows, resolve_device, save_json, sha256_file


BASELINE_REFERENCE_VERSION = 1
BASELINE_SETTINGS = (
    "fold", "max_spots", "num_times", "fit_samples", "evaluation_samples",
    "batch_size", "rff_features", "ode_steps", "ridge", "seed",
)
COMPLETION_SAMPLING_SETTINGS = ("fold", "fit_samples", "evaluation_samples", "ode_steps", "seed")
COMPLETION_BASELINES = ("source_identity", "source_mmd")
COMPLETION_ABLATION_METHODS = ("source_identity", "source_input_only", "source_output_only", "source_mmd")
COMPLETION_ABLATION_ARMS = {
    "input-only": ("source_input_only", "source_mmd"),
    "output-only": ("source_identity", "source_output_only"),
}


@dataclass(frozen=True)
class CalibrationRankEvaluation:
    """Compare fixed calibrations using the same held-out source observations."""

    candidates: Mapping[str, ObservedCalibrationAdapter]
    source_observed: np.ndarray | torch.Tensor
    mmd_bandwidth: float
    calibration_method: str | None = None
    calibration_artifact_method: str | None = None


@dataclass(frozen=True)
class VelocitySlice:
    midpoint: np.ndarray
    source: np.ndarray
    target: np.ndarray
    w2_squared_per_gene: float
    squared_velocity_gap_per_gene: float


def _calibration_metadata(
    args: argparse.Namespace, source, test_indices: np.ndarray,
    target_spot_protocol: str = TARGET_HELD_OUT_SPOTS,
):
    root = Path(args.calibration_dir).expanduser()
    requested = getattr(args, "calibration_method", None)
    spatial_base = SPATIAL_MEAN_BASES.get(requested)
    if (
        spatial_base and getattr(args, "completion_metrics", False)
        and not (root / calibration_filename("calibration.json", requested)).is_file()
    ):
        # Prior spatial runs read the underlying pointwise calibration directly.
        requested = spatial_base
    file_method, metadata, method_name, method = load_calibration_artifact(root, requested)
    source_info = load_json(Path(args.source_run_dir).expanduser().resolve() / "data_info.json")
    observed_genes = [gene for gene, keep in zip(source.genes, source.observed_mask) if keep]
    validate_calibration_context(
        {"target_spot_protocol": TARGET_HELD_OUT_SPOTS, **metadata},
        data_info=source_info, fold=args.fold, observed_genes=observed_genes,
        preprocessing=source.checkpoint["preprocessing"], target_spot_protocol=target_spot_protocol,
        test_indices=test_indices, condition_shift=getattr(args, "condition_shift", None),
    )
    return file_method, metadata, method_name, method


def _load_prepared_calibration(
    args: argparse.Namespace, source, test_indices: np.ndarray,
    target_spot_protocol: str = TARGET_HELD_OUT_SPOTS,
) -> CalibrationRankEvaluation:
    file_method, metadata, method_name, method = _calibration_metadata(args, source, test_indices, target_spot_protocol)
    if method_name in SPATIAL_MEAN_BASES:
        raise ValueError("Use a pointwise calibration for path ranking.")
    array_path = Path(args.calibration_dir).expanduser() / calibration_filename("source_observed_test.npy", file_method)
    observed = np.load(array_path, allow_pickle=False)
    candidates = {item["name"]: method.read_candidate(item) for item in metadata["candidates"]}
    bandwidth = float(metadata["mmd_bandwidth"])
    if (
        not candidates
        or not np.isfinite(bandwidth) or bandwidth <= 0
        or observed.shape != (len(metadata["source_test_indices"]), len(metadata["observed_genes"]))
        or not np.isfinite(observed).all()
    ):
        raise ValueError("Invalid candidates, bandwidth or source observations in prepared calibration.")
    return CalibrationRankEvaluation(
        candidates=candidates,
        source_observed=observed,
        mmd_bandwidth=bandwidth,
        calibration_method=method_name,
        calibration_artifact_method=metadata["method"],
    )


@dataclass(frozen=True)
class PotentialBasis:
    """Gradients of linear, diagonal quadratic and Fourier potentials in a Euclidean chart."""

    center: np.ndarray
    bandwidth: float
    waves: np.ndarray
    directions: np.ndarray

    @classmethod
    def from_samples(cls, states: np.ndarray, waves: np.ndarray) -> PotentialBasis:
        center = states.mean(axis=0)
        bandwidth = max(float(np.sqrt(np.mean((states - center) ** 2))), 1e-6)
        return cls.from_normalization(center, bandwidth, waves)

    @classmethod
    def from_normalization(
        cls, center: np.ndarray, bandwidth: float, waves: np.ndarray
    ) -> PotentialBasis:
        axes = np.eye(center.size)
        return cls(center, bandwidth, waves, np.concatenate((axes, axes, waves, waves)))

    def factors(self, states: np.ndarray) -> np.ndarray:
        centered = (states - self.center) / self.bandwidth
        phase = centered @ self.waves.T
        return np.concatenate((np.ones_like(centered), centered, np.cos(phase), np.sin(phase)), axis=1)

    def velocity(self, states: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
        return (self.factors(states) * coefficients) @ self.directions

    def gram(self, states: np.ndarray) -> np.ndarray:
        factors = self.factors(states)
        return (factors.T @ factors / len(states)) * (self.directions @ self.directions.T)

    def fit(self, states: np.ndarray, velocity: np.ndarray, ridge: float) -> np.ndarray:
        # Weak continuity equation: E[grad psi_i · grad phi] = E[grad psi_i · dx/dt].
        # Factoring each gradient as a scalar times a direction avoids an N x K x G tensor.
        factors = self.factors(states)
        gram = (factors.T @ factors / len(states)) * (self.directions @ self.directions.T)
        rhs = (factors * (velocity @ self.directions.T)).mean(axis=0)
        gram.flat[:: len(gram) + 1] += ridge * np.diag(gram).mean()
        return solve(gram, rhs, assume_a="pos")

    def weak_residual(self, states: np.ndarray, velocity_error: np.ndarray) -> float:
        factors = self.factors(states)
        error_moment = (factors * (velocity_error @ self.directions.T)).mean(axis=0)
        rms_gradient = np.sqrt(np.mean(factors ** 2, axis=0))
        return float(np.sqrt(np.mean((error_moment / np.maximum(rms_gradient, 1e-12)) ** 2)))


def _directions(generator: np.random.Generator, count: int, dimensions: int) -> np.ndarray:
    waves = generator.standard_normal((count, dimensions))
    return waves / np.linalg.norm(waves, axis=1, keepdims=True)


def _evaluation_spots(args, test_indices: np.ndarray, random: np.random.Generator) -> np.ndarray:
    spot_count = min(args.max_spots or len(test_indices), len(test_indices))
    return np.sort(random.choice(test_indices, size=spot_count, replace=False))


def _evaluation_plan(args, test_indices: np.ndarray, dimensions: int):
    random = np.random.default_rng(args.seed)
    spots = _evaluation_spots(args, test_indices, random)
    waves = _directions(random, args.rff_features, dimensions)
    probe_waves = _directions(random, max(8, args.rff_features), dimensions)
    times = ((np.arange(args.num_times) + 0.5) / args.num_times).tolist()
    return spots, waves, probe_waves, times


def _spot_inputs(args, source, spots: np.ndarray):
    observed = source.observed_mask.to(source.target_expression.device)
    conditions = build_masked_condition(source.target_expression[spots.tolist()], observed)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    for spot, condition in zip(spots, conditions):
        noise = torch.randn(
            args.fit_samples + args.evaluation_samples, len(source.genes), generator=generator
        )
        yield spot, condition, noise


def _baseline_reference_dtype(args, dimensions: int) -> np.dtype:
    return np.dtype([
        ("center", np.float64, (dimensions,)),
        ("bandwidth", np.float64),
        ("target_coefficients", np.float64, (2 * (dimensions + args.rff_features),)),
        ("midpoint", np.float64, (args.evaluation_samples, dimensions)),
    ])


def _baseline_reference_path(root: Path, seed: int) -> Path:
    return root / f"baseline_reference_seed{seed}.npy"


@torch.no_grad()
def _path_samples(
    sampler: SourceFlowODESampler,
    condition: torch.Tensor,
    missing: torch.Tensor,
    noise: torch.Tensor,
    times: Sequence[float],
    batch_size: int,
    *,
    calibration: CalibrationAdapter | None = None,
    include_endpoint: bool = False,
    calibrate_output: bool = True,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate draws sharing one condition or carrying one condition per noise row."""
    if calibration is not None:
        observed = ~missing
        target_observed = condition[..., observed]
        source_observed = calibration.inverse_condition(target_observed.clone())
        if source_observed.shape != target_observed.shape or not torch.isfinite(source_observed).all():
            raise ValueError("Inverse calibration must return a finite observed condition of the same shape.")
        condition = condition.clone()
        condition[..., observed] = source_observed

    integration_times = (0.0, *times)
    if integration_times[-1] != 1.0:
        integration_times += (1.0,)

    states, velocities, endpoints = [], [], []
    conditions = condition.expand(len(noise), -1)
    for start in range(0, len(noise), batch_size):
        rows = slice(start, start + batch_size)
        batch_condition = conditions[rows]
        path = sampler.integrate_trajectory(
            noise[rows].to(condition.device), batch_condition, integration_times
        )[1:]
        # The missing marginal inherits the missing component of the actual ODE derivative.
        velocity = torch.empty_like(path[:len(times), :, missing])
        for index, time in enumerate(times):
            state = path[index]
            velocity[index] = sampler.vector_field(state, state.new_tensor(time), batch_condition)[:, missing]
        if not include_endpoint:
            path = path[:len(times)]
        if calibration is not None and calibrate_output:
            # Embed the missing-gene path and tangent in the source condition fibre.
            source_state = path.clone()
            source_state[..., observed] = source_observed.expand(len(noise), -1)[rows]
            source_velocity = torch.zeros_like(path)
            source_velocity[:len(times), :, missing] = velocity
            flat_state = source_state.flatten(0, 1)
            target_state, target_velocity = calibration.push_forward(flat_state, source_velocity.flatten(0, 1))
            if target_state.shape != flat_state.shape or target_velocity.shape != flat_state.shape:
                raise ValueError("Calibration must preserve the full state and tangent shapes.")
            observed_states = target_state.reshape_as(path)[..., observed]
            expected = target_observed.expand(len(noise), -1)[rows]
            observed_velocities = target_velocity[:, observed]
            if not (
                torch.allclose(observed_states, expected.expand_as(observed_states), atol=1e-6)
                and torch.allclose(observed_velocities, torch.zeros_like(observed_velocities), atol=1e-6)
            ):
                raise ValueError("Calibration must send source states and tangents to the target condition fibre.")
            path = target_state.reshape_as(path)
            velocity = target_velocity.reshape_as(path)[:len(times), :, missing]
        if include_endpoint:
            endpoints.append(path[-1, :, missing].cpu().numpy())
        states.append(path[:len(times), :, missing].cpu().numpy())
        velocities.append(velocity.cpu().numpy())
    state_array = np.concatenate(states, axis=1).astype(np.float64)
    velocity_array = np.concatenate(velocities, axis=1).astype(np.float64)
    if not (np.isfinite(state_array).all() and np.isfinite(velocity_array).all()):
        raise FloatingPointError("A flow produced nonfinite trajectory states or velocities.")
    if not include_endpoint:
        return state_array, velocity_array
    endpoint_array = np.concatenate(endpoints)
    if not np.isfinite(endpoint_array).all():
        raise FloatingPointError("A flow produced nonfinite endpoint states.")
    return state_array, velocity_array, endpoint_array


def _load_target_checkpoint(args: argparse.Namespace, run_dir: Path, device: torch.device):
    return load_source_flow_checkpoint(
        str(run_dir / "checkpoints" / f"fold_{args.fold:02d}.pt"),
        device=device, num_steps=args.ode_steps, require_row_separable=True,
        training_domain="target", require_validated_performance=not args.allow_failed_performance,
    )


def _paired_run_dirs(args: argparse.Namespace) -> tuple[Path, list[Path]]:
    source_dir = Path(args.source_run_dir).expanduser().resolve()
    target_runs = args.target_run_dir or []
    if isinstance(target_runs, (str, Path)):
        target_runs = [target_runs]
    target_dirs = [Path(value).expanduser().resolve() for value in target_runs]
    if not target_dirs and not getattr(args, "completion_metrics", False):
        raise ValueError("Provide at least one target run for path comparison.")
    if len(set(target_dirs)) != len(target_dirs):
        raise ValueError("List each target directory once.")
    return source_dir, target_dirs


def _checkpoint_hashes(args: argparse.Namespace) -> list[str]:
    source_dir, target_dirs = _paired_run_dirs(args)
    return [
        sha256_file(run_dir / "checkpoints" / f"fold_{args.fold:02d}.pt")
        for run_dir in (source_dir, *target_dirs)
    ]


def _load_pairs(args: argparse.Namespace, device: torch.device):
    source_dir, target_dirs = _paired_run_dirs(args)
    sources = [("source", source_dir), *(("target", root) for root in target_dirs)]
    checkpoint_name = f"fold_{args.fold:02d}.pt"
    required = ("experiment.json", "data_info.json", "gene_folds.json", f"checkpoints/{checkpoint_name}")
    missing = [
        f"{domain}: {root / name}"
        for domain, root in sources for name in required if not (root / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Train the missing flow first with source_flow_training.py "
            "(--training-domain source or target). Missing artifacts:\n" + "\n".join(missing)
        )
    experiments = {}
    for domain, root in sources:
        experiment = load_json(root / "experiment.json")
        if experiment.get("training_domain", "source") != domain:
            raise ValueError(f"Expected a {domain}-trained flow run at {root}.")
        experiments[root] = experiment

    source = load_source_flow_run(
        str(source_dir), fold=args.fold, device=device, sc_path=args.sc_path,
        spatial_path=args.spatial_path, ode_steps=args.ode_steps, require_row_separable=True,
        require_observed_only_preprocessing=True,
        require_validated_performance=not args.allow_failed_performance,
    )
    if not target_dirs:
        yield source, None, None, np.arange(len(source.spot_names)), None, None
        return

    source_info = load_json(source_dir / "data_info.json")
    spatial_mask = source.observed_mask.numpy()
    source_contract = source.checkpoint.get("flow_matching_contract")
    notes = experiments[source_dir].get("algorithm_notes", {})
    legacy_cfm = (
        notes.get("source_distribution") == "standard_normal"
        and notes.get("probability_path") == "linear"
        and notes.get("path_schedule") == "alpha_t=t,sigma_t=1-t"
        and notes.get("objective") == "conditional_flow_matching_velocity_mse"
    )
    reference_partitions = None
    target_seeds: set[int] = set()
    for target_dir in target_dirs:
        target_info = load_json(target_dir / "data_info.json")
        if source_info["spatial_sha256"] != target_info["spatial_sha256"]:
            raise ValueError("All runs must reference the same ST benchmark and spot order.")
        target_sampler, _, target = _load_target_checkpoint(args, target_dir, device)
        protocol = experiments[target_dir].get("target_spot_split", {}).get(
            "protocol", TARGET_HELD_OUT_SPOTS
        )
        if target.get("target_spot_protocol", TARGET_HELD_OUT_SPOTS) != protocol:
            raise ValueError(f"Target checkpoint spot protocol differs from experiment.json: {target_dir}")
        if source_flow_mode(target["model_config"]) != source_flow_mode(
            experiments[target_dir].get("model", {})
        ):
            raise ValueError(f"Target checkpoint flow mode differs from experiment.json: {target_dir}")
        target_contract = target.get("flow_matching_contract")
        compatible_cfm = legacy_cfm if source_contract is None else (
            target_contract is not None
            and {"flow_mode": FULL_GENE_FLOW, **source_contract}
            == {"flow_mode": FULL_GENE_FLOW, **target_contract}
        )
        if (
            target.get("fold") != args.fold
            or tuple(target.get("genes", ())) != source.genes
            or not (spatial_mask.any() and (~spatial_mask).any())
            or not np.array_equal(np.asarray(source.checkpoint.get("mask")), spatial_mask)
            or not np.array_equal(np.asarray(target.get("mask")), spatial_mask)
            or target.get("preprocessing") != source.checkpoint.get("preprocessing")
            or target["model_config"] != source.checkpoint["model_config"]
            or not (target_contract and compatible_cfm)
        ):
            raise ValueError("Flow checkpoints must share the fold, gene mask, preprocessing, architecture, flow mode and CFM contract.")
        seed = target.get("training_settings", {}).get("model_seed")
        if not isinstance(seed, int) or seed in target_seeds:
            raise ValueError(f"Target runs must have distinct training model seeds: {target_dir}.")
        target_seeds.add(seed)
        partitions = _target_partitions(target, len(source.spot_names))
        if reference_partitions is None:
            reference_partitions = partitions
        elif any(
            not np.array_equal(np.sort(indices), np.sort(reference))
            for indices, reference in zip(partitions, reference_partitions)
        ):
            raise ValueError("Target runs must share the same ST training, validation and evaluation spots.")
        yield source, target_sampler, target, reference_partitions[-1], target_dir, seed
        del target_sampler, target, _


def _candidate_path_loss(
    basis: PotentialBasis,
    midpoint: np.ndarray,
    target_coefficients: np.ndarray,
    states: np.ndarray,
    velocities: np.ndarray,
    fit_samples: int,
    ridge: float,
) -> float:
    coefficients = basis.fit(states[:fit_samples], velocities[:fit_samples], ridge)
    difference = basis.velocity(midpoint, coefficients - target_coefficients)
    return float(np.mean(np.sum(difference ** 2, axis=1))) / 2


def _matched_midpoints(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
    """Equal-mass empirical W2 midpoint and squared transport cost."""
    distances = cdist(source, target, metric="sqeuclidean")
    source_order, target_order = linear_sum_assignment(distances)
    midpoint = (source[source_order] + target[target_order]) / 2
    return midpoint, float(distances[source_order, target_order].mean())


def _compare_time_and_candidates(
    source_states: np.ndarray,
    source_velocity: np.ndarray,
    target_states: np.ndarray,
    target_velocity: np.ndarray,
    fit_samples: int,
    waves: np.ndarray,
    probe_waves: np.ndarray,
    ridge: float,
    *,
    calibrated_source: tuple[np.ndarray, np.ndarray] | None = None,
    rank_sources: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
    capture_velocity: bool = False,
    baseline_reference: np.void | None = None,
) -> tuple[dict[str, float], dict[str, float], VelocitySlice | None]:
    fit_states = np.concatenate((source_states[:fit_samples], target_states[:fit_samples]))
    basis = PotentialBasis.from_samples(fit_states, waves)
    probe = PotentialBasis.from_samples(fit_states, probe_waves)
    source_coef = basis.fit(source_states[:fit_samples], source_velocity[:fit_samples], ridge)
    target_coef = basis.fit(target_states[:fit_samples], target_velocity[:fit_samples], ridge)
    source_eval = source_states[fit_samples:]
    target_eval = target_states[fit_samples:]

    # Equal-mass empirical W2 midpoint in the shared Euclidean missing-gene space.
    midpoint, cost = _matched_midpoints(source_eval, target_eval)
    if baseline_reference is not None:
        baseline_reference["center"] = basis.center
        baseline_reference["bandwidth"] = basis.bandwidth
        baseline_reference["target_coefficients"] = target_coef
        baseline_reference["midpoint"] = midpoint
    difference = basis.velocity(midpoint, source_coef - target_coef)
    squared_gap = float(np.mean(np.sum(difference ** 2, axis=1)))
    scores = {
        "squared_velocity_gap_per_gene": squared_gap / difference.shape[1],
        "half_squared_velocity_gap": squared_gap / 2,
        "w2_squared_per_gene": cost / difference.shape[1],
        "source_weak_residual_rms": probe.weak_residual(
            source_eval, basis.velocity(source_eval, source_coef) - source_velocity[fit_samples:]
        ),
        "target_weak_residual_rms": probe.weak_residual(
            target_eval, basis.velocity(target_eval, target_coef) - target_velocity[fit_samples:]
        ),
    }
    if calibrated_source is not None:
        calibrated_states, calibrated_velocity = calibrated_source
        calibrated_coef = basis.fit(
            calibrated_states[:fit_samples], calibrated_velocity[:fit_samples], ridge
        )
        calibrated_difference = basis.velocity(midpoint, calibrated_coef - target_coef)
        calibrated_gap = float(np.mean(np.sum(calibrated_difference ** 2, axis=1))) / 2
        calibrated_eval = calibrated_states[fit_samples:]
        _, calibrated_cost = _matched_midpoints(calibrated_eval, target_eval)
        correction = calibrated_difference - difference
        scores.update(
            calibrated_half_squared_velocity_gap=calibrated_gap,
            half_squared_velocity_gap_reduction=squared_gap / 2 - calibrated_gap,
            calibrated_w2_squared_per_gene=calibrated_cost / difference.shape[1],
            calibration_alignment=float(-np.mean(np.sum(difference * correction, axis=1))),
            calibration_movement_cost=float(np.mean(np.sum(correction ** 2, axis=1))) / 2,
            calibrated_source_weak_residual_rms=probe.weak_residual(
                calibrated_eval,
                basis.velocity(calibrated_eval, calibrated_coef) - calibrated_velocity[fit_samples:],
            ),
        )
    candidate_losses = {}
    for name, (states, velocities) in (rank_sources or {}).items():
        candidate_losses[name] = _candidate_path_loss(
            basis, midpoint, target_coef, states, velocities, fit_samples, ridge
        )
    velocity_slice = None
    if capture_velocity:
        velocity_slice = VelocitySlice(
            midpoint, basis.velocity(midpoint, source_coef), basis.velocity(midpoint, target_coef),
            scores["w2_squared_per_gene"], scores["squared_velocity_gap_per_gene"],
        )
    return scores, candidate_losses, velocity_slice


def _compare_time(
    source_states: np.ndarray,
    source_velocity: np.ndarray,
    target_states: np.ndarray,
    target_velocity: np.ndarray,
    fit_samples: int,
    waves: np.ndarray,
    probe_waves: np.ndarray,
    ridge: float,
    *,
    calibrated_source: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, float]:
    scores, _, _ = _compare_time_and_candidates(
        source_states, source_velocity, target_states, target_velocity, fit_samples,
        waves, probe_waves, ridge, calibrated_source=calibrated_source,
    )
    return scores


def _endpoint_mse(samples: np.ndarray, truth: np.ndarray, fit_samples: int) -> float:
    prediction = unit_expression(samples[fit_samples:].mean(axis=0, dtype=np.float64))
    return float(np.mean((prediction - truth) ** 2))


def _completion_neighborhood(
    coordinates: np.ndarray | None, test_indices: np.ndarray, spots: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return spots to predict once and each scored center's rows in that prediction array."""
    if coordinates is None or coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError("Spatial mean completion requires two spatial coordinates per ST spot.")
    pool = np.sort(test_indices)
    if not np.isfinite(coordinates[pool]).all():
        raise ValueError("Spatial mean completion requires finite coordinates for the eligible ST spots.")
    members = spots[:, None]
    count = min(SPATIAL_MEAN_NEIGHBORS, len(pool) - 1)
    if count:
        neighbors = nearest_spatial_rows(coordinates[pool], count)
        members = np.column_stack((spots, pool[neighbors[np.searchsorted(pool, spots)]]))
    # Retain the usual RNG draws for each scored center, even when --max-spots selects a subset.
    inference_spots = np.concatenate((spots, np.setdiff1d(members, spots)))
    positions = np.empty(len(coordinates), dtype=np.intp)
    positions[inference_spots] = np.arange(len(inference_spots))
    return inference_spots, positions[members]


def _completion_spots_per_batch(args, num_spots: int) -> int:
    """Pack whole spots up to the trajectory cap. Large K still splits within a spot."""
    return max(1, min(num_spots, args.batch_size // args.evaluation_samples))


def _completion_endpoints(
    args, source, sampler, spots, calibration=None, *, progress_label: str,
    calibrate_output: bool = True,
) -> Iterator[np.ndarray]:
    """Yield [K, missing genes] per spot, preserving the per-spot RNG stream."""
    missing = source.missing_mask.to(source.target_expression.device)
    draws = args.evaluation_samples
    group_size = _completion_spots_per_batch(args, len(spots))
    if group_size > 1 and not getattr(sampler, "row_separable", False):
        raise ValueError("Batching different spots requires a row-separable flow.")
    inputs = _spot_inputs(args, source, spots)
    with tqdm(total=len(spots), desc=progress_label, unit="spot", dynamic_ncols=True) as progress:
        while group := tuple(islice(inputs, group_size)):
            # Keep the original randn shape for each spot, including its unused fit draws.
            if len(group) == 1:
                _, condition, noise = group[0]
                noise = noise[args.fit_samples:]
            else:
                condition = torch.stack([c for _, c, _ in group])
                if draws > 1:
                    condition = condition.repeat_interleave(draws, dim=0)
                noise = torch.cat([z[args.fit_samples:] for _, _, z in group])
            _, _, endpoints = _path_samples(
                sampler, condition, missing, noise, (), args.batch_size,
                calibration=calibration, include_endpoint=True, calibrate_output=calibrate_output,
            )
            progress.update(len(group))
            yield from endpoints.reshape(len(group), draws, -1)


def _completion_predictions(
    args, source, sampler, spots, calibration=None, *, progress_label: str = "Completion",
    neighborhood: np.ndarray | None = None,
) -> np.ndarray:
    endpoints = _completion_endpoints(args, source, sampler, spots, calibration, progress_label=progress_label)
    means = np.stack([draws.mean(axis=0, dtype=np.float64) for draws in endpoints])
    if neighborhood is not None:
        means = means[neighborhood].mean(axis=1)
    return unit_expression(means)


def _translation_ablation_predictions(
    args, source, spots, translation: SharedTranslation, *, methods: Sequence[str],
) -> dict[str, np.ndarray]:
    predictions = {}
    for arm, input_calibration in (("output-only", None), ("input-only", translation)):
        source_method, translated_method = COMPLETION_ABLATION_ARMS[arm]
        means = {name: [] for name in (source_method, translated_method) if name in methods}
        if not means:
            continue
        # Each pass replays the same noise and provides endpoints for its requested arms.
        endpoints = _completion_endpoints(
            args, source, source.sampler, spots, input_calibration,
            progress_label=f"Fold {args.fold}, {' and '.join(means)}", calibrate_output=False,
        )
        for draws in endpoints:
            if source_method in means:
                means[source_method].append(draws.mean(axis=0, dtype=np.float64))
            if translated_method in means:
                translated = translation.forward_condition(draws)
                if not np.isfinite(translated).all():
                    raise FloatingPointError("Translation produced nonfinite endpoint states.")
                means[translated_method].append(translated.mean(axis=0, dtype=np.float64))
        for name, values in means.items():
            predictions[name] = unit_expression(np.stack(values))
    return predictions


def _compare_seed(
    args: argparse.Namespace,
    source,
    target_sampler: SourceFlowODESampler,
    test_indices: np.ndarray,
    target_seed: int,
    calibration: CalibrationAdapter | None,
    rank_candidates: Mapping[str, ObservedCalibrationAdapter],
    score_endpoints: bool,
    *,
    velocity_slices: dict[float, VelocitySlice] | None = None,
    reference_sampler: SourceFlowODESampler | None = None,
    baseline_reference_path: Path | None = None,
    progress_label: str | None = None,
) -> tuple[list[dict[str, object]], dict[str, float], tuple[float, dict[str, float]] | None]:
    if reference_sampler is None:
        reference_sampler = source.sampler
    missing = source.missing_mask.to(source.target_expression.device)
    dimensions = int(source.missing_mask.sum())
    if velocity_slices is not None and dimensions < 2:
        raise ValueError("The velocity plot requires at least two missing genes for PCA.")
    spots, waves, probe_waves, times = _evaluation_plan(args, test_indices, dimensions)
    spot_inputs = _spot_inputs(args, source, spots)
    baseline_reference = None
    if baseline_reference_path is not None:
        baseline_reference = np.lib.format.open_memmap(
            baseline_reference_path, mode="w+", dtype=_baseline_reference_dtype(args, dimensions),
            shape=(len(spots), len(times)),
        )
    if baseline_reference_path is not None or progress_label is not None:
        spot_inputs = tqdm(
            spot_inputs, total=len(spots),
            desc=progress_label or f"Fold {args.fold}, target seed {target_seed}",
            unit="spot", dynamic_ncols=True,
        )
    plot_spot = None
    if velocity_slices is not None:
        plot_spot = int(spots[0]) if args.velocity_spot is None else args.velocity_spot
        if plot_spot not in spots:
            raise ValueError(f"Velocity plot spot {plot_spot} is not among the sampled ST test spots.")
        times.append(1.0)
    rows = []
    candidate_path_loss = dict.fromkeys(rank_candidates, 0.0)
    baseline_mse = 0.0
    candidate_mse = dict.fromkeys(rank_candidates, 0.0)
    for spot_number, (spot, condition, noise) in enumerate(spot_inputs):
        if velocity_slices is not None and spot != plot_spot:
            # Advance the same noise stream as the numeric comparison.
            continue
        source_samples = _path_samples(
            reference_sampler, condition, missing, noise, times, args.batch_size,
            include_endpoint=score_endpoints,
        )
        source_states, source_velocity = source_samples[:2]
        target_states, target_velocity = _path_samples(
            target_sampler, condition, missing, noise, times, args.batch_size
        )
        if calibration is not None:
            calibrated_states, calibrated_velocity = _path_samples(
                source.sampler, condition, missing, noise, times, args.batch_size,
                calibration=calibration,
            )
        candidate_samples = {
            name: _path_samples(
                source.sampler, condition, missing, noise, times, args.batch_size,
                calibration=adapter, include_endpoint=score_endpoints,
            )
            for name, adapter in rank_candidates.items()
        }
        if score_endpoints:
            truth = source.target_expression[spot, missing].cpu().numpy()
            truth = unit_expression(truth)
            baseline_mse += _endpoint_mse(source_samples[2], truth, args.fit_samples)
            for name, samples in candidate_samples.items():
                candidate_mse[name] += _endpoint_mse(samples[2], truth, args.fit_samples)
        for time_index, time in enumerate(times):
            calibrated_source = (
                None if calibration is None else
                (calibrated_states[time_index], calibrated_velocity[time_index])
            )
            scores, path_losses, velocity_slice = _compare_time_and_candidates(
                source_states[time_index], source_velocity[time_index],
                target_states[time_index], target_velocity[time_index],
                args.fit_samples, waves, probe_waves, args.ridge,
                calibrated_source=calibrated_source,
                rank_sources={
                    name: (samples[0][time_index], samples[1][time_index])
                    for name, samples in candidate_samples.items()
                },
                capture_velocity=velocity_slices is not None,
                baseline_reference=(
                    baseline_reference[spot_number, time_index]
                    if baseline_reference is not None else None
                ),
            )
            if velocity_slices is not None and velocity_slice is not None:
                velocity_slices[time] = velocity_slice
            for name, loss in path_losses.items():
                candidate_path_loss[name] += loss
            rows.append({
                "spot_index": int(spot), "spot": source.spot_names[spot], "time": time,
                "target_seed": target_seed,
                **scores,
            })
    if baseline_reference is not None:
        baseline_reference.flush()
    endpoint_losses = None
    if score_endpoints:
        endpoint_losses = (
            baseline_mse / len(spots),
            {name: loss / len(spots) for name, loss in candidate_mse.items()},
        )
    return rows, {name: loss / len(rows) for name, loss in candidate_path_loss.items()}, endpoint_losses


def _compare_target_seeds(args, source, test_indices, targets, device) -> pd.DataFrame:
    seeds = sorted(targets)
    source.sampler.cpu()
    rows = []
    # Replay one unordered pair at a time. _compare_seed resets the evaluation RNGs,
    # so the spots, noise, and random basis directions match the source comparisons.
    for index, left in enumerate(seeds[:-1]):
        left_sampler = _load_target_checkpoint(args, Path(targets[left]["target_run_dir"]), device)[0]
        for right in seeds[index + 1:]:
            right_sampler = _load_target_checkpoint(args, Path(targets[right]["target_run_dir"]), device)[0]
            print(f"Comparing target seeds {left} and {right} on fold {args.fold}.", flush=True)
            pair_rows, _, _ = _compare_seed(
                args, source, right_sampler, test_indices, right, None, {}, False,
                reference_sampler=left_sampler,
                progress_label=f"Fold {args.fold}, target seeds {left} vs {right}",
            )
            for row in pair_rows:
                row["target_seed_left"] = left
            rows.extend(pair_rows)
            del right_sampler
        del left_sampler
    metrics = pd.DataFrame(rows).rename(columns={
        "target_seed": "target_seed_right",
        "source_weak_residual_rms": "left_weak_residual_rms",
        "target_weak_residual_rms": "right_weak_residual_rms",
    })
    keys = ["spot_index", "spot", "time", "target_seed_left", "target_seed_right"]
    return metrics[keys + list(metrics.columns.difference(keys))]


def _target_seed_control_summary(source_target: pd.DataFrame, target_target: pd.DataFrame) -> dict:
    columns = ["half_squared_velocity_gap", "squared_velocity_gap_per_gene", "w2_squared_per_gene"]
    source_by_time = source_target.groupby("time")[columns].mean()
    target_by_time = target_target.groupby("time")[columns].mean()
    return {
        "evaluated_spots": int(target_target["spot_index"].nunique()),
        "by_target_seed_pair": target_target.groupby(
            ["target_seed_left", "target_seed_right"], as_index=False
        )[columns].mean().to_dict("records"),
        "by_time": [
            {
                "time": time,
                "source_target_mean": scores.to_dict(),
                "target_target_mean": target_by_time.loc[time].to_dict(),
                "source_target_minus_target_target": (scores - target_by_time.loc[time]).to_dict(),
            }
            for time, scores in source_by_time.iterrows()
        ],
    }


def _plot_velocity_fields(
    slices_by_seed: Mapping[int, Mapping[float, VelocitySlice]],
    *,
    fold: int,
    spot: int,
    max_arrows: int,
    destination: Path,
) -> None:
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from sklearn.decomposition import PCA

    seeds = sorted(slices_by_seed)
    times = sorted(slices_by_seed[seeds[0]])
    time_means = {
        time: (
            np.mean([slices_by_seed[seed][time].w2_squared_per_gene for seed in seeds]),
            np.mean([slices_by_seed[seed][time].squared_velocity_gap_per_gene for seed in seeds]),
        )
        for time in times
    }

    def shift_label(state_gap: float, velocity_gap: float) -> str:
        return rf"$W_2^2/d={state_gap:.3g},\ L_v={velocity_gap:.3g}$"

    points = np.concatenate([slices_by_seed[seed][time].midpoint for seed in seeds for time in times])
    pca = PCA(n_components=2, svd_solver="full").fit(points)
    projected = pca.transform(points)
    projection = pca.components_.T

    panels = []
    for seed in seeds:
        for time in times:
            item = slices_by_seed[seed][time]
            base = pca.transform(item.midpoint)
            # Spread the arrow tails over the sampled cloud by farthest-point selection.
            index = int(np.argmin(np.sum((base - base.mean(axis=0)) ** 2, axis=1)))
            chosen = []
            nearest = np.full(len(base), np.inf)
            for _ in range(min(max_arrows, len(base))):
                chosen.append(index)
                nearest = np.minimum(nearest, np.sum((base - base[index]) ** 2, axis=1))
                index = int(nearest.argmax())
                if nearest[index] <= 0:
                    break
            panels.append((
                base, base[chosen], item.source[chosen] @ projection, item.target[chosen] @ projection,
            ))

    # Use one conversion from velocity to arrow length across all panels.
    span = max(float(np.ptp(projected, axis=0).max()), 1e-6)
    vectors = np.concatenate([vectors for _, _, source, target in panels for vectors in (source, target)])
    max_speed = max(float(np.linalg.norm(vectors, axis=1).max()), 1e-8)
    length_scale = 0.18 * span / max_speed
    limits = np.stack((projected.min(axis=0) - 0.24 * span, projected.max(axis=0) + 0.24 * span))
    source_color = "#4B5563"
    target_colors = ("#D9E7F4", "#FFC7CE", "#FFF9D9")
    midpoint_color = "#BFC7D0"
    anchor_color = "#374151"
    with plt.rc_context({
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{amsmath}",
        "font.family": "serif",
    }):
        figure, axes = plt.subplots(
            len(seeds), len(times), squeeze=False, sharex=True, sharey=True,
            figsize=(3.2 * len(times) + 0.8, 3.0 * len(seeds) + 0.95),
        )
        try:
            for row, seed in enumerate(seeds):
                for column, time in enumerate(times):
                    axis = axes[row, column]
                    base, anchors, source, target = panels[row * len(times) + column]
                    axis.scatter(*base.T, s=5, color=midpoint_color, linewidths=0)
                    for velocity, color, width in (
                        (source, source_color, 0.0045), (target, target_colors[row], 0.0035),
                    ):
                        axis.quiver(
                            *anchors.T, *(velocity * length_scale).T,
                            angles="xy", scale_units="xy", scale=1, pivot="tail", width=width,
                            color=color, edgecolor=anchor_color, linewidth=0.2,
                        )
                    axis.scatter(*anchors.T, s=6, color=anchor_color, linewidths=0, zorder=4)
                    axis.set(xlim=limits[:, 0], ylim=limits[:, 1], aspect="equal")
                    item = slices_by_seed[seed][time]
                    axis.text(
                        0.03, 0.97, shift_label(item.w2_squared_per_gene, item.squared_velocity_gap_per_gene),
                        transform=axis.transAxes, va="top", fontsize=8,
                    )
                    if row == 0:
                        axis.set_title(fr"$t={time:.4g}$" + "\nSeed mean " + shift_label(*time_means[time]), fontsize=9)
                    if column == 0:
                        axis.set_ylabel(f"Target {seed}\nPC 2")
                    if row == len(seeds) - 1:
                        axis.set_xlabel("PC 1")
            handles = [Patch(facecolor=source_color, edgecolor="#374151", label="Source flow")]
            handles.extend(
                Patch(facecolor=color, edgecolor="#374151", label=f"Target {seed}")
                for seed, color in zip(seeds, target_colors)
            )
            handles.extend([
                Line2D([], [], linestyle="none", marker="o", markersize=4,
                       color=midpoint_color, label="Wasserstein midpoints"),
                Line2D([], [], linestyle="none", marker="o", markersize=4,
                       color=anchor_color, label="Arrow anchors"),
            ])
            figure.suptitle(f"Velocity fields at shared probes (fold {fold}, ST spot {spot})")
            legend_columns = min(len(handles), max(2, len(times)))
            legend_rows = (len(handles) + legend_columns - 1) // legend_columns
            figure.legend(handles=handles, loc="lower center", ncol=legend_columns, frameon=False)
            figure.tight_layout(rect=(0, (0.25 + 0.30 * legend_rows) / figure.get_figheight(), 1, 0.95))
            temporary = destination.with_suffix(".png.tmp")
            try:
                figure.savefig(temporary, format="png", dpi=220)
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
        finally:
            plt.close(figure)


@torch.no_grad()
def _calibration_rank_scores(
    evaluation: CalibrationRankEvaluation,
    source,
    spots: list[int],
    baseline_path_losses: Mapping[int, float],
    candidate_path_losses: Mapping[int, dict[str, float]],
    endpoint_losses: tuple[float, dict[str, float]],
) -> tuple[pd.DataFrame, dict[str, object]]:
    try:
        from .metric import calibration_rank_correlations, fixed_rbf_mmd_squared
    except ImportError:
        from metric import calibration_rank_correlations, fixed_rbf_mmd_squared

    target_expression = source.target_expression
    target_observed = target_expression[spots][:, source.observed_mask.to(target_expression.device)]
    source_observed = torch.as_tensor(
        evaluation.source_observed, dtype=target_observed.dtype, device=target_observed.device
    ).detach()
    if source_observed.ndim != 2 or source_observed.shape[1] != target_observed.shape[1]:
        raise ValueError("Held-out source observations must match the compact observed gene order.")
    target_samples = target_observed.cpu().numpy()
    baseline_mmd = fixed_rbf_mmd_squared(
        source_observed.cpu().numpy(), target_samples, bandwidth=evaluation.mmd_bandwidth
    )
    baseline_mse, candidate_mse = endpoint_losses
    baseline_path_loss = float(np.mean(list(baseline_path_losses.values())))
    rows = []
    for name, adapter in evaluation.candidates.items():
        inverse_conditions = torch.stack([
            adapter.inverse_condition(condition.clone()) for condition in target_observed
        ])
        round_trip = adapter.forward_condition(inverse_conditions)
        if round_trip.shape != target_observed.shape or not torch.allclose(
            round_trip, target_observed, atol=1e-6
        ):
            raise ValueError(f"Calibration {name!r} must round-trip the evaluated target conditions.")
        transformed = adapter.forward_condition(source_observed.clone())
        if transformed.shape != source_observed.shape:
            raise ValueError(f"Calibration {name!r} must preserve the observed batch shape.")
        candidate_mmd = fixed_rbf_mmd_squared(
            transformed.detach().cpu().numpy(), target_samples, bandwidth=evaluation.mmd_bandwidth
        )
        candidate_path = float(np.mean([losses[name] for losses in candidate_path_losses.values()]))
        rows.append({
            "candidate": name,
            "baseline_mmd_squared": baseline_mmd,
            "candidate_mmd_squared": candidate_mmd,
            "delta_mmd_squared": baseline_mmd - candidate_mmd,
            "baseline_path_loss": baseline_path_loss,
            "candidate_path_loss": candidate_path,
            "delta_path_loss": baseline_path_loss - candidate_path,
            "baseline_mse": baseline_mse,
            "candidate_mse": candidate_mse[name],
            "delta_mse": baseline_mse - candidate_mse[name],
        })
    table = pd.DataFrame(rows)
    return table, {
        **calibration_rank_correlations(table),
        "calibration_method": evaluation.calibration_method,
        "calibration_artifact_method": evaluation.calibration_artifact_method,
        "delta_convention": "baseline_minus_candidate",
        "mmd_bandwidth": evaluation.mmd_bandwidth,
        "heldout_source_observations": len(source_observed),
        "heldout_target_spots": spots,
        "target_seed_count": len(candidate_path_losses),
        "by_target_seed": [
            {
                "target_seed": seed,
                "baseline_path_loss": baseline_path_losses[seed],
                "candidates": {
                    name: {
                        "candidate_path_loss": loss,
                        "delta_path_loss": baseline_path_losses[seed] - loss,
                    }
                    for name, loss in candidate_path_losses[seed].items()
                },
            }
            for seed in sorted(candidate_path_losses)
        ],
        "comparison_measure": "fixed_baseline_midpoint_per_target_seed",
        "endpoint_mse": "mean_evaluation_draws_then_clip_to_unit_interval_on_missing_genes",
    }


def _save_ranked_comparison(
    output: Path, evaluation: CalibrationRankEvaluation, scores: pd.DataFrame,
    rank_summary: dict, summary: dict, *,
    metrics: pd.DataFrame | None = None, control: pd.DataFrame | None = None,
    control_summary: dict | None = None,
) -> None:
    tables = {"calibration_rank_scores.csv": scores}
    reports = {"calibration_rank_summary.json": rank_summary}
    if metrics is not None:
        tables["path_comparison.csv"] = metrics
    if control is not None:
        tables["target_target_path_comparison.csv"] = control
        reports["target_target_summary.json"] = control_summary
    reports["summary.json"] = {
        **summary,
        "calibration_method": evaluation.calibration_method,
        "calibration_artifact_method": evaluation.calibration_artifact_method,
    }
    with calibration_outputs(output, evaluation.calibration_method, *tables, *reports) as staged:
        paths = dict(zip((*tables, *reports), staged))
        for name, table in tables.items():
            table.to_csv(paths[name], index=False)
        for name, report in reports.items():
            save_json(report, paths[name])


def _load_baseline_results(args):
    root = Path(args.baseline_dir).expanduser().resolve()
    summary = load_json(root / "summary.json")
    reference = summary.get("baseline_reference")
    if not isinstance(reference, dict) or reference.get("format_version") != BASELINE_REFERENCE_VERSION:
        raise ValueError(f"{root} needs a baseline saved with --save-baseline-reference.")
    settings = summary["settings"]
    changed = [name for name in BASELINE_SETTINGS if settings.get(name) != getattr(args, name)]
    if changed:
        raise ValueError(f"Evaluation settings differ from the saved baseline: {', '.join(changed)}.")
    if reference["checkpoint_sha256"] != _checkpoint_hashes(args):
        raise ValueError("Flow checkpoints or the target run order differ from the saved baseline.")
    path = root / "path_comparison.csv"
    if reference["path_comparison_sha256"] != sha256_file(path):
        raise ValueError(f"Path scores differ from the saved baseline: {path}.")
    return root, summary, pd.read_csv(path, float_precision="round_trip")


def _compare_saved_calibrations(args, root, source, test_indices, targets, candidates):
    dimensions = int(source.missing_mask.sum())
    missing = source.missing_mask.to(source.target_expression.device)
    spots, waves, _, times = _evaluation_plan(args, test_indices, dimensions)
    dtype = _baseline_reference_dtype(args, dimensions)
    references = {}
    for seed in targets:
        path = _baseline_reference_path(root, seed)
        saved = np.load(path, mmap_mode="r", allow_pickle=False)
        if saved.shape != (len(spots), len(times)) or saved.dtype != dtype:
            raise ValueError(f"Invalid baseline reference array: {path}.")
        references[seed] = saved

    candidate_losses = {seed: dict.fromkeys(candidates, 0.0) for seed in targets}
    candidate_mse = dict.fromkeys(candidates, 0.0)
    spot_inputs = tqdm(
        _spot_inputs(args, source, spots), total=len(spots),
        desc=f"Fold {args.fold}, calibration ranking", unit="spot", dynamic_ncols=True,
    )
    for spot_number, (spot, condition, noise) in enumerate(spot_inputs):
        truth = source.target_expression[spot, missing].cpu().numpy()
        truth = unit_expression(truth)
        samples = {
            name: _path_samples(
                source.sampler, condition, missing, noise, times, args.batch_size,
                calibration=adapter, include_endpoint=True,
            )
            for name, adapter in candidates.items()
        }
        for name, (_, _, endpoints) in samples.items():
            candidate_mse[name] += _endpoint_mse(endpoints, truth, args.fit_samples)
        for seed, saved in references.items():
            for time_index, reference in enumerate(saved[spot_number]):
                basis = PotentialBasis.from_normalization(
                    reference["center"], float(reference["bandwidth"]), waves,
                )
                for name, (states, velocities, _) in samples.items():
                    candidate_losses[seed][name] += _candidate_path_loss(
                        basis, reference["midpoint"], reference["target_coefficients"],
                        states[time_index], velocities[time_index], args.fit_samples, args.ridge,
                    )
    for losses in candidate_losses.values():
        for name in losses:
            losses[name] /= len(spots) * len(times)
    return spots.tolist(), candidate_losses, {name: loss / len(spots) for name, loss in candidate_mse.items()}


def _run_with_baseline(args: argparse.Namespace, device: torch.device) -> None:
    root, summary, metrics = _load_baseline_results(args)
    reference = summary.pop("baseline_reference")
    targets = {}
    for source, sampler, target, test_indices, target_dir, seed in _load_pairs(args, device):
        targets[seed] = {"target_run_dir": str(target_dir)}
        target_spot_protocol = target.get("target_spot_protocol", TARGET_HELD_OUT_SPOTS)
        del sampler, target
    if (
        reference["test_indices"] != test_indices.tolist()
        or summary.get("target_spot_protocol", TARGET_HELD_OUT_SPOTS) != target_spot_protocol
    ):
        raise ValueError("The ST spot protocol differs from the saved baseline.")

    output = Path(args.output_dir).expanduser().resolve() if args.calibration_dir else ensure_output_dir(args.output_dir)
    summary.update(
        baseline_dir=str(root), settings=vars(args), target_spot_protocol=target_spot_protocol
    )
    control = None
    control_summary = None
    if args.calibration_dir:
        evaluation = _load_prepared_calibration(args, source, test_indices, target_spot_protocol)
        spots, candidate_losses, candidate_mse = _compare_saved_calibrations(
            args, root, source, test_indices, targets, evaluation.candidates,
        )
        baseline_losses = {
            int(seed): sum(group["half_squared_velocity_gap"]) / len(group)
            for seed, group in metrics.groupby("target_seed", sort=False)
        }
        scores, rank_summary = _calibration_rank_scores(
            evaluation, source, spots, baseline_losses, candidate_losses,
            (reference["endpoint_mse"], candidate_mse),
        )
        rank_summary["endpoint_evaluation_draws"] = args.evaluation_samples
        rank_summary["target_spot_protocol"] = target_spot_protocol
    if args.target_target_control:
        control = _compare_target_seeds(args, source, test_indices, targets, device)
        control_summary = _target_seed_control_summary(metrics, control)
    if args.calibration_dir:
        _save_ranked_comparison(
            output, evaluation, scores, rank_summary, summary, control=control, control_summary=control_summary,
        )
    else:
        if control is not None:
            control.to_csv(output / "target_target_path_comparison.csv", index=False)
            save_json(control_summary, output / "target_target_summary.json")
        save_json(summary, output / "summary.json")
    print(f"Evaluation using the saved baseline at {root} written to {output}.")


def _completion_ablation_methods(arm: str, reuse_baselines: bool) -> tuple[str, ...]:
    if arm not in COMPLETION_ABLATION_ARMS:
        return COMPLETION_ABLATION_METHODS
    methods = COMPLETION_ABLATION_ARMS[arm] + (COMPLETION_BASELINES if reuse_baselines else ())
    return tuple(name for name in COMPLETION_ABLATION_METHODS if name in methods)


def _completion_ablation_filenames(arm: str) -> tuple[str, str]:
    stem = "input_output_calibration_ablation"
    if arm in COMPLETION_ABLATION_ARMS:
        stem += "_" + arm.replace("-", "_")
    return f"{stem}.csv", f"{stem}.json"


def _completion_comparisons(source_scores: Mapping[str, tuple[float, pd.DataFrame]]) -> dict:
    comparisons = {}
    if all(name in source_scores for name in COMPLETION_BASELINES):
        comparisons["paired_source_mmd_vs_identity"] = completion_improvement(
            source_scores["source_mmd"], source_scores["source_identity"],
        )
    ablation = {
        name: completion_improvement(source_scores[candidate], source_scores[reference])
        for name, candidate, reference in (
            ("input_only_vs_identity", "source_input_only", "source_identity"),
            ("output_only_vs_identity", "source_output_only", "source_identity"),
            ("full_vs_input_only", "source_mmd", "source_input_only"),
            ("full_vs_output_only", "source_mmd", "source_output_only"),
        )
        if candidate in source_scores and reference in source_scores
    }
    if ablation:
        comparisons["paired_completion_ablation"] = ablation
    return comparisons


def _completion_sampling_differences(saved: dict, current: dict) -> list[str]:
    changed = [name for name in COMPLETION_SAMPLING_SETTINGS if saved.get(name) != current.get(name)]
    # Old reports always integrated one spot at a time. Match both batch dimensions.
    saved_batch_size = saved.get("batch_size")
    draws = current["evaluation_samples"]
    if (
        not isinstance(saved_batch_size, int) or isinstance(saved_batch_size, bool) or saved_batch_size < 1
        or min(saved_batch_size, draws) != min(current["batch_size"], draws)
    ):
        changed.append("batch_size")
    if saved.get("spots_per_batch", 1) != current.get("spots_per_batch", 1):
        changed.append("spots_per_batch (check --batch-size)")
    return changed


def _read_completion_scores(
    csv_path: Path, summary_path: Path, saved: dict, methods: Sequence[str],
) -> dict[str, tuple[float, pd.DataFrame]]:
    metrics = ("SPCC", "SSIM", "RMSE", "JS")
    table = pd.read_csv(
        csv_path, usecols=["gene", "method", *metrics],
        dtype={"gene": str, "method": str, **dict.fromkeys(metrics, float)},
        keep_default_na=False, na_values=dict.fromkeys(metrics, [""]), float_precision="round_trip",
    )
    genes = saved["missing_genes"]
    source_scores = {}
    for name in methods:
        rows = [row for row in saved["by_method"] if row["method"] == name]
        if len(rows) != 1 or rows[0].get("target_seed") is not None:
            raise ValueError(f"Expected one {name} MSE entry in {summary_path}.")
        mse = rows[0]["mse"]
        if type(mse) not in (int, float) or not np.isfinite(mse) or mse < 0:
            raise ValueError(f"Invalid {name} MSE in {summary_path}.")
        scores = table.loc[table["method"] == name, ["gene", *metrics]].set_index("gene")
        if scores.index.has_duplicates or set(scores.index) != set(genes):
            raise ValueError(f"Saved {name} genes in {csv_path} differ from {summary_path}.")
        scores = scores.reindex(genes)
        if np.isinf(scores.to_numpy()).any() or summarize_gene_metrics(scores) != rows[0]["gene_metrics"]:
            raise ValueError(f"Saved {name} scores in {csv_path} differ from {summary_path}.")
        source_scores[name] = (float(mse), scores)
    return source_scores


def _save_completion_metrics(
    output: Path, method: str, filenames: tuple[str, str], summary: dict, tables: Sequence[pd.DataFrame],
) -> None:
    table = pd.concat(tables, ignore_index=True)
    table["target_seed"] = table["target_seed"].astype("Int64")
    with calibration_outputs(output, method, *filenames) as (csv_path, json_path):
        table.to_csv(csv_path, index=False)
        save_json(summary, json_path)
    print(f"Gene completion metrics saved to {output / calibration_filename(filenames[-1], method)}.")


def _load_completion_source_scores(
    current: dict, output: Path, checkpoint: Path, context: dict, *,
    full_calibration: Mapping[str, object] | None = None,
) -> tuple[dict[str, tuple[float, pd.DataFrame]], str, str | None]:
    """Read prior source scores for the same evaluation and optionally the same frozen shift."""
    method = current["completion_baseline_method"]
    summary_path = output / calibration_filename("completion_summary.json", method)
    csv_path = output / calibration_filename("gene_metrics.csv", method)
    if not (summary_path.is_file() and csv_path.is_file()):
        raise FileNotFoundError(f"Completion baseline reuse requires {summary_path} and {csv_path}.")

    summary_mtime = summary_path.stat().st_mtime_ns
    saved = load_json(summary_path)
    settings = saved["settings"]
    changed = _completion_sampling_differences(settings, current)
    changed.extend(
        name for name in ("preprocessing", "evaluated_spot_indices", "missing_genes")
        if saved.get(name) != context[name]
    )
    if saved.get("flow_mode", FULL_GENE_FLOW) != context.get("flow_mode", FULL_GENE_FLOW):
        changed.append("flow_mode")
    if saved.get("spatial_mean") != context.get("spatial_mean"):
        changed.append("spatial_mean")
    inputs = context["source_identity_inputs"]
    if "source_identity_inputs" in saved:
        saved_inputs = saved["source_identity_inputs"]
        saved_device = saved_inputs.get("device")
        changed.extend(
            name for name, value in inputs.items() if name != "device" and saved_inputs.get(name) != value
        )
    else:
        # Older summaries identify the inputs by path but do not include their hashes.
        saved_device = settings.get("device")
        run_dir = checkpoint.parent.parent
        saved_run = settings.get("source_run_dir")
        if not saved_run or Path(saved_run).expanduser().resolve() != run_dir:
            changed.append("source_run_dir")
        data_info = load_json(run_dir / "data_info.json")
        for name, default in (("sc_path", "sc_h5ad"), ("spatial_path", "spatial_h5ad")):
            old = settings.get(name) or data_info.get(default)
            new = current.get(name) or data_info.get(default)
            if not old or not new or Path(old).expanduser().resolve() != Path(new).expanduser().resolve():
                changed.append(name)
        if checkpoint.stat().st_mtime_ns > summary_mtime:
            changed.append("source checkpoint is newer than the baseline summary")
    if full_calibration is not None:
        # Older translation reports store the shift without calibration method metadata.
        saved_calibration = {
            "calibration_method": saved.get("calibration_method") or settings.get("calibration_method") or "translation",
            "calibration_artifact_method": saved.get(
                "calibration_artifact_method", CALIBRATION_METHODS["translation"].artifact_method,
            ),
            "selected_delta": saved.get("selected_delta"),
            "target_spot_protocol": saved.get("target_spot_protocol"),
        }
        changed.extend(name for name, value in saved_calibration.items() if value != full_calibration[name])
        if saved.get("translation_alpha", 1.0) != full_calibration.get("translation_alpha", 1.0):
            changed.append("translation_alpha")
    if changed:
        evaluation = "identity/full evaluation" if full_calibration is not None else "identity evaluation"
        raise ValueError(f"Cannot reuse {summary_path}: {evaluation} differs in {', '.join(changed)}.")

    methods = COMPLETION_BASELINES if full_calibration is not None else ("source_identity",)
    source_scores = _read_completion_scores(csv_path, summary_path, saved, methods)
    if summary_path.stat().st_mtime_ns != summary_mtime:
        raise ValueError(f"Completion baseline changed while reading {summary_path}.")
    return source_scores, summary_path.name, saved_device


def _run_completion_metrics(args: argparse.Namespace, device: torch.device) -> None:
    reports = []
    tables = []
    reused_summary = None
    requested_method = getattr(args, "calibration_method", None)
    reuse_method = getattr(args, "completion_baseline_method", None)
    spatial_base = SPATIAL_MEAN_BASES.get(requested_method)
    ablation = getattr(args, "completion_ablation", False)
    source_methods = _completion_ablation_methods(ablation, bool(reuse_method)) if ablation else COMPLETION_BASELINES

    def record(method, mse, scores, *, target_seed=None):
        reports.append({
            "method": method,
            "target_seed": target_seed,
            "mse": mse,
            "gene_metrics": summarize_gene_metrics(scores),
        })
        tables.append(scores.assign(method=method, target_seed=target_seed).reset_index())

    for source, sampler, target, test_indices, _, seed in _load_pairs(args, device):
        if not reports:
            target_spot_protocol = (
                target.get("target_spot_protocol", TARGET_HELD_OUT_SPOTS)
                if target is not None else TARGET_ALL_SPOTS
            )
            file_method, metadata, method_name, method = _calibration_metadata(
                args, source, test_indices, target_spot_protocol,
            )
            if ablation and method_name != "translation":
                raise ValueError("Completion ablation requires a prepared translation calibration.")
            selected_calibration, selected_parameters = read_selected_calibration(
                method, metadata, getattr(args, "translation_alpha", 1.0),
            )
            output_method = requested_method if spatial_base else method_name
            calibration_context = {
                "target_spot_protocol": target_spot_protocol,
                "calibration_method": output_method,
                "calibration_file": calibration_filename("calibration.json", file_method),
                "calibration_artifact_method": metadata["method"],
                **selected_parameters,
            }
            output = Path(args.output_dir).expanduser().resolve()
            spots = _evaluation_spots(args, test_indices, np.random.default_rng(args.seed))
            genes = [gene for gene, keep in zip(source.genes, source.missing_mask) if keep]
            missing = source.missing_mask.to(source.target_expression.device)
            expression = source.target_expression[spots.tolist()][:, missing].cpu().numpy()
            truth = unit_expression(expression)

            checkpoint = Path(args.source_run_dir).expanduser().resolve() / "checkpoints" / f"fold_{args.fold:02d}.pt"
            identity_context = {
                "preprocessing": source.checkpoint["preprocessing"],
                "flow_mode": source_flow_mode(source.checkpoint.get("model_config", {})),
                "evaluated_spot_indices": spots.tolist(),
                "missing_genes": genes,
                "source_identity_inputs": {
                    "checkpoint_sha256": sha256_file(checkpoint),
                    "sc_sha256": metadata["sc_sha256"],
                    "spatial_sha256": metadata["spatial_sha256"],
                    "device": str(source.target_expression.device),
                },
            }
            inference_spots, neighborhood = spots, None
            if spatial_base:
                inference_spots, neighborhood = _completion_neighborhood(
                    source.spatial_coordinates, test_indices, spots,
                )
                neighbor_rows = inference_spots[neighborhood].astype("<i8")
                identity_context["spatial_mean"] = {
                    "requested_neighbors": SPATIAL_MEAN_NEIGHBORS,
                    "neighbors_per_center": neighborhood.shape[1] - 1,
                    "pool_spots": len(test_indices),
                    "inferred_spots": len(inference_spots),
                    "neighbor_rows_sha256": hashlib.sha256(neighbor_rows.tobytes()).hexdigest(),
                }
            settings = {**vars(args), "spots_per_batch": _completion_spots_per_batch(args, len(inference_spots))}
            saved_scores = {}
            if reuse_method and (reuse_method in SPATIAL_MEAN_BASES) != bool(spatial_base):
                print(f"{reuse_method} uses different spatial averaging. Computing source_identity for this run.")
                reuse_method = None
            if reuse_method:
                saved_scores, reused_summary, identity_device = _load_completion_source_scores(
                    settings, output, checkpoint, identity_context,
                    full_calibration=calibration_context if ablation else None,
                )
                identity_context["source_identity_inputs"]["device"] = identity_device
                print(f"Reusing {', '.join(saved_scores)} from {output / reused_summary}.")

            if ablation and selected_calibration is not None:
                methods_to_score = [name for name in source_methods if name not in saved_scores]
                predictions = _translation_ablation_predictions(
                    args, source, spots, selected_calibration, methods=methods_to_score,
                )
                source_scores = saved_scores | {
                    name: score_completion(truth, prediction, genes=genes)
                    for name, prediction in predictions.items()
                }
            else:
                identity = saved_scores.get("source_identity")
                if identity is None:
                    prediction = _completion_predictions(
                        args, source, source.sampler, inference_spots, neighborhood=neighborhood,
                        progress_label=f"Fold {args.fold}, source_identity",
                    )
                    identity = score_completion(truth, prediction, genes=genes)
                source_scores = dict.fromkeys(source_methods, identity)
                source_scores.update(saved_scores)
                if selected_calibration is not None:
                    prediction = _completion_predictions(
                        args, source, source.sampler, inference_spots, selected_calibration, neighborhood=neighborhood,
                        progress_label=f"Fold {args.fold}, source_mmd",
                    )
                    source_scores["source_mmd"] = score_completion(truth, prediction, genes=genes)
            for name in source_methods:
                record(name, *source_scores[name])

        if sampler is not None and ablation not in COMPLETION_ABLATION_ARMS:
            prediction = _completion_predictions(
                args, source, sampler, inference_spots, neighborhood=neighborhood,
                progress_label=f"Fold {args.fold}, target_supervised seed {seed}",
            )
            record("target_supervised", *score_completion(truth, prediction, genes=genes), target_seed=seed)
        del sampler, target

    summary = {
        "settings": settings,
        **identity_context,
        **calibration_context,
        "test_spots": len(test_indices),
        "evaluated_spots": len(spots),
        "endpoint_evaluation_draws": args.evaluation_samples,
        "by_method": reports,
        **_completion_comparisons(source_scores),
    }
    if ablation:
        summary["ablation_device"] = str(source.target_expression.device)
    if reused_summary is not None:
        summary["source_identity_reused_from"] = reused_summary
        if ablation:
            summary["source_mmd_reused_from"] = reused_summary
    if spatial_base:
        summary["base_calibration_method"] = spatial_base
    filenames = _completion_ablation_filenames(ablation) if ablation else ("gene_metrics.csv", "completion_summary.json")
    _save_completion_metrics(output, output_method, filenames, summary, tables)


def _merge_completion_ablation(output: Path) -> None:
    """Combine the two completed source ablations without loading a flow or drawing noise."""
    reports = {}
    scores = {}
    input_files = {}
    for arm in COMPLETION_ABLATION_ARMS:
        csv_name, json_name = _completion_ablation_filenames(arm)
        csv_path, summary_path = output / csv_name, output / json_name
        if not (summary_path.is_file() and csv_path.is_file()):
            raise FileNotFoundError(f"Ablation merge requires {summary_path} and {csv_path}.")
        summary_mtime = summary_path.stat().st_mtime_ns
        report = load_json(summary_path)
        methods = _completion_ablation_methods(arm, bool(report.get("source_identity_reused_from")))
        if (
            report["settings"].get("completion_ablation") != arm
            or {row["method"] for row in report["by_method"]} != set(methods)
        ):
            raise ValueError(f"Unexpected methods or ablation mode in {summary_path}.")
        scores[arm] = _read_completion_scores(csv_path, summary_path, report, methods)
        reports[arm] = report
        input_files[summary_path] = summary_mtime

    input_report, output_report = reports["input-only"], reports["output-only"]
    changed = _completion_sampling_differences(input_report["settings"], output_report["settings"])
    changed.extend(name for name in (
        "preprocessing", "target_spot_protocol", "evaluated_spot_indices", "missing_genes",
        "calibration_method", "calibration_artifact_method", "selected_delta",
        "translation_alpha", "applied_delta",
        "source_identity_reused_from", "source_mmd_reused_from",
    ) if input_report.get(name) != output_report.get(name))
    if input_report.get("flow_mode", FULL_GENE_FLOW) != output_report.get("flow_mode", FULL_GENE_FLOW):
        changed.append("flow_mode")
    changed.extend(name for name in ("checkpoint_sha256", "sc_sha256", "spatial_sha256") if (
        input_report["source_identity_inputs"][name] != output_report["source_identity_inputs"][name]
    ))
    input_scores, output_scores = scores["input-only"], scores["output-only"]
    for name in COMPLETION_BASELINES:
        if name in input_scores and name in output_scores:
            input_mse, input_genes = input_scores[name]
            output_mse, output_genes = output_scores[name]
            if input_mse != output_mse or not input_genes.equals(output_genes):
                changed.append(name)
    if changed:
        raise ValueError(f"Cannot merge ablations in {output}: evaluations differ in {', '.join(changed)}.")
    if any(path.stat().st_mtime_ns != mtime for path, mtime in input_files.items()):
        raise ValueError(f"An ablation report in {output} changed while reading it.")

    source_scores = input_scores | output_scores
    entries = {row["method"]: row for report in reports.values() for row in report["by_method"]}
    summary = {
        **output_report,
        "settings": output_report["settings"] | {"completion_ablation": "merge", "device": None},
        "by_method": [entries[name] for name in COMPLETION_ABLATION_METHODS],
        "ablation_devices": {arm: report["ablation_device"] for arm, report in reports.items()},
        "ablation_source_reports": {arm: _completion_ablation_filenames(arm)[-1] for arm in reports},
        **_completion_comparisons(source_scores),
    }
    summary.pop("ablation_device")
    tables = [
        source_scores[name][1].assign(method=name, target_seed=None).reset_index()
        for name in COMPLETION_ABLATION_METHODS
    ]
    _save_completion_metrics(output, "translation", _completion_ablation_filenames("both"), summary, tables)


def run_comparison(
    args: argparse.Namespace,
    *,
    calibration: CalibrationAdapter | None = None,
    rank_evaluation: CalibrationRankEvaluation | None = None,
) -> None:
    """Evaluate fitted flows and optionally compare supplied calibrations."""
    device = torch.device("cpu") if args.check_only else resolve_device(args.device)
    if getattr(args, "completion_metrics", False):
        _run_completion_metrics(args, device)
        return
    if getattr(args, "baseline_dir", None):
        _run_with_baseline(args, device)
        return
    save_reference = getattr(args, "save_baseline_reference", False)
    checkpoint_hashes = _checkpoint_hashes(args) if save_reference else None
    plot_velocity = getattr(args, "plot_velocity", False)
    rank_candidates = rank_evaluation.candidates if rank_evaluation is not None else {}
    if rank_evaluation is not None and not args.check_only:
        if not rank_candidates or any(not isinstance(name, str) or not name.strip() for name in rank_candidates):
            raise ValueError("Provide at least one calibration candidate with a nonempty name.")
        if not np.isfinite(rank_evaluation.mmd_bandwidth) or rank_evaluation.mmd_bandwidth <= 0:
            raise ValueError("The MMD bandwidth must be positive and finite.")
    rows: list[dict[str, object]] = []
    targets: dict[int, dict[str, object]] = {}
    baseline_path_losses: dict[int, float] = {}
    candidate_path_losses: dict[int, dict[str, float]] = {}
    endpoint_losses = None
    output = None
    velocity_by_seed: dict[int, dict[float, VelocitySlice]] = {}
    plotted_spot = None
    for source, target_sampler, target, test_indices, target_dir, seed in _load_pairs(args, device):
        target_spot_protocol = target.get("target_spot_protocol", TARGET_HELD_OUT_SPOTS)
        spot_scope = "all ST spots" if target_spot_protocol == TARGET_ALL_SPOTS else "held-out ST spots"
        print(
            f"Flow checkpoints ready for fold {args.fold}, target seed {seed}: "
            f"{len(test_indices)} {spot_scope}."
        )
        if not args.check_only:
            if output is None:
                if getattr(args, "calibration_dir", None) is not None:
                    rank_evaluation = _load_prepared_calibration(
                        args, source, test_indices, target_spot_protocol
                    )
                    rank_candidates = rank_evaluation.candidates
                if rank_evaluation is not None and not save_reference:
                    output = Path(args.output_dir).expanduser().resolve()
                else:
                    output = ensure_output_dir(args.output_dir)
            if plot_velocity:
                velocity_by_seed[seed] = {}
                seed_rows, _, _ = _compare_seed(
                    args, source, target_sampler, test_indices, seed, None, {}, False,
                    velocity_slices=velocity_by_seed[seed],
                )
                plotted_spot = int(seed_rows[0]["spot_index"])
                del target_sampler, target
                continue
            seed_rows, seed_candidate_losses, seed_endpoint_losses = _compare_seed(
                args, source, target_sampler, test_indices, seed, calibration,
                rank_candidates,
                score_endpoints=(bool(rank_candidates) or save_reference) and endpoint_losses is None,
                baseline_reference_path=_baseline_reference_path(output, seed) if save_reference else None,
            )
            rows.extend(seed_rows)
            if rank_candidates:
                baseline_path_losses[seed] = sum(
                    row["half_squared_velocity_gap"] for row in seed_rows
                ) / len(seed_rows)
                candidate_path_losses[seed] = seed_candidate_losses
            if seed_endpoint_losses is not None:
                endpoint_losses = seed_endpoint_losses
            targets[seed] = {
                "target_seed": seed,
                "target_run_dir": str(target_dir),
                "target_validation": target.get("target_validation_performance"),
            }
        del target_sampler, target
    if args.check_only:
        return
    if plot_velocity:
        destination = output / f"velocity_fold{args.fold:02d}_spot{plotted_spot}.png"
        _plot_velocity_fields(
            velocity_by_seed, fold=args.fold, spot=plotted_spot,
            max_arrows=args.velocity_arrows, destination=destination,
        )
        print(f"Velocity plot saved to {destination}.")
        return

    metrics = pd.DataFrame(rows)
    target_control = None
    if getattr(args, "target_target_control", False):
        target_control = _compare_target_seeds(args, source, test_indices, targets, device)
    score_columns = metrics.columns[4:].tolist()
    primary_metric = "half_squared_velocity_gap"
    seed_scores = [primary_metric]
    if calibration is not None:
        seed_scores.extend(("calibrated_half_squared_velocity_gap", "half_squared_velocity_gap_reduction"))
    by_seed = metrics.groupby("target_seed")[score_columns].mean()
    by_seed_time = metrics.groupby(["target_seed", "time"])[score_columns].mean()
    by_time = by_seed_time.groupby(level="time")
    control_summary = _target_seed_control_summary(metrics, target_control) if target_control is not None else None
    if rank_evaluation is None or save_reference:
        metrics_path = output / "path_comparison.csv"
        metrics.to_csv(metrics_path, index=False)
    baseline_metadata = {}
    if save_reference:
        baseline_metadata["baseline_reference"] = {
            "format_version": BASELINE_REFERENCE_VERSION,
            "checkpoint_sha256": checkpoint_hashes,
            "path_comparison_sha256": sha256_file(metrics_path),
            "test_indices": test_indices.tolist(),
            "endpoint_mse": endpoint_losses[0],
        }
    summary = {
        "measure": "fixed_path_minimum_kinetic_velocity_gap",
        "primary_metric": primary_metric,
        "diagnostic_metrics": [
            name for name in score_columns
            if name == "w2_squared_per_gene" or "weak_residual_rms" in name
        ],
        "alignment": "identity",
        "metric": "euclidean_missing_gene_coordinates",
        "comparison_measure": "empirical_wasserstein_midpoint",
        "calibrated_comparison_measure": "fixed_baseline_midpoint" if calibration is not None else None,
        "preprocessing": source.checkpoint["preprocessing"],
        "flow_mode": source_flow_mode(source.checkpoint.get("model_config", {})),
        "target_spot_protocol": target_spot_protocol,
        "source_augmentation": source.checkpoint.get("augment_source", True),
        "source_validation": source.checkpoint.get("source_performance"),
        "target_validation": (
            next(iter(targets.values()))["target_validation"] if len(targets) == 1 else None
        ),
        "target_seed_count": len(targets),
        "by_target_seed": [
            {**targets[seed], "mean": scores.to_dict()}
            for seed, scores in by_seed.iterrows()
        ],
        "missing_genes": [gene for gene, keep in zip(source.genes, source.missing_mask) if keep],
        "test_spots": len(test_indices),
        "evaluated_spots": metrics["spot_index"].nunique(),
        "settings": vars(args),
        "mean": by_seed.mean().to_dict(),
        "std": (
            by_seed[seed_scores].std(ddof=1).to_dict()
            if len(targets) > 1 else dict.fromkeys(seed_scores)
        ),
        "by_time": by_time.mean().reset_index().to_dict("records"),
        "std_by_time": (
            by_time[seed_scores].std(ddof=1).reset_index().to_dict("records")
            if len(targets) > 1 else None
        ),
        **baseline_metadata,
    }
    if rank_evaluation is not None:
        rank_scores, rank_summary = _calibration_rank_scores(
            rank_evaluation, source, sorted(metrics["spot_index"].unique().tolist()),
            baseline_path_losses, candidate_path_losses, endpoint_losses,
        )
        rank_summary["endpoint_evaluation_draws"] = args.evaluation_samples
        rank_summary["target_spot_protocol"] = target_spot_protocol
        _save_ranked_comparison(
            output, rank_evaluation, rank_scores, rank_summary, summary,
            metrics=None if save_reference else metrics, control=target_control, control_summary=control_summary,
        )
    if rank_evaluation is None or save_reference:
        if target_control is not None:
            target_control.to_csv(output / "target_target_path_comparison.csv", index=False)
            save_json(control_summary, output / "target_target_summary.json")
        save_json(summary, output / "summary.json")
    print(f"Path comparison saved to {output}.")


def main(
    argv: Sequence[str] | None = None,
    *,
    calibration: CalibrationAdapter | None = None,
    rank_evaluation: CalibrationRankEvaluation | None = None,
) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run-dir")
    parser.add_argument(
        "--target-run-dir", action="append",
        help="Target flow run. Repeat the flag to compare multiple target training seeds.",
    )
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--sc-path")
    parser.add_argument("--spatial-path")
    parser.add_argument("--check-only", action="store_true", help="Check prerequisite runs on CPU.")
    parser.add_argument("--output-dir")
    parser.add_argument("--calibration-dir", help="Evaluate frozen candidates from prepare_observed_calibration.py.")
    parser.add_argument(
        "--calibration_method", "--calibration-method", choices=CALIBRATION_CHOICES,
        help="Select calibration files for evaluation or dataset correlation summaries.",
    )
    parser.add_argument(
        "--completion-metrics", action="store_true",
        help="Score held-out genes for the identity source, validation-selected calibration, and each target flow.",
    )
    parser.add_argument(
        "--completion-ablation", nargs="?", const="both", default=False,
        choices=("both", *COMPLETION_ABLATION_ARMS, "merge"),
        help="Score both translation ablations or one arm. 'merge' combines saved arms in --output-dir.",
    )
    parser.add_argument(
        "--completion-baseline-method", choices=CALIBRATION_CHOICES,
        help="Reuse saved source_identity scores in --output-dir. With --completion-ablation, also reuse source_mmd.",
    )
    parser.add_argument(
        "--save-baseline-reference", action="store_true",
        help="Save the reference paths and identity endpoint MSE for separate follow-up evaluations.",
    )
    parser.add_argument(
        "--baseline-dir",
        help="Reuse a saved source–target baseline for target–target or calibration evaluation.",
    )
    parser.add_argument(
        "--target-target-control", action="store_true",
        help="Also compare all unordered pairs of target seeds on the same evaluation grid and noise.",
    )
    parser.add_argument(
        "--statistic-correlation-dataset", "--statistic_correlation_dataset", nargs="+", metavar="DATASET",
        help="Summarize rank correlations from saved calibration scores for these datasets.",
    )
    parser.add_argument("--correlation-root", default="./results/calibration_ranking")
    parser.add_argument("--correlation-split-seed", type=int, default=0)
    parser.add_argument(
        "--plot-velocity", action="store_true",
        help="Plot velocities at shared identity midpoints for every evaluation time and t=1.",
    )
    parser.add_argument("--velocity-spot", type=int, help="Sampled ST row index (default: first sampled row).")
    parser.add_argument("--velocity-arrows", type=int, default=8, help="Maximum arrow pairs per panel.")
    parser.add_argument("--device")
    parser.add_argument(
        "--max-spots", type=int,
        help="Max held-out ST spots (0: all). Defaults to all for completion metrics and 16 otherwise.",
    )
    parser.add_argument("--num-times", type=int, default=5)
    parser.add_argument("--fit-samples", type=int, default=128)
    parser.add_argument("--evaluation-samples", type=int, default=128)
    parser.add_argument(
        "--batch-size", type=int, default=16,
        help="Max simultaneous ODE trajectories. Completion packs multiple spots when their draws fit.",
    )
    parser.add_argument("--rff-features", type=int, default=32)
    parser.add_argument("--ode-steps", type=int, default=20)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=1202)
    parser.add_argument("--allow-failed-performance", action="store_true", help="Allow diagnostic use of completed checkpoints below their validation thresholds.")
    parser.add_argument("--translation-alpha", "--alpha", type=float, default=1.0)
    args = parser.parse_args(argv)
    if args.translation_alpha != 1 and (
        not args.completion_metrics or args.calibration_method not in (None, "translation")
        or args.completion_ablation == "merge"
    ):
        parser.error("--translation-alpha applies to Translation completion evaluation only.")
    if args.completion_ablation == "merge":
        if not args.output_dir:
            parser.error("--completion-ablation merge requires --output-dir.")
        _merge_completion_ablation(Path(args.output_dir).expanduser().resolve())
        return
    if args.calibration_method in SPATIAL_MEAN_BASES and not args.completion_metrics:
        parser.error("Spatial averaging applies to --completion-metrics. For path ranking, select its pointwise base map.")
    if args.completion_baseline_method and not args.completion_metrics:
        parser.error("--completion-baseline-method requires --completion-metrics.")
    if args.completion_ablation:
        if not args.completion_metrics or args.calibration_method not in (None, "translation"):
            parser.error("--completion-ablation requires --completion-metrics with translation.")
        if args.completion_baseline_method not in (None, "translation"):
            parser.error("--completion-ablation reuses scores only from --completion-baseline-method translation.")
    if args.calibration_method and not (args.calibration_dir or args.statistic_correlation_dataset):
        parser.error("--calibration_method requires --calibration-dir or --statistic-correlation-dataset.")
    if args.max_spots is None:
        args.max_spots = 0 if args.completion_metrics else 16
    if args.statistic_correlation_dataset:
        if (
            args.source_run_dir or args.target_run_dir or args.calibration_dir or args.check_only
            or args.plot_velocity or args.target_target_control or args.baseline_dir
            or args.save_baseline_reference or args.completion_metrics or calibration is not None
            or rank_evaluation is not None
        ):
            parser.error("Dataset correlation summaries read saved results and run separately from flow evaluation.")
        if not args.output_dir or args.correlation_split_seed < 0:
            parser.error("Dataset correlation summaries require --output-dir and a nonnegative split seed.")
        try:
            from .metric import summarize_cross_dataset_correlations
        except ImportError:
            from metric import summarize_cross_dataset_correlations

        summary = summarize_cross_dataset_correlations(
            args.correlation_root, args.statistic_correlation_dataset, split_seed=args.correlation_split_seed,
            calibration_method=args.calibration_method,
        )
        output = Path(args.output_dir).expanduser().resolve()
        with calibration_outputs(output, args.calibration_method, "cross_dataset_correlations.json") as (path,):
            save_json(summary, path)
        print(f"Dataset correlations saved to {output}.")
        return

    if not args.source_run_dir:
        parser.error("Flow evaluation requires --source-run-dir.")
    if not args.target_run_dir and not args.completion_metrics:
        parser.error("--target-run-dir is required for path evaluation and checkpoint preflight.")
    if not args.check_only and not args.output_dir:
        parser.error("--output-dir is required for evaluation.")
    if args.completion_metrics and (
        not args.calibration_dir or args.check_only or args.plot_velocity
        or args.target_target_control or args.baseline_dir or args.save_baseline_reference
    ):
        parser.error("--completion-metrics requires --calibration-dir and runs separately from path evaluation.")
    if args.save_baseline_reference and (args.check_only or args.plot_velocity or args.baseline_dir):
        parser.error("--save-baseline-reference requires a new numeric source–target evaluation.")
    if args.baseline_dir and (
        args.check_only or args.plot_velocity or calibration is not None or rank_evaluation is not None
        or not (args.target_target_control or args.calibration_dir)
    ):
        parser.error("--baseline-dir requires --target-target-control or --calibration-dir.")
    if args.calibration_dir and (args.check_only or calibration is not None or rank_evaluation is not None):
        parser.error("--calibration-dir requires an evaluation with no Python-supplied adapters.")
    if args.target_target_control and (args.check_only or args.plot_velocity or len(args.target_run_dir) < 2):
        parser.error("--target-target-control requires numeric evaluation with at least two target runs.")
    if args.plot_velocity:
        if args.check_only or args.calibration_dir or calibration is not None or rank_evaluation is not None:
            parser.error("--plot-velocity is a separate mode for the identity baseline.")
        if len(args.target_run_dir) > 3:
            parser.error("--plot-velocity accepts up to three target runs.")
        if args.velocity_arrows < 1 or (args.velocity_spot is not None and args.velocity_spot < 0):
            parser.error("Velocity arrow count must be positive and the spot index must be nonnegative.")
        if shutil.which("latex") is None:
            parser.error("--plot-velocity requires LaTeX with amsmath and 'latex' on PATH.")
    if args.max_spots < 0 or min(args.fold, args.batch_size, args.ode_steps) < 1 or args.seed < 0:
        parser.error("Max spots and seed must be nonnegative. Fold, batch size and ODE steps must be positive.")
    if args.completion_metrics:
        if args.fit_samples < 0 or args.evaluation_samples < 1:
            parser.error("Completion metrics require nonnegative fit draws and at least one evaluation draw.")
    else:
        if args.num_times < 1 or args.rff_features < 0 or min(args.fit_samples, args.evaluation_samples) < 2:
            parser.error("Path evaluation requires positive times, nonnegative RFF features and at least two draws per split.")
        if not (np.isfinite(args.ridge) and args.ridge > 0):
            parser.error("Ridge must be positive and finite.")
    run_comparison(args, calibration=calibration, rank_evaluation=rank_evaluation)


if __name__ == "__main__":
    main()
