"""Shared calibration maps and fitting methods for the source flow."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Protocol, TypeVar

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import cdist


class CalibrationAdapter(Protocol):
    """Map observed target conditions back to the source domain.

    Push-forward receives full source states and tangents with zero observed
    velocity. It maps the states and applies the differential to the tangents.
    """

    def inverse_condition(self, target_observed: torch.Tensor) -> torch.Tensor: ...

    def push_forward(
        self, source_state: torch.Tensor, source_velocity: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


class ObservedCalibrationAdapter(CalibrationAdapter, Protocol):
    """A fitted calibration that can also transform batches of observed source rows."""

    def forward_condition(self, source_observed: torch.Tensor) -> torch.Tensor: ...


@dataclass(frozen=True)
class SharedTranslation:
    delta: float

    def forward_condition(self, source_observed: torch.Tensor) -> torch.Tensor:
        return source_observed + self.delta

    def inverse_condition(self, target_observed: torch.Tensor) -> torch.Tensor:
        return target_observed - self.delta

    def push_forward(
        self, source_state: torch.Tensor, source_velocity: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return source_state + self.delta, source_velocity


ExpressionArray = TypeVar("ExpressionArray", np.ndarray, torch.Tensor)


def _scale_expression(values: ExpressionArray, scale: float) -> tuple[ExpressionArray, ExpressionArray]:
    # In x = 2u - 1, multiplying log1p expression by scale is a fractional map.
    # Linear tails match its endpoint slopes for ODE states outside [-1, 1].
    where = torch.where if isinstance(values, torch.Tensor) else np.where
    below = values < -1.0
    above = values > 1.0
    scaled = scale * (1.0 + values)
    remaining = 1.0 - values
    denominator = where(below, 2.0, where(above, 2.0 * scale, scaled + remaining))
    mapped = where(
        below, scaled - 1.0,
        where(above, 1.0 + (values - 1.0) / scale, (scaled - remaining) / denominator),
    )
    return mapped, denominator


@dataclass(frozen=True)
class SharedMultiplication:
    """Scale log1p expression with slope-matched linear tails for ODE states."""

    scale: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Multiplication scale must be positive and finite.")

    def forward_condition(self, source_observed: torch.Tensor) -> torch.Tensor:
        mapped, _ = _scale_expression(source_observed, self.scale)
        return mapped

    def inverse_condition(self, target_observed: torch.Tensor) -> torch.Tensor:
        mapped, _ = _scale_expression(target_observed, 1.0 / self.scale)
        return mapped

    def push_forward(
        self, source_state: torch.Tensor, source_velocity: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mapped, denominator = _scale_expression(source_state, self.scale)
        derivative = 4.0 * self.scale / denominator.square()
        return mapped, derivative * source_velocity


def _minimize_on_grid(objective: Callable[[float], float], grid: np.ndarray) -> float:
    index = min(range(len(grid)), key=lambda i: objective(grid[i]))
    bounds = (grid[max(0, index - 1)], grid[min(len(grid) - 1, index + 1)])
    result = minimize_scalar(objective, method="bounded", bounds=bounds)
    return float(result.x if result.success and result.fun < objective(grid[index]) else grid[index])


def _fit_delta(source: np.ndarray, target: np.ndarray, bandwidth: float) -> float:
    # Translating the source leaves its within-domain kernel unchanged.
    # Minimize MMD by maximizing the cross-domain kernel mean.
    distance_squared = cdist(source, target, metric="sqeuclidean")
    cross_term = 2 * (source.sum(axis=1)[:, None] - target.sum(axis=1)[None, :])

    def objective(delta: float) -> float:
        shifted = distance_squared + delta * (cross_term + source.shape[1] * delta)
        return -float(np.exp(-np.maximum(shifted, 0) / (2 * bandwidth**2)).mean())

    # All cross-kernel terms peak at offsets in [-2, 2].
    return _minimize_on_grid(objective, np.linspace(-2.0, 2.0, 81))


def _fit_log_scale(source: np.ndarray, target: np.ndarray, bandwidth: float) -> float:
    try:
        from .metric import rbf_kernel_mean
    except ImportError:
        from metric import rbf_kernel_mean

    def objective(log_scale: float) -> float:
        mapped, _ = _scale_expression(source, math.exp(log_scale))
        # The target-target term is constant. The transformed source-source term varies.
        within_source = rbf_kernel_mean(mapped, mapped, bandwidth=bandwidth)
        cross_domain = rbf_kernel_mean(mapped, target, bandwidth=bandwidth)
        return within_source - 2.0 * cross_domain

    return _minimize_on_grid(objective, np.linspace(-2.0, 2.0, 21))


@dataclass(frozen=True)
class CalibrationMethod:
    """A scalar calibration family with zero as its identity fitting coordinate."""

    artifact_method: str
    parameter: str
    adapter: Callable[[float], ObservedCalibrationAdapter]
    fit: Callable[[np.ndarray, np.ndarray, float], float]
    from_fit_coordinate: Callable[[float], float] = float

    def read_candidate(self, metadata: dict) -> ObservedCalibrationAdapter:
        return self.adapter(self._read_parameter(metadata, self.parameter))

    def read_selected(self, metadata: dict) -> tuple[ObservedCalibrationAdapter | None, dict[str, float]]:
        key = f"selected_{self.parameter}"
        value = self._read_parameter(metadata, key)
        adapter = None if value == self.from_fit_coordinate(0.0) else self.adapter(value)
        return adapter, {key: value}

    @staticmethod
    def _read_parameter(metadata: dict, key: str) -> float:
        value = metadata.get(key)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"Prepared calibration must have a finite {key}.")
        return float(value)


DEFAULT_CALIBRATION_METHOD = "translation"
CALIBRATION_METHODS = {
    "translation": CalibrationMethod("shared_translation_v1", "delta", SharedTranslation, _fit_delta),
    "multiplication": CalibrationMethod(
        "shared_multiplication_v1", "scale", SharedMultiplication, _fit_log_scale, math.exp,
    ),
}


def prepared_calibration_method(metadata: dict, requested: str | None) -> tuple[str, CalibrationMethod]:
    name = metadata.get("calibration_method", DEFAULT_CALIBRATION_METHOD)
    method = CALIBRATION_METHODS.get(name)
    if method is None or metadata.get("method") != method.artifact_method:
        raise ValueError("Unrecognized method or format in calibration.json.")
    if requested is not None and requested != name:
        raise ValueError(f"Requested calibration method {requested!r}, but calibration.json contains {name!r}.")
    return name, method


def freeze_observed_calibration(
    name: str,
    source_fit: np.ndarray,
    target_fit: np.ndarray,
    source_val: np.ndarray,
    target_val: np.ndarray,
    bandwidth: float,
) -> dict:
    """Fit on observed genes, select by validation MMD² and record nearby candidates."""
    try:
        from .metric import fixed_rbf_mmd_squared
    except ImportError:
        from metric import fixed_rbf_mmd_squared

    method = CALIBRATION_METHODS[name]
    fitted = method.fit(source_fit, target_fit, bandwidth)
    source_val_tensor = torch.from_numpy(source_val)
    target_val_tensor = torch.from_numpy(target_val)

    @lru_cache(maxsize=None)
    def validation_mmd(coordinate: float) -> float:
        adapter = method.adapter(method.from_fit_coordinate(coordinate))
        mapped = adapter.forward_condition(source_val_tensor).numpy()
        return fixed_rbf_mmd_squared(mapped, target_val, bandwidth=bandwidth)

    offsets = (-0.10, -0.05, 0.0, 0.05, 0.10)
    selected = min((0.0, *(fitted + offset for offset in offsets)), key=validation_mmd)
    candidates = []
    for index, offset in enumerate(offsets, start=1):
        coordinate = selected + offset
        if abs(coordinate) < 1e-8:
            continue  # The rank evaluator already computes the identity baseline.
        value = method.from_fit_coordinate(coordinate)
        inverse = method.adapter(value).inverse_condition(target_val_tensor).numpy()
        candidates.append({
            "name": f"{name}_{index:02d}",
            method.parameter: value,
            "validation_mmd_squared": validation_mmd(coordinate),
            "validation_inverse_outside_unit_range_fraction": float(
                np.mean((inverse < -1) | (inverse > 1))
            ),
        })

    return {
        "method": method.artifact_method,
        "calibration_method": name,
        f"train_{method.parameter}": method.from_fit_coordinate(fitted),
        f"selected_{method.parameter}": method.from_fit_coordinate(selected),
        "baseline_validation_mmd_squared": validation_mmd(0.0),
        "candidates": candidates,
    }
