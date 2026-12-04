"""Shared calibration maps and fitting methods for the source flow."""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterator, Protocol, TypeVar
from uuid import uuid4

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import cdist


ExpressionArray = TypeVar("ExpressionArray", np.ndarray, torch.Tensor)
MULTI2_MIN_SCALE = 1.05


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

    def forward_condition(self, source_observed: ExpressionArray) -> ExpressionArray: ...


@dataclass(frozen=True)
class SharedTranslation:
    delta: float

    def forward_condition(self, source_observed: ExpressionArray) -> ExpressionArray:
        return source_observed + self.delta

    def inverse_condition(self, target_observed: torch.Tensor) -> torch.Tensor:
        return target_observed - self.delta

    def push_forward(
        self, source_state: torch.Tensor, source_velocity: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return source_state + self.delta, source_velocity


@dataclass(frozen=True)
class SharedMultiplication:
    """Multiply flow-model coordinates x = 2u - 1 by a shared positive scale."""

    scale: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Multiplication scale must be positive and finite.")

    def forward_condition(self, source_observed: ExpressionArray) -> ExpressionArray:
        return source_observed * self.scale

    def inverse_condition(self, target_observed: torch.Tensor) -> torch.Tensor:
        return target_observed / self.scale

    def push_forward(
        self, source_state: torch.Tensor, source_velocity: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_condition(source_state), source_velocity * self.scale


def _multi2_adapter(scale: float) -> SharedMultiplication:
    if scale < MULTI2_MIN_SCALE:
        raise ValueError(f"multi2 scale must be at least {MULTI2_MIN_SCALE:g}.")
    return SharedMultiplication(scale)


@dataclass(frozen=True)
class SharedRotation:
    """Add tau to tan(pi * x / 2) and recover x from the new angle."""

    tau: float

    @staticmethod
    def _transform(values: ExpressionArray, tau: float) -> tuple[ExpressionArray, ExpressionArray]:
        xp = torch if isinstance(values, torch.Tensor) else np
        if tau == 0.0:
            return values, xp.ones_like(values)

        # atan2 computes the equivalent angle without evaluating tan at its poles.
        inside = abs(values) < 1.0
        angle = (math.pi / 2.0) * xp.where(inside, values, 0.0)
        horizontal = xp.cos(angle)
        vertical = xp.sin(angle) + tau * horizontal
        mapped = (2.0 / math.pi) * xp.arctan2(vertical, horizontal)
        # The endpoint slopes equal one, so the exterior can be extended by identity.
        radius_squared = xp.where(inside, horizontal**2 + vertical**2, 1.0)
        return xp.where(inside, mapped, values), radius_squared

    def forward_condition(self, source_observed: ExpressionArray) -> ExpressionArray:
        mapped, _ = self._transform(source_observed, self.tau)
        return mapped

    def inverse_condition(self, target_observed: torch.Tensor) -> torch.Tensor:
        mapped, _ = self._transform(target_observed, -self.tau)
        return mapped

    def push_forward(
        self, source_state: torch.Tensor, source_velocity: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mapped, radius_squared = self._transform(source_state, self.tau)
        # The derivative of the mapped angle is the inverse squared length.
        return mapped, source_velocity / radius_squared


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


@dataclass(frozen=True)
class CalibrationMethod:
    """A scalar calibration family with zero as its identity fitting coordinate."""

    artifact_method: str
    parameter: str
    adapter: Callable[[float], ObservedCalibrationAdapter]
    fit_override: Callable[[np.ndarray, np.ndarray, float], float] | None = None
    from_fit_coordinate: Callable[[float], float] = float
    minimum_coordinate: float | None = None

    def fit(self, source: np.ndarray, target: np.ndarray, bandwidth: float) -> float:
        if self.fit_override is not None:
            return self.fit_override(source, target, bandwidth)

        try:
            from .metric import rbf_kernel_mean
        except ImportError:
            from metric import rbf_kernel_mean

        def objective(coordinate: float) -> float:
            adapter = self.adapter(self.from_fit_coordinate(coordinate))
            mapped = adapter.forward_condition(source)
            # The target-target term is constant; the source-source term varies.
            within_source = rbf_kernel_mean(mapped, mapped, bandwidth=bandwidth)
            cross_domain = rbf_kernel_mean(mapped, target, bandwidth=bandwidth)
            return within_source - 2.0 * cross_domain

        lower = -2.0 if self.minimum_coordinate is None else self.minimum_coordinate
        return _minimize_on_grid(objective, np.linspace(lower, 2.0, 21))

    def nearby_coordinates(self, center: float) -> tuple[float, ...]:
        step = 0.05
        nearby = tuple(center + offset * step for offset in range(-2, 3))
        if self.minimum_coordinate is None:
            return nearby

        feasible = tuple(coordinate for coordinate in nearby if coordinate >= self.minimum_coordinate)
        # Keep enough distinct candidates for ranking near the lower bound.
        missing = len(nearby) - len(feasible)
        return feasible + tuple(nearby[-1] + offset * step for offset in range(1, missing + 1))

    def read_candidate(self, metadata: dict) -> ObservedCalibrationAdapter:
        return self.adapter(self._read_parameter(metadata, self.parameter))

    def read_selected(self, metadata: dict) -> tuple[ObservedCalibrationAdapter | None, dict[str, float]]:
        key = f"selected_{self.parameter}"
        value = self._read_parameter(metadata, key)
        adapter = self.adapter(value)
        return (None if value == self.from_fit_coordinate(0.0) else adapter), {key: value}

    @staticmethod
    def _read_parameter(metadata: dict, key: str) -> float:
        value = metadata.get(key)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"Prepared calibration must have a finite {key}.")
        return float(value)


DEFAULT_CALIBRATION_METHOD = "translation"
CALIBRATION_METHODS = {
    "translation": CalibrationMethod(
        "shared_translation_v1", "delta", SharedTranslation, fit_override=_fit_delta,
    ),
    "multiplication": CalibrationMethod(
        "shared_multiplication_v2", "scale", SharedMultiplication, from_fit_coordinate=math.exp,
    ),
    "multi2": CalibrationMethod(
        f"shared_multiplication_ge{MULTI2_MIN_SCALE:g}_v1", "scale", _multi2_adapter,
        from_fit_coordinate=math.exp, minimum_coordinate=math.log(MULTI2_MIN_SCALE),
    ),
    "rotate": CalibrationMethod("shared_rotate_v1", "tau", SharedRotation),
}


def calibration_filename(filename: str, method: str | None) -> str:
    """Keep the original translation names and qualify other methods before the extension."""
    if method is None or method == DEFAULT_CALIBRATION_METHOD:
        return filename
    path = Path(filename)
    suffix = "multi" if method == "multiplication" else method
    return f"{path.stem}_{suffix}{path.suffix}"


@contextmanager
def calibration_outputs(directory: str | Path, method: str | None, *filenames: str) -> Iterator[tuple[Path, ...]]:
    """Stage sibling files and publish the last (summary) file as the completion marker."""
    root = Path(directory).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    paths = [root / calibration_filename(name, method) for name in filenames]
    token = uuid4().hex
    staged = tuple(path.with_name(f".{path.stem}.{token}{path.suffix}") for path in paths)
    try:
        yield staged
        if not all(path.is_file() for path in staged):
            raise FileNotFoundError("Missing staged calibration output.")
        if len(paths) > 1:
            paths[-1].unlink(missing_ok=True)
        for temporary, destination in zip(staged, paths):
            temporary.replace(destination)
    finally:
        for temporary in staged:
            temporary.unlink(missing_ok=True)


def prepared_calibration_method(metadata: dict, requested: str | None) -> tuple[str, CalibrationMethod]:
    name = metadata.get("calibration_method", DEFAULT_CALIBRATION_METHOD)
    method = CALIBRATION_METHODS.get(name)
    if method is None or metadata.get("method") != method.artifact_method:
        raise ValueError(
            f"Unrecognized calibration format {metadata.get('method')!r} for {name!r}. "
            "Re-run prepare_observed_calibration.py for this method."
        )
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
        if coordinate == 0.0:
            mapped = source_val
        else:
            adapter = method.adapter(method.from_fit_coordinate(coordinate))
            mapped = adapter.forward_condition(source_val_tensor).numpy()
        return fixed_rbf_mmd_squared(mapped, target_val, bandwidth=bandwidth)

    validation_coordinates = method.nearby_coordinates(fitted)
    if method.minimum_coordinate is None or method.minimum_coordinate <= 0.0:
        validation_coordinates = (0.0, *validation_coordinates)
    selected = min(validation_coordinates, key=validation_mmd)
    candidates = []
    for index, coordinate in enumerate(method.nearby_coordinates(selected), start=1):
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
