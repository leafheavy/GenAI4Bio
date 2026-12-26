"""Shared calibration maps, fitting methods and prepared artifacts."""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterator, Mapping, Protocol, Sequence, TypeVar
from uuid import uuid4

import numpy as np
import torch
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial.distance import cdist

try:
    from .utils import load_json
except ImportError:
    from utils import load_json


ExpressionArray = TypeVar("ExpressionArray", np.ndarray, torch.Tensor)
MULTI2_MIN_SCALE = 1.05
_SPLINE_BINS = 4
_SPLINE_INTERIOR = _SPLINE_BINS - 1
_SPLINE_IDENTITY = (0.0,) * (3 * _SPLINE_INTERIOR)
_SPLINE_MAX_ENDPOINT_EXPANSION = 0.5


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
    alpha: float = 1.0

    def __post_init__(self):
        if self.alpha < 0 or not math.isfinite(self.effective_delta):
            raise ValueError("Translation requires nonnegative finite alpha and a finite applied shift.")

    @property
    def effective_delta(self) -> float:
        return self.alpha * self.delta

    def forward_condition(self, source_observed: ExpressionArray) -> ExpressionArray:
        return source_observed + self.effective_delta

    def forward_missing(self, source_missing: ExpressionArray) -> ExpressionArray:
        return source_missing + self.effective_delta

    def inverse_condition(self, target_observed: torch.Tensor) -> torch.Tensor:
        return target_observed - self.effective_delta

    def push_forward(
        self, source_state: torch.Tensor, source_velocity: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return source_state + self.effective_delta, source_velocity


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


@dataclass(frozen=True)
class SharedMonotoneSpline:
    """Durkan et al.'s spline with identity tails, optionally rescaled on output."""

    x_knots: tuple[float, ...]
    y_knots: tuple[float, ...]
    derivatives: tuple[float, ...]
    epsilon_left: float = 0.0
    epsilon_right: float = 0.0

    def __post_init__(self) -> None:
        for knots in (self.x_knots, self.y_knots):
            if (
                len(knots) != _SPLINE_BINS + 1 or not all(map(math.isfinite, knots))
                or knots[0] != -1.0 or knots[-1] != 1.0
                or any(left >= right for left, right in zip(knots, knots[1:]))
            ):
                raise ValueError("A spline needs five increasing knots with endpoints -1 and 1.")
        if (
            len(self.derivatives) != _SPLINE_BINS + 1
            or any(not math.isfinite(d) or d <= 0 for d in self.derivatives)
            or self.derivatives[0] != 1.0 or self.derivatives[-1] != 1.0
        ):
            raise ValueError("A spline needs five positive derivatives with unit endpoint slopes.")
        if any(
            not 0.0 <= epsilon <= _SPLINE_MAX_ENDPOINT_EXPANSION
            for epsilon in (self.epsilon_left, self.epsilon_right)
        ):
            raise ValueError(f"Spline endpoint expansions must be in [0, {_SPLINE_MAX_ENDPOINT_EXPANSION:g}].")

    @lru_cache(maxsize=32)
    def _tensor_knots(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.tensor((self.x_knots, self.y_knots, self.derivatives), device=device, dtype=dtype)

    def _transform(
        self, values: ExpressionArray, *, inverse: bool = False, with_derivative: bool = False,
    ) -> tuple[ExpressionArray, ExpressionArray | None]:
        expanded = self.epsilon_left > 0.0 or self.epsilon_right > 0.0
        lower = -1.0 - self.epsilon_left
        scale = ((1.0 + self.epsilon_right) - lower) / 2.0
        if isinstance(values, torch.Tensor):
            xp = torch
            # The expanded forward map and inverse both round back to the model's dtype at the end.
            dtype = torch.float64 if inverse or expanded or values.dtype == torch.float64 else torch.float32
            x_knots, y_knots, derivatives = self._tensor_knots(values.device, dtype)
            inputs = values.to(dtype=dtype)
        else:
            xp = np
            dtype = np.result_type(values.dtype, np.float32)
            working_dtype = np.float64 if expanded else dtype
            x_knots, y_knots, derivatives = np.asarray(
                (self.x_knots, self.y_knots, self.derivatives), dtype=working_dtype,
            )
            inputs = values.astype(working_dtype, copy=False)

        if expanded and inverse:
            inputs = (inputs - lower) / scale - 1.0

        inside = (inputs > -1.0) & (inputs < 1.0)
        interior = xp.where(inside, inputs, 0.0)
        knots = y_knots if inverse else x_knots
        index = xp.searchsorted(knots[1:-1], interior, side="right")
        x_left, y_left = x_knots[index], y_knots[index]
        width = x_knots[index + 1] - x_left
        height = y_knots[index + 1] - y_left
        secant = height / width
        left_slope, right_slope = derivatives[index], derivatives[index + 1]

        derivative = None
        if inverse:
            fraction = (interior - y_left) / height
            # Eq. 6–8 divided by bin height, with the discriminant as a sum of nonnegative terms.
            linear = (1.0 - fraction) * left_slope - fraction * right_slope
            scaled = 2.0 * secant * fraction
            root = xp.sqrt(linear**2 + 2.0 * secant * scaled * (1.0 - fraction))
            position = scaled / (linear + scaled + root)
            mapped = x_left + width * position
        else:
            position = (interior - x_left) / width
            complement = 1.0 - position
            cross = position * complement
            denominator = secant * (position**2 + complement**2) + (left_slope + right_slope) * cross
            mapped = y_left + height * ((secant * position**2 + left_slope * cross) / denominator)
            if with_derivative:
                slope = (secant / denominator)**2 * (
                    right_slope * position**2 + 2.0 * secant * cross + left_slope * complement**2
                )
                derivative = xp.where(inside, slope, 1.0)

        result = xp.where(inside, mapped, inputs)
        if expanded and not inverse:
            # Rescale the identity tails too, matching the slopes at both endpoints.
            result = (lower + scale) + scale * result
            if derivative is not None:
                derivative = scale * derivative
        if isinstance(values, torch.Tensor) and values.is_floating_point():
            result = result.to(dtype=values.dtype)
        elif isinstance(values, np.ndarray):
            result = result.astype(dtype, copy=False)
        return result, derivative

    def forward_condition(self, source_observed: ExpressionArray) -> ExpressionArray:
        return self._transform(source_observed)[0]

    def inverse_condition(self, target_observed: torch.Tensor) -> torch.Tensor:
        return self._transform(target_observed, inverse=True)[0]

    def push_forward(
        self, source_state: torch.Tensor, source_velocity: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mapped, derivative = self._transform(source_state, with_derivative=True)
        assert derivative is not None
        return mapped, (derivative * source_velocity).to(source_velocity.dtype)


def _source_mmd_terms(mapped: ExpressionArray, target: ExpressionArray, bandwidth: float) -> float:
    try:
        from .metric import rbf_kernel_mean
    except ImportError:
        from metric import rbf_kernel_mean

    # The target-target term is constant during fitting.
    within_source = rbf_kernel_mean(mapped, mapped, bandwidth=bandwidth)
    cross_domain = rbf_kernel_mean(mapped, target, bandwidth=bandwidth)
    return within_source - 2.0 * cross_domain


def _minimize_on_grid(
    objective: Callable[[float], float], grid: np.ndarray, grid_scores: np.ndarray | None = None,
) -> float:
    if grid_scores is None:
        grid_scores = np.array([objective(point) for point in grid])
    index = int(np.argmin(grid_scores))
    bounds = (grid[max(0, index - 1)], grid[min(len(grid) - 1, index + 1)])
    result = minimize_scalar(objective, method="bounded", bounds=bounds)
    return float(result.x if result.success and result.fun < grid_scores[index] else grid[index])


def _fit_delta(source: ExpressionArray, target: ExpressionArray, bandwidth: float) -> float:
    # Translating the source leaves its within-domain kernel unchanged.
    # Score all grid offsets before discarding each block of cross-domain distances.
    tensor_input = isinstance(source, torch.Tensor)
    xp = torch if tensor_input else np
    target_sums = target.sum(axis=1)
    rows_per_block = max(1, 512**2 // len(target))
    denominator = 2 * bandwidth**2

    def score_offsets(offsets: np.ndarray) -> np.ndarray:
        deltas = offsets.tolist()
        totals = source.new_zeros((len(deltas),)) if tensor_input else np.zeros(len(deltas), dtype=np.float64)
        for start in range(0, len(source), rows_per_block):
            rows = source[start:start + rows_per_block]
            distance_squared = (
                torch.cdist(rows, target).square() if tensor_input
                else cdist(rows, target, metric="sqeuclidean")
            )
            cross_term = 2 * (rows.sum(axis=1)[:, None] - target_sums)
            for index, delta in enumerate(deltas):
                shifted = distance_squared + delta * (cross_term + source.shape[1] * delta)
                totals[index] += xp.exp(-xp.clip(shifted, 0, None) / denominator).sum()
        if tensor_input:
            totals = totals.cpu().numpy()
        return -totals / (len(source) * len(target))

    def objective(delta: float) -> float:
        return float(score_offsets(np.array([delta]))[0])

    # All cross-kernel terms peak at offsets in [-2, 2].
    grid = np.linspace(-2.0, 2.0, 81)
    return _minimize_on_grid(objective, grid, score_offsets(grid))


@dataclass(frozen=True)
class CalibrationMethod:
    """A scalar calibration family with zero as its identity fitting coordinate."""

    artifact_method: str
    parameter: str
    adapter: Callable[[float], ObservedCalibrationAdapter]
    fit_override: Callable[[ExpressionArray, ExpressionArray, float], float] | None = None
    from_fit_coordinate: Callable[[float], float] = float
    minimum_coordinate: float | None = None
    identity_coordinate = 0.0

    def fit(self, source: ExpressionArray, target: ExpressionArray, bandwidth: float) -> float:
        if self.fit_override is not None:
            return self.fit_override(source, target, bandwidth)

        def objective(coordinate: float) -> float:
            adapter = self.adapter(self.from_fit_coordinate(coordinate))
            return _source_mmd_terms(adapter.forward_condition(source), target, bandwidth)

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

    def selection_coordinates(self, fitted: float) -> tuple[float, ...]:
        coordinates = self.nearby_coordinates(fitted)
        if self.minimum_coordinate is None or self.minimum_coordinate <= self.identity_coordinate:
            return (self.identity_coordinate, *coordinates)
        return coordinates

    def ranking_coordinates(self, _fitted: float, selected: float) -> Iterator[tuple[int, float]]:
        for index, coordinate in enumerate(self.nearby_coordinates(selected), start=1):
            if abs(coordinate) >= 1e-8:  # The rank evaluator already computes the identity baseline.
                yield index, coordinate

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


@dataclass(frozen=True)
class SplineCalibrationMethod:
    artifact_method: str = "shared_rational_quadratic_spline_v1"
    expand_output: bool = False
    parameter = "spline"

    @property
    def identity_coordinate(self) -> tuple[float, ...]:
        return (*_SPLINE_IDENTITY, 0.0, 0.0) if self.expand_output else _SPLINE_IDENTITY

    def from_fit_coordinate(self, coordinate: tuple[float, ...]) -> dict[str, float | list[float]]:
        def knots(logits: tuple[float, ...]) -> list[float]:
            # The last logit is fixed because adding the same constant to all logits has no effect.
            sizes = np.exp((*logits, 0.0))
            return [-1.0, *(-1.0 + np.cumsum(sizes[:-1]) * (2.0 / sizes.sum())).tolist(), 1.0]

        shape_dimension = len(_SPLINE_IDENTITY)
        parameters: dict[str, float | list[float]] = {
            "x_knots": knots(coordinate[:_SPLINE_INTERIOR]),
            "y_knots": knots(coordinate[_SPLINE_INTERIOR:2 * _SPLINE_INTERIOR]),
            "derivatives": [1.0, *np.exp(coordinate[2 * _SPLINE_INTERIOR:shape_dimension]).tolist(), 1.0],
        }
        if self.expand_output:
            epsilon_left, epsilon_right = coordinate[shape_dimension:]
            parameters["epsilon_left"] = float(epsilon_left)
            parameters["epsilon_right"] = float(epsilon_right)
        return parameters

    def adapter(self, value: dict) -> SharedMonotoneSpline:
        try:
            x_knots = tuple(value["x_knots"])
            y_knots = tuple(value["y_knots"])
            derivatives = tuple(value["derivatives"])
            expansion = (value["epsilon_left"], value["epsilon_right"]) if self.expand_output else (0.0, 0.0)
            return SharedMonotoneSpline(x_knots, y_knots, derivatives, *expansion)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid prepared spline parameters.") from error

    def fit(self, source: ExpressionArray, target: ExpressionArray, bandwidth: float) -> tuple[float, ...]:
        source = source.to(torch.float64) if isinstance(source, torch.Tensor) else np.asarray(source, dtype=np.float64)

        def objective(coordinate: np.ndarray) -> float:
            spline = self.adapter(self.from_fit_coordinate(tuple(coordinate)))
            return _source_mmd_terms(spline.forward_condition(source), target, bandwidth)

        initial = np.asarray(self.identity_coordinate)
        baseline = objective(initial)
        # Bound log widths, heights and slopes for stable float32 condition round-trips.
        bounds = [(-1.0, 1.0)] * len(_SPLINE_IDENTITY)
        if self.expand_output:
            bounds += [(0.0, _SPLINE_MAX_ENDPOINT_EXPANSION)] * 2
        result = minimize(objective, initial, method="L-BFGS-B", bounds=bounds)
        if np.isfinite(result.fun) and result.fun < baseline:
            return tuple(result.x.tolist())
        return self.identity_coordinate

    @staticmethod
    def _strengths(fitted: tuple[float, ...]) -> tuple[tuple[float, ...], ...]:
        return tuple(tuple(strength * value for value in fitted) for strength in (0.2, 0.4, 0.6, 0.8, 1.0))

    def selection_coordinates(self, fitted: tuple[float, ...]) -> tuple[tuple[float, ...], ...]:
        return (self.identity_coordinate, *self._strengths(fitted))

    def ranking_coordinates(
        self, fitted: tuple[float, ...], _selected: tuple[float, ...],
    ) -> Iterator[tuple[int, tuple[float, ...]]]:
        # An identity-only fit still provides a valid candidate for the ranking entry point.
        coordinates = (fitted,) if fitted == self.identity_coordinate else self._strengths(fitted)
        return enumerate(coordinates, start=1)

    def read_candidate(self, metadata: dict) -> SharedMonotoneSpline:
        return self.adapter(metadata.get(self.parameter))

    def read_selected(self, metadata: dict) -> tuple[SharedMonotoneSpline | None, dict]:
        key = f"selected_{self.parameter}"
        value = metadata.get(key)
        spline = self.adapter(value)
        identity = (
            spline.epsilon_left == spline.epsilon_right == 0.0
            and spline.x_knots == spline.y_knots and all(d == 1.0 for d in spline.derivatives)
        )
        return (None if identity else spline), {key: value}


DEFAULT_CALIBRATION_METHOD = "translation"


def read_selected_calibration(definition, metadata, alpha: float = 1.0):
    """Scale only the frozen Translation, never its fit or validation candidates."""
    adapter, parameters = definition.read_selected(metadata)
    if alpha == 1.0:
        return adapter, parameters
    if definition.adapter is not SharedTranslation:
        raise ValueError("Only Translation supports a non-default alpha.")
    translation = SharedTranslation(parameters["selected_delta"], alpha)
    applied = translation.effective_delta
    return (translation if applied else None), {
        **parameters, "translation_alpha": alpha, "applied_delta": applied,
    }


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
    "spline_v1": SplineCalibrationMethod(),
    "spline_v2": SplineCalibrationMethod("shared_rational_quadratic_spline_v2", expand_output=True),
}

# Spatial averaging uses an existing pointwise map and runs only on completion endpoints.
SPATIAL_MEAN_NEIGHBORS = 6
SPATIAL_MEAN_BASES = {
    ("spatial_mean" if name == DEFAULT_CALIBRATION_METHOD else f"spatial_mean_{name}"): name
    for name in CALIBRATION_METHODS
}
CALIBRATION_CHOICES = (*CALIBRATION_METHODS, *SPATIAL_MEAN_BASES)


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


def prepared_calibration_method(
    metadata: dict, requested: str | None,
) -> tuple[str, CalibrationMethod | SplineCalibrationMethod]:
    name = metadata.get("calibration_method", DEFAULT_CALIBRATION_METHOD)
    base_name = SPATIAL_MEAN_BASES.get(name, name)
    method = CALIBRATION_METHODS.get(base_name)
    if method is None or metadata.get("method") != method.artifact_method:
        raise ValueError(
            f"Unrecognized calibration format {metadata.get('method')!r} for {name!r}. "
            "Re-run prepare_observed_calibration.py for this method."
        )
    if requested is not None and requested != name:
        raise ValueError(f"Requested calibration method {requested!r}, but calibration.json contains {name!r}.")
    if name in SPATIAL_MEAN_BASES and (
        metadata.get("base_calibration_method") != base_name
        or metadata.get("spatial_mean") != {"requested_neighbors": SPATIAL_MEAN_NEIGHBORS}
    ):
        raise ValueError(f"Invalid spatial averaging metadata for {name!r}.")
    return name, method


def load_calibration_artifact(
    directory: str | Path, requested: str | None,
) -> tuple[str | None, dict, str, CalibrationMethod | SplineCalibrationMethod]:
    root = Path(directory).expanduser()
    file_method = requested
    if not (root / calibration_filename("calibration.json", file_method)).is_file():
        # Older single-method directories use an unsuffixed filename.
        if (root / "calibration.json").is_file():
            file_method = None
        elif requested is None:
            available = [
                name for name in CALIBRATION_METHODS
                if (root / calibration_filename("calibration.json", name)).is_file()
            ]
            if len(available) > 1:
                raise ValueError(f"Select a calibration in {root} with --calibration_method.")
            if available:
                file_method = available[0]
    metadata = load_json(root / calibration_filename("calibration.json", file_method))
    name, method = prepared_calibration_method(metadata, requested or file_method)
    return file_method, metadata, name, method


def validate_calibration_context(
    metadata: Mapping[str, object], *, data_info: Mapping[str, object], fold: int,
    observed_genes: Sequence[str], preprocessing: str, target_spot_protocol: str,
    test_indices: np.ndarray, condition_shift: float | None = None,
) -> None:
    expected = {
        "fold": fold,
        "observed_genes": list(observed_genes),
        "sc_sha256": data_info["sc_sha256"],
        "spatial_sha256": data_info["spatial_sha256"],
        "preprocessing": preprocessing,
        "target_spot_protocol": target_spot_protocol,
        "target_test_indices": np.sort(test_indices).tolist(),
    }
    mismatches = [key for key, value in expected.items() if metadata.get(key) != value]
    if metadata.get("condition_shift") != condition_shift:
        mismatches.append("condition_shift")
    if mismatches:
        raise ValueError(f"Prepared calibration differs from evaluation in {', '.join(mismatches)}.")


def freeze_observed_calibration(
    name: str,
    source_fit: ExpressionArray,
    target_fit: ExpressionArray,
    source_val: ExpressionArray,
    target_val: ExpressionArray,
    bandwidth: float,
) -> dict:
    """Fit on observed genes, select by validation MMD² and record ranking candidates."""
    try:
        from .metric import fixed_rbf_mmd_squared
    except ImportError:
        from metric import fixed_rbf_mmd_squared

    method = CALIBRATION_METHODS[name]
    identity = method.identity_coordinate
    fitted = method.fit(source_fit, target_fit, bandwidth)
    source_val_tensor = torch.as_tensor(source_val)
    target_val_tensor = torch.as_tensor(target_val)

    @lru_cache(maxsize=None)
    def validation_mmd(coordinate: float | tuple[float, ...]) -> float:
        mapped = source_val_tensor
        if coordinate != identity:
            adapter = method.adapter(method.from_fit_coordinate(coordinate))
            mapped = adapter.forward_condition(source_val_tensor)
        if isinstance(source_val, np.ndarray):
            mapped = mapped.numpy()
        return fixed_rbf_mmd_squared(mapped, target_val, bandwidth=bandwidth)

    selected = min(method.selection_coordinates(fitted), key=validation_mmd)
    candidates = []
    for index, coordinate in method.ranking_coordinates(fitted, selected):
        value = method.from_fit_coordinate(coordinate)
        inverse = method.adapter(value).inverse_condition(target_val_tensor)
        candidates.append({
            "name": f"{name}_{index:02d}",
            method.parameter: value,
            "validation_mmd_squared": validation_mmd(coordinate),
            "validation_inverse_outside_unit_range_fraction": (
                torch.count_nonzero((inverse < -1) | (inverse > 1)).item() / inverse.numel()
            ),
        })

    return {
        "method": method.artifact_method,
        "calibration_method": name,
        f"train_{method.parameter}": method.from_fit_coordinate(fitted),
        f"selected_{method.parameter}": method.from_fit_coordinate(selected),
        "baseline_validation_mmd_squared": validation_mmd(identity),
        "candidates": candidates,
    }
