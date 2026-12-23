"""Interval approximation of (P.6–7) from distributions of sampler states."""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve

from flow_path_comparison import PotentialBasis, _directions, _matched_midpoints


def potentials(basis: PotentialBasis, states: np.ndarray) -> np.ndarray:
    """Antiderivatives of the gradient features used by PotentialBasis."""
    z = (states - basis.center) / basis.bandwidth
    phase = z @ basis.waves.T
    return basis.bandwidth * np.concatenate((z, z**2 / 2, np.sin(phase), -np.cos(phase)), axis=1)


def _moment_change(basis, left, right, dt):
    return (potentials(basis, right).mean(0) - potentials(basis, left).mean(0)) / dt


def _fit(basis, left, right, dt, ridge):
    # Approximate the interval-average Gram matrix by the trapezoidal rule.
    # The weak right-hand side is the change of mean potentials over the interval.
    gram = (basis.gram(left) + basis.gram(right)) / 2
    gram.flat[:: len(gram) + 1] += ridge * np.trace(gram) / len(gram)
    return solve(gram, _moment_change(basis, left, right, dt), assume_a="pos")


def _weak_error(basis, probe, coef, left, right, dt):
    def moments(x):
        field = basis.velocity(x, coef)
        return (probe.factors(x) * (field @ probe.directions.T)).mean(0)

    error = (moments(left) + moments(right)) / 2 - _moment_change(probe, left, right, dt)
    return float(np.sqrt(np.mean(error**2)))


def compare_snapshots(
    times, baseline, calibrated, target, *, fit_draws,
    n_waves=16, ridge=1e-5, seed=123, waves=None, probe_waves=None,
):
    """Compare the three paths for one condition and one target seed.

    The arrays are (times, independent draws, missing genes) in the same
    target coordinates. The first fit_draws rows are reserved for fitting.
    Evaluation rows supply the fixed baseline midpoint and held-out residuals.
    The estimator only uses marginal snapshots and their potential expectations.
    """
    t = np.asarray(times, dtype=float)
    paths = [np.asarray(x, dtype=float) for x in (baseline, calibrated, target)]
    if (
        t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all()
        or t[0] != 0.0 or t[-1] != 1.0 or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("Expected a strictly increasing grid from 0 to 1.")
    shape = paths[0].shape
    if (
        len(shape) != 3 or shape[0] != len(t) or shape[2] < 1
        or any(x.shape != shape or not np.isfinite(x).all() for x in paths)
    ):
        raise ValueError("Expected three finite arrays of shape (time, draw, gene).")
    if not 2 <= fit_draws <= shape[1] - 2 or ridge <= 0 or not np.isfinite(ridge) or n_waves < 0:
        raise ValueError("Need fit and evaluation draws, positive ridge, and nonnegative feature count.")
    dims = shape[2]
    rng = np.random.default_rng(seed)
    waves = _directions(rng, n_waves, dims) if waves is None else np.asarray(waves)
    probes = _directions(rng, max(8, n_waves), dims) if probe_waves is None else np.asarray(probe_waves)
    if any(w.ndim != 2 or w.shape[1] != dims or not np.isfinite(w).all() for w in (waves, probes)):
        raise ValueError("Potential and probe directions must match the missing dimensions.")
    fit = [x[:, :fit_draws] for x in paths]
    test = [x[:, fit_draws:] for x in paths]
    midpoints, occupancy = [], []
    for a, b, y in zip(*test):
        # Both arms use the midpoint of the identity source and target.
        mid, cost_a = _matched_midpoints(a, y)
        _, cost_b = _matched_midpoints(b, y)
        midpoints.append(mid)
        occupancy.append(np.array([cost_a, cost_b]) / dims)
    rows = []
    for k, dt in enumerate(np.diff(t)):
        pool = np.concatenate([fit[j][k:k + 2].reshape(-1, dims) for j in (0, 2)])
        basis = PotentialBasis.from_samples(pool, waves)
        probe = PotentialBasis.from_samples(pool, probes)
        coefficients = [_fit(basis, p[k], p[k + 1], dt, ridge) for p in fit]
        mid = np.concatenate(midpoints[k:k + 2])
        v0, v1, vt = [basis.velocity(mid, w) for w in coefficients]

        def norm2(x):
            return (x * x).sum(1).mean()

        r, correction = vt - v0, v1 - v0
        align = (r * correction).sum(1).mean()
        cost = norm2(correction) / 2
        before, after = norm2(r) / 2, norm2(vt - v1) / 2
        marginal0, marginal1 = (occupancy[k] + occupancy[k + 1]) / 2
        weak = [_weak_error(basis, probe, coef, p[k], p[k + 1], dt) for coef, p in zip(coefficients, test)]
        rows.append(dict(
            start=t[k], end=t[k + 1], path_base=before, path_cal=after,
            path_gain=before - after, alignment=align, movement_cost=cost,
            w2_sq_base_per_gene=marginal0, w2_sq_cal_per_gene=marginal1,
            weak_rms_base=weak[0], weak_rms_cal=weak[1], weak_rms_target=weak[2],
        ))
    summary = {
        key: float(sum((r["end"] - r["start"]) * r[key] for r in rows))
        for key in rows[0] if key not in ("start", "end")
    }
    summary["path_gain_per_gene"] = summary["path_gain"] / dims
    return summary, rows
