"""Transparent batched finite-difference oracle for the frozen transform.

The scalar oracle in :mod:`fhjm_state_dependence.transform.pde_oracle` evolves the baseline and
three first-variation fields in one sparse block system.  Price-level studies
need the baseline at many Fourier arguments, so this module solves the same
baseline equation with a vectorized tridiagonal Crank--Nicolson scheme.  It is
an accuracy-oriented oracle, not a production optimization path.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .model import CoefficientPath

ComplexArray = NDArray[np.complex128]


@dataclass(frozen=True)
class BatchedPDESettings:
    log_sigma_minimum: float = -3.5
    log_sigma_maximum: float = 1.7
    spatial_points: int = 241
    time_steps_per_year: int = 48
    correction_mode: str = "x"

    def __post_init__(self) -> None:
        if self.log_sigma_minimum >= self.log_sigma_maximum:
            raise ValueError("Invalid log-volatility domain")
        if self.spatial_points < 41:
            raise ValueError("spatial_points must be at least 41")
        if self.time_steps_per_year < 4:
            raise ValueError("time_steps_per_year must be at least four")
        if self.correction_mode not in ("x", "xy"):
            raise ValueError("correction_mode must be 'x' or 'xy'")


@dataclass(frozen=True)
class BatchedPDEResult:
    phi: ComplexArray
    baseline_mgf: ComplexArray
    log_sigma_grid: NDArray[np.float64]
    terminal_baseline_grid: ComplexArray


@dataclass(frozen=True)
class BatchedFirstVariationPDEResult:
    """Baseline and exact first variation for a vector of transform arguments."""

    phi: ComplexArray
    baseline_mgf: ComplexArray
    derivative_mgf: ComplexArray
    log_derivative: ComplexArray
    log_sigma_grid: NDArray[np.float64]
    terminal_baseline_grid: ComplexArray
    terminal_derivative_grid: ComplexArray


def _apply_tridiagonal_batch(
    lower: ComplexArray,
    diagonal: ComplexArray,
    upper: ComplexArray,
    state: ComplexArray,
) -> ComplexArray:
    """Apply independent tridiagonal matrices along the last axis."""

    result = diagonal * state
    result[:, 1:] += lower[:, 1:] * state[:, :-1]
    result[:, :-1] += upper[:, :-1] * state[:, 1:]
    return result


def _solve_tridiagonal_batch(
    lower: ComplexArray,
    diagonal: ComplexArray,
    upper: ComplexArray,
    right_hand_side: ComplexArray,
) -> ComplexArray:
    """Solve independent complex tridiagonal systems along the last axis."""

    a = np.asarray(lower, dtype=np.complex128)
    b = np.asarray(diagonal, dtype=np.complex128).copy()
    c = np.asarray(upper, dtype=np.complex128)
    result = np.asarray(right_hand_side, dtype=np.complex128).copy()
    if not (a.shape == b.shape == c.shape == result.shape) or a.ndim != 2:
        raise ValueError("All tridiagonal arrays must align as (arguments, points)")
    for point in range(1, b.shape[1]):
        if np.any(np.abs(b[:, point - 1]) < 1.0e-14):
            raise FloatingPointError("Near-zero tridiagonal pivot")
        multiplier = a[:, point] / b[:, point - 1]
        b[:, point] -= multiplier * c[:, point - 1]
        result[:, point] -= multiplier * result[:, point - 1]
    if np.any(np.abs(b[:, -1]) < 1.0e-14):
        raise FloatingPointError("Near-zero final tridiagonal pivot")
    result[:, -1] /= b[:, -1]
    for point in range(b.shape[1] - 2, -1, -1):
        result[:, point] = (
            result[:, point] - c[:, point] * result[:, point + 1]
        ) / b[:, point]
    return result


def solve_baseline_pde_batch(
    coefficients: CoefficientPath,
    phi: ComplexArray,
    *,
    settings: BatchedPDESettings | None = None,
) -> BatchedPDEResult:
    """Solve the exact frozen-loading transform in ``ell = log(sigma)``.

    Remote reflecting boundaries are imposed exactly as in ``pde_oracle.py``.
    Crank--Nicolson coefficients are evaluated at reversed calendar-time
    midpoints, preserving ``t = T - tau``.
    """

    chosen = settings or BatchedPDESettings()
    arguments = np.asarray(phi, dtype=np.complex128).reshape(-1)
    if arguments.size == 0 or np.any(~np.isfinite(arguments)):
        raise ValueError("phi must be a non-empty finite vector")
    grid = np.linspace(
        chosen.log_sigma_minimum,
        chosen.log_sigma_maximum,
        chosen.spatial_points,
    )
    spacing = float(grid[1] - grid[0])
    inverse_spacing = 1.0 / spacing
    inverse_spacing_squared = inverse_spacing * inverse_spacing
    sigma = np.exp(grid)
    sigma_squared = sigma * sigma
    steps = max(1, round(coefficients.expiry * chosen.time_steps_per_year))
    time_step = coefficients.expiry / steps
    state = np.ones((arguments.size, grid.size), dtype=np.complex128)

    for step in range(steps):
        tau_midpoint = (step + 0.5) * time_step
        calendar_time = coefficients.expiry - tau_midpoint
        values = coefficients.at(calendar_time)
        variance = values["beta"] ** 2 + values["epsilon"] ** 2
        volatility_offset = sigma - coefficients.theta
        volatility_drift = (
            values["kappa0"]
            - values["kappa1"] * volatility_offset
            - values["kappa2"] * volatility_offset * volatility_offset
        )
        log_drift = volatility_drift / sigma - 0.5 * variance
        drift = (
            log_drift[None, :]
            - arguments[:, None]
            * values["beta"]
            * values["loading_0"]
            * sigma[None, :]
        )
        potential = (
            0.5
            * arguments[:, None]
            * arguments[:, None]
            * values["loading_0"] ** 2
            * sigma_squared[None, :]
        )
        diffusion = 0.5 * variance
        lower_generator = np.zeros_like(state)
        diagonal_generator = (
            -2.0 * diffusion * inverse_spacing_squared + potential
        )
        upper_generator = np.zeros_like(state)
        lower_generator[:, 1:-1] = (
            diffusion * inverse_spacing_squared
            - 0.5 * drift[:, 1:-1] * inverse_spacing
        )
        upper_generator[:, 1:-1] = (
            diffusion * inverse_spacing_squared
            + 0.5 * drift[:, 1:-1] * inverse_spacing
        )
        # Reflecting ghost nodes: f[-1] = f[1], f[M] = f[M-2].
        diagonal_generator[:, 0] = (
            -2.0 * diffusion * inverse_spacing_squared + potential[:, 0]
        )
        upper_generator[:, 0] = 2.0 * diffusion * inverse_spacing_squared
        diagonal_generator[:, -1] = (
            -2.0 * diffusion * inverse_spacing_squared + potential[:, -1]
        )
        lower_generator[:, -1] = 2.0 * diffusion * inverse_spacing_squared

        half_step = 0.5 * time_step
        right_hand_side = (1.0 + half_step * diagonal_generator) * state
        right_hand_side[:, 1:] += half_step * lower_generator[:, 1:] * state[:, :-1]
        right_hand_side[:, :-1] += half_step * upper_generator[:, :-1] * state[:, 1:]
        state = _solve_tridiagonal_batch(
            -half_step * lower_generator,
            1.0 - half_step * diagonal_generator,
            -half_step * upper_generator,
            right_hand_side,
        )
        if np.any(~np.isfinite(state)):
            raise FloatingPointError("Batched PDE produced non-finite values")

    initial_log_sigma = float(np.log(coefficients.initial_volatility))
    index = int(np.searchsorted(grid, initial_log_sigma))
    index = min(max(index, 1), grid.size - 1)
    weight = (initial_log_sigma - grid[index - 1]) / (grid[index] - grid[index - 1])
    baseline = (1.0 - weight) * state[:, index - 1] + weight * state[:, index]
    return BatchedPDEResult(
        phi=arguments.copy(),
        baseline_mgf=baseline,
        log_sigma_grid=grid,
        terminal_baseline_grid=state,
    )


def solve_first_variation_pde_batch(
    coefficients: CoefficientPath,
    phi: ComplexArray,
    *,
    settings: BatchedPDESettings | None = None,
) -> BatchedFirstVariationPDEResult:
    """Solve the frozen transform and its exact first variation in a batch.

    The four fields have the triangular order ``f0, gx, gy, g0``.  Each
    Crank--Nicolson step therefore consists of four ordinary tridiagonal
    solves.  This is algebraically identical to the scalar sparse block solve
    in :func:`fhjm_state_dependence.transform.pde_oracle.solve_pde_oracle`.
    """

    chosen = settings or BatchedPDESettings()
    arguments = np.asarray(phi, dtype=np.complex128).reshape(-1)
    if arguments.size == 0 or np.any(~np.isfinite(arguments)):
        raise ValueError("phi must be a non-empty finite vector")
    grid = np.linspace(
        chosen.log_sigma_minimum,
        chosen.log_sigma_maximum,
        chosen.spatial_points,
    )
    spacing = float(grid[1] - grid[0])
    inverse_spacing = 1.0 / spacing
    inverse_spacing_squared = inverse_spacing * inverse_spacing
    sigma = np.exp(grid)
    sigma_squared = sigma * sigma
    steps = max(1, round(coefficients.expiry * chosen.time_steps_per_year))
    time_step = coefficients.expiry / steps
    shape = (arguments.size, grid.size)
    baseline_state = np.ones(shape, dtype=np.complex128)
    gx_state = np.zeros(shape, dtype=np.complex128)
    gy_state = np.zeros(shape, dtype=np.complex128)
    derivative_state = np.zeros(shape, dtype=np.complex128)

    for step in range(steps):
        tau_midpoint = (step + 0.5) * time_step
        calendar_time = coefficients.expiry - tau_midpoint
        values = coefficients.at(calendar_time)
        alpha = values["alpha"]
        beta = values["beta"]
        variance = beta * beta + values["epsilon"] ** 2
        loading_0 = values["loading_0"]
        loading_x = values["loading_x"]
        loading_y = values["loading_y"] if chosen.correction_mode == "xy" else 0.0
        volatility_offset = sigma - coefficients.theta
        volatility_drift = (
            values["kappa0"]
            - values["kappa1"] * volatility_offset
            - values["kappa2"] * volatility_offset * volatility_offset
        )
        log_drift = volatility_drift / sigma - 0.5 * variance
        drift = (
            log_drift[None, :]
            - arguments[:, None] * beta * loading_0 * sigma[None, :]
        )
        potential = (
            0.5
            * arguments[:, None]
            * arguments[:, None]
            * loading_0
            * loading_0
            * sigma_squared[None, :]
        )
        diffusion = 0.5 * variance
        operator_lower = np.zeros(shape, dtype=np.complex128)
        operator_diagonal = (
            -2.0 * diffusion * inverse_spacing_squared + potential
        )
        operator_upper = np.zeros(shape, dtype=np.complex128)
        operator_lower[:, 1:-1] = (
            diffusion * inverse_spacing_squared
            - 0.5 * drift[:, 1:-1] * inverse_spacing
        )
        operator_upper[:, 1:-1] = (
            diffusion * inverse_spacing_squared
            + 0.5 * drift[:, 1:-1] * inverse_spacing
        )
        operator_diagonal[:, 0] = (
            -2.0 * diffusion * inverse_spacing_squared + potential[:, 0]
        )
        operator_upper[:, 0] = 2.0 * diffusion * inverse_spacing_squared
        operator_diagonal[:, -1] = (
            -2.0 * diffusion * inverse_spacing_squared + potential[:, -1]
        )
        operator_lower[:, -1] = 2.0 * diffusion * inverse_spacing_squared

        source_lower = np.zeros(shape, dtype=np.complex128)
        source_diagonal = (
            arguments[:, None]
            * arguments[:, None]
            * loading_0
            * sigma_squared[None, :]
        )
        source_upper = np.zeros(shape, dtype=np.complex128)
        source_derivative = (
            -arguments[:, None] * beta * sigma[None, :] * 0.5 * inverse_spacing
        )
        source_lower[:, 1:-1] = -source_derivative[:, 1:-1]
        source_upper[:, 1:-1] = source_derivative[:, 1:-1]

        r_y = alpha * alpha * (sigma_squared - values["mean_sigma"] ** 2)
        r_x = values["log_annuity_x"] * r_y
        coupling_x_lower = np.zeros(shape, dtype=np.complex128)
        coupling_x_diagonal = np.broadcast_to(
            r_x[None, :]
            - arguments[:, None] * alpha * loading_0 * sigma_squared[None, :],
            shape,
        ).copy()
        coupling_x_upper = np.zeros(shape, dtype=np.complex128)
        coupling_derivative = alpha * beta * sigma * 0.5 * inverse_spacing
        coupling_x_lower[:, 1:-1] = -coupling_derivative[None, 1:-1]
        coupling_x_upper[:, 1:-1] = coupling_derivative[None, 1:-1]
        coupling_y_diagonal = np.broadcast_to(r_y[None, :], shape)

        half_step = 0.5 * time_step
        old_baseline = baseline_state
        baseline_right = old_baseline + half_step * _apply_tridiagonal_batch(
            operator_lower,
            operator_diagonal,
            operator_upper,
            old_baseline,
        )
        baseline_state = _solve_tridiagonal_batch(
            -half_step * operator_lower,
            1.0 - half_step * operator_diagonal,
            -half_step * operator_upper,
            baseline_right,
        )

        old_gx = gx_state
        gx_diagonal = operator_diagonal - coefficients.rate_mean_reversion
        gx_right = old_gx + half_step * _apply_tridiagonal_batch(
            operator_lower,
            gx_diagonal,
            operator_upper,
            old_gx,
        )
        gx_right += half_step * loading_x * _apply_tridiagonal_batch(
            source_lower,
            source_diagonal,
            source_upper,
            old_baseline + baseline_state,
        )
        gx_state = _solve_tridiagonal_batch(
            -half_step * operator_lower,
            1.0 - half_step * gx_diagonal,
            -half_step * operator_upper,
            gx_right,
        )

        old_gy = gy_state
        gy_diagonal = operator_diagonal - 2.0 * coefficients.rate_mean_reversion
        gy_right = old_gy + half_step * _apply_tridiagonal_batch(
            operator_lower,
            gy_diagonal,
            operator_upper,
            old_gy,
        )
        gy_right += half_step * loading_y * _apply_tridiagonal_batch(
            source_lower,
            source_diagonal,
            source_upper,
            old_baseline + baseline_state,
        )
        gy_right += half_step * (old_gx + gx_state)
        gy_state = _solve_tridiagonal_batch(
            -half_step * operator_lower,
            1.0 - half_step * gy_diagonal,
            -half_step * operator_upper,
            gy_right,
        )

        old_derivative = derivative_state
        derivative_right = old_derivative + half_step * _apply_tridiagonal_batch(
            operator_lower,
            operator_diagonal,
            operator_upper,
            old_derivative,
        )
        derivative_right += half_step * _apply_tridiagonal_batch(
            coupling_x_lower,
            coupling_x_diagonal,
            coupling_x_upper,
            old_gx + gx_state,
        )
        derivative_right += half_step * coupling_y_diagonal * (old_gy + gy_state)
        derivative_state = _solve_tridiagonal_batch(
            -half_step * operator_lower,
            1.0 - half_step * operator_diagonal,
            -half_step * operator_upper,
            derivative_right,
        )
        fields = (baseline_state, gx_state, gy_state, derivative_state)
        if any(np.any(~np.isfinite(field)) for field in fields):
            raise FloatingPointError("Batched PDE produced non-finite values")

    initial_log_sigma = float(np.log(coefficients.initial_volatility))
    index = int(np.searchsorted(grid, initial_log_sigma))
    index = min(max(index, 1), grid.size - 1)
    weight = (initial_log_sigma - grid[index - 1]) / (grid[index] - grid[index - 1])

    def interpolate(field: ComplexArray) -> ComplexArray:
        return (1.0 - weight) * field[:, index - 1] + weight * field[:, index]

    baseline = interpolate(baseline_state)
    derivative = interpolate(derivative_state)
    return BatchedFirstVariationPDEResult(
        phi=arguments.copy(),
        baseline_mgf=baseline,
        derivative_mgf=derivative,
        log_derivative=derivative / baseline,
        log_sigma_grid=grid,
        terminal_baseline_grid=baseline_state,
        terminal_derivative_grid=derivative_state,
    )
