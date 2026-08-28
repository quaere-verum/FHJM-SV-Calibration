"""Chebyshev collocation oracle in log volatility.

The solver evolves the exact frozen transform and exact state-linear first
variation in ``ell = log(sigma)``.  Chebyshev--Lobatto values at the two remote
domain boundaries are eliminated with homogeneous Neumann conditions.  Dense
Crank--Nicolson steps are deliberately explicit and readable; this module is a
numerical oracle, not a performance implementation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solve

from .model import CoefficientPath
from .monte_carlo import _implicit_log_vol_step, sobol_normals

ComplexArray = NDArray[np.complex128]
FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class SpectralSettings:
    log_sigma_minimum: float
    log_sigma_maximum: float
    collocation_points: int = 41
    time_steps_per_year: int = 64
    correction_mode: str = "xy"

    def __post_init__(self) -> None:
        if self.log_sigma_minimum >= self.log_sigma_maximum:
            raise ValueError("Invalid log-volatility domain")
        if self.collocation_points < 9:
            raise ValueError("collocation_points must be at least nine")
        if self.time_steps_per_year < 4:
            raise ValueError("time_steps_per_year must be at least four")
        if self.correction_mode not in ("x", "xy"):
            raise ValueError("correction_mode must be 'x' or 'xy'")


@dataclass(frozen=True)
class LogVolDomainEstimate:
    log_sigma_minimum: float
    log_sigma_maximum: float
    empirical_lower_quantile: float
    empirical_upper_quantile: float
    quantile_probability: float
    safety_margin: float
    paths: int
    steps_per_year: int


@dataclass(frozen=True)
class SpectralResult:
    phi: complex
    baseline_mgf: complex
    derivative_mgf: complex
    log_derivative: complex
    log_sigma_grid: FloatArray
    terminal_baseline_grid: ComplexArray
    terminal_derivative_grid: ComplexArray


@dataclass(frozen=True)
class _SpectralOperators:
    grid: FloatArray
    extension: FloatArray
    first_derivative: FloatArray
    second_derivative: FloatArray
    evaluation: FloatArray


def _chebyshev_operators(
    points: int,
    lower: float,
    upper: float,
    evaluation_point: float,
) -> _SpectralOperators:
    degree = points - 1
    indices = np.arange(points)
    nodes = np.cos(np.pi * indices / degree)
    signs = (-1.0) ** indices
    factors = signs.copy()
    factors[0] *= 2.0
    factors[-1] *= 2.0
    differences = nodes[:, None] - nodes[None, :]
    derivative = (factors[:, None] / factors[None, :]) / (
        differences + np.eye(points)
    )
    derivative -= np.diag(np.sum(derivative, axis=1))
    half_width = 0.5 * (upper - lower)
    center = 0.5 * (upper + lower)
    grid = center + half_width * nodes
    first = derivative / half_width
    second = first @ first

    boundary = np.asarray([0, points - 1])
    interior = np.arange(1, points - 1)
    boundary_matrix = first[np.ix_(boundary, boundary)]
    interior_matrix = first[np.ix_(boundary, interior)]
    boundary_extension = -np.linalg.solve(boundary_matrix, interior_matrix)
    extension = np.zeros((points, points - 2))
    extension[interior, :] = np.eye(points - 2)
    extension[boundary, :] = boundary_extension
    first_interior = first[np.ix_(interior, np.arange(points))] @ extension
    second_interior = second[np.ix_(interior, np.arange(points))] @ extension

    barycentric_weights = signs.copy()
    barycentric_weights[[0, -1]] *= 0.5
    distances = evaluation_point - grid
    close = np.flatnonzero(np.isclose(distances, 0.0, atol=2.0e-14, rtol=0.0))
    if close.size:
        evaluation_full = np.zeros(points)
        evaluation_full[close[0]] = 1.0
    else:
        ratios = barycentric_weights / distances
        evaluation_full = ratios / np.sum(ratios)
    return _SpectralOperators(
        grid=grid,
        extension=extension,
        first_derivative=first_interior,
        second_derivative=second_interior,
        evaluation=evaluation_full @ extension,
    )


def estimate_log_vol_domain(
    coefficients: CoefficientPath,
    *,
    paths: int = 8192,
    steps_per_year: int = 96,
    quantile_probability: float = 5.0e-4,
    safety_margin: float = 0.75,
    seed: int = 20260826,
) -> LogVolDomainEstimate:
    """Estimate a domain from pathwise marginal quantiles plus a fixed margin."""

    if not 0.0 < quantile_probability < 0.5:
        raise ValueError("quantile_probability must lie in (0, 0.5)")
    if safety_margin <= 0.0:
        raise ValueError("safety_margin must be positive")
    steps = max(1, round(coefficients.expiry * steps_per_year))
    rate, orthogonal = sobol_normals(path_count=paths, step_count=steps, seed=seed)
    time_step = coefficients.expiry / steps
    log_sigma = np.full(paths, np.log(coefficients.initial_volatility))
    lower_quantile = float(log_sigma[0])
    upper_quantile = float(log_sigma[0])
    for step in range(steps):
        time = step * time_step
        values = coefficients.at(time)
        log_sigma = _implicit_log_vol_step(
            log_sigma,
            dt=time_step,
            dw_rate=np.sqrt(time_step) * rate[:, step],
            dw_orthogonal=np.sqrt(time_step) * orthogonal[:, step],
            alpha=values["alpha"],
            beta=values["beta"],
            epsilon=values["epsilon"],
            log_annuity_x=values["log_annuity_x"],
            kappa1=coefficients.structural_kappa1,
            kappa2=coefficients.structural_kappa2,
            theta=coefficients.theta,
        )
        quantiles = np.quantile(
            log_sigma,
            [quantile_probability, 1.0 - quantile_probability],
        )
        lower_quantile = min(lower_quantile, float(quantiles[0]))
        upper_quantile = max(upper_quantile, float(quantiles[1]))
    return LogVolDomainEstimate(
        log_sigma_minimum=lower_quantile - safety_margin,
        log_sigma_maximum=upper_quantile + safety_margin,
        empirical_lower_quantile=lower_quantile,
        empirical_upper_quantile=upper_quantile,
        quantile_probability=quantile_probability,
        safety_margin=safety_margin,
        paths=paths,
        steps_per_year=steps_per_year,
    )


def _operators_at_time(
    *,
    coefficients: CoefficientPath,
    operators: _SpectralOperators,
    calendar_time: float,
    phi: complex,
    correction_mode: str,
) -> tuple[ComplexArray, ComplexArray, ComplexArray, ComplexArray, ComplexArray]:
    values = coefficients.at(calendar_time)
    interior_sigma = np.exp(operators.grid[1:-1])
    sigma_squared = interior_sigma * interior_sigma
    variance = values["beta"] ** 2 + values["epsilon"] ** 2
    volatility_offset = interior_sigma - coefficients.theta
    volatility_drift = (
        values["kappa0"]
        - values["kappa1"] * volatility_offset
        - values["kappa2"] * volatility_offset * volatility_offset
    )
    log_drift = volatility_drift / interior_sigma - 0.5 * variance
    base_drift = (
        log_drift - phi * values["beta"] * values["loading_0"] * interior_sigma
    )
    potential = 0.5 * phi * phi * values["loading_0"] ** 2 * sigma_squared
    baseline = (
        0.5 * variance * operators.second_derivative
        + np.diag(base_drift) @ operators.first_derivative
        + np.diag(potential)
    ).astype(np.complex128)
    source_common = (
        -phi
        * values["beta"]
        * np.diag(interior_sigma)
        @ operators.first_derivative
        + np.diag(phi * phi * values["loading_0"] * sigma_squared)
    ).astype(np.complex128)
    source_x = values["loading_x"] * source_common
    loading_y = values["loading_y"] if correction_mode == "xy" else 0.0
    source_y = loading_y * source_common
    rate_y_drift = values["alpha"] ** 2 * (
        sigma_squared - values["mean_sigma"] ** 2
    )
    rate_x_drift = values["log_annuity_x"] * rate_y_drift
    coupling_x = (
        np.diag(
            rate_x_drift
            - phi * values["alpha"] * values["loading_0"] * sigma_squared
        )
        + values["alpha"]
        * values["beta"]
        * np.diag(interior_sigma)
        @ operators.first_derivative
    ).astype(np.complex128)
    coupling_y = np.diag(rate_y_drift).astype(np.complex128)
    return baseline, source_x, source_y, coupling_x, coupling_y


def solve_spectral_oracle(
    coefficients: CoefficientPath,
    phi: complex,
    *,
    settings: SpectralSettings,
) -> SpectralResult:
    """Solve one exact frozen transform and first variation spectrally."""

    if not np.isfinite(phi.real) or not np.isfinite(phi.imag):
        raise ValueError("phi must be finite")
    initial_log_sigma = float(np.log(coefficients.initial_volatility))
    if not settings.log_sigma_minimum < initial_log_sigma < settings.log_sigma_maximum:
        raise ValueError("The initial log volatility must lie inside the domain")
    operators = _chebyshev_operators(
        settings.collocation_points,
        settings.log_sigma_minimum,
        settings.log_sigma_maximum,
        initial_log_sigma,
    )
    size = settings.collocation_points - 2
    identity = np.eye(size, dtype=np.complex128)
    baseline_state = np.ones(size, dtype=np.complex128)
    x_state = np.zeros(size, dtype=np.complex128)
    y_state = np.zeros(size, dtype=np.complex128)
    constant_state = np.zeros(size, dtype=np.complex128)
    steps = max(1, round(coefficients.expiry * settings.time_steps_per_year))
    time_step = coefficients.expiry / steps
    half_step = 0.5 * time_step
    for step in range(steps):
        tau_midpoint = (step + 0.5) * time_step
        calendar_time = coefficients.expiry - tau_midpoint
        baseline, source_x, source_y, coupling_x, coupling_y = _operators_at_time(
            coefficients=coefficients,
            operators=operators,
            calendar_time=calendar_time,
            phi=complex(phi),
            correction_mode=settings.correction_mode,
        )
        x_operator = baseline - coefficients.rate_mean_reversion * identity
        y_operator = baseline - 2.0 * coefficients.rate_mean_reversion * identity
        next_baseline = solve(
            identity - half_step * baseline,
            (identity + half_step * baseline) @ baseline_state,
            assume_a="gen",
            check_finite=False,
        )
        next_x = solve(
            identity - half_step * x_operator,
            (identity + half_step * x_operator) @ x_state
            + half_step * source_x @ (baseline_state + next_baseline),
            assume_a="gen",
            check_finite=False,
        )
        next_y = solve(
            identity - half_step * y_operator,
            (identity + half_step * y_operator) @ y_state
            + half_step * source_y @ (baseline_state + next_baseline)
            + half_step * (x_state + next_x),
            assume_a="gen",
            check_finite=False,
        )
        next_constant = solve(
            identity - half_step * baseline,
            (identity + half_step * baseline) @ constant_state
            + half_step * coupling_x @ (x_state + next_x)
            + half_step * coupling_y @ (y_state + next_y),
            assume_a="gen",
            check_finite=False,
        )
        baseline_state = next_baseline
        x_state = next_x
        y_state = next_y
        constant_state = next_constant
    if any(
        np.any(~np.isfinite(state))
        for state in (baseline_state, x_state, y_state, constant_state)
    ):
        raise FloatingPointError("Spectral oracle produced non-finite values")
    baseline_value = complex(operators.evaluation @ baseline_state)
    derivative_value = complex(operators.evaluation @ constant_state)
    return SpectralResult(
        phi=complex(phi),
        baseline_mgf=baseline_value,
        derivative_mgf=derivative_value,
        log_derivative=derivative_value / baseline_value,
        log_sigma_grid=operators.grid.copy(),
        terminal_baseline_grid=operators.extension @ baseline_state,
        terminal_derivative_grid=operators.extension @ constant_state,
    )
