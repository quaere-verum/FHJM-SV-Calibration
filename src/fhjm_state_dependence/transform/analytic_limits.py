"""Closed-form Gaussian limits used to audit the transform convention.

The functions in this module deliberately do not call the transform solver.
They provide an independent oracle for the degenerate model

    dX_t = -lambda X_t dt + c(t) dW_t,
    dS_t^gamma = (b(t) + gamma d(t) X_t) dW_t,

with ``X_0 = 0`` and deterministic coefficients.  The transform convention is
``M_gamma(phi) = E[exp(-phi * (S_T^gamma - S_0))]``.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class GaussianLimitResult:
    """Baseline log transform and its first gamma log derivative."""

    baseline_log_mgf: complex
    first_order_log_correction: complex
    cross_variation_integral: float


def mean_reversion_kernel(expiry: float, mean_reversion: float) -> float:
    """Return ``integral_0^T (1-exp(-lambda*t))/lambda dt`` stably.

    Its zero-mean-reversion limit is ``T**2 / 2``.
    """

    maturity = float(expiry)
    rate = float(mean_reversion)
    if not np.isfinite(maturity) or maturity < 0.0:
        raise ValueError("expiry must be finite and non-negative")
    if not np.isfinite(rate):
        raise ValueError("mean_reversion must be finite")
    z = rate * maturity
    if abs(z) < 1.0e-4:
        # T^2 * (1/2 - z/6 + z^2/24 - z^3/120 + z^4/720 + O(z^5)).
        return maturity * maturity * (
            0.5 - z / 6.0 + z * z / 24.0 - z**3 / 120.0 + z**4 / 720.0
        )
    return float((z + np.expm1(-z)) / (rate * rate))


def constant_coefficient_gaussian_limit(
    *,
    phi: complex,
    expiry: float,
    mean_reversion: float,
    baseline_diffusion: float,
    loading_slope_diffusion: float,
    state_diffusion: float,
) -> GaussianLimitResult:
    """Closed-form first-order log transform for constant coefficients.

    ``baseline_diffusion`` is ``b``, ``loading_slope_diffusion`` is ``d``,
    and ``state_diffusion`` is ``c`` in the module-level model.  The result is

    ``d/dgamma log M_gamma(phi)|_0 = -phi**3 d c b**2 K(lambda,T)``.
    """

    transform_argument = complex(phi)
    maturity = float(expiry)
    b = float(baseline_diffusion)
    d = float(loading_slope_diffusion)
    c = float(state_diffusion)
    kernel = mean_reversion_kernel(maturity, mean_reversion)
    cross_integral = d * c * b * b * kernel
    return GaussianLimitResult(
        baseline_log_mgf=0.5 * transform_argument**2 * b * b * maturity,
        first_order_log_correction=-transform_argument**3 * cross_integral,
        cross_variation_integral=float(cross_integral),
    )


def time_dependent_gaussian_limit(
    *,
    phi: complex,
    times: ArrayLike,
    mean_reversion: float,
    baseline_diffusion: ArrayLike,
    loading_slope_diffusion: ArrayLike,
    state_diffusion: ArrayLike,
    relative_tolerance: float = 2.0e-11,
    absolute_tolerance: float = 2.0e-13,
) -> GaussianLimitResult:
    """Independent calendar-time oracle for deterministic coefficient paths.

    Linear interpolation is used, matching :class:`CoefficientPath`.  If
    ``J(t)=integral_0^t exp(-lambda*(t-s)) c(s)b(s) ds``, the cross-variation
    integral is ``I=integral_0^T d(t)b(t)J(t)dt`` and the correction is
    ``-phi**3 I``.  The integration here is forward in *calendar time*; it is
    therefore sensitive to accidentally feeding the transform ODE unreversed
    coefficient arrays.
    """

    grid = np.asarray(times, dtype=float)
    b_values = np.asarray(baseline_diffusion, dtype=float)
    d_values = np.asarray(loading_slope_diffusion, dtype=float)
    c_values = np.asarray(state_diffusion, dtype=float)
    if grid.ndim != 1 or grid.size < 2 or np.any(np.diff(grid) <= 0.0):
        raise ValueError("times must be a strictly increasing one-dimensional grid")
    if grid[0] != 0.0:
        raise ValueError("times must start at zero")
    if any(values.shape != grid.shape for values in (b_values, d_values, c_values)):
        raise ValueError("all coefficient arrays must align with times")
    if any(
        np.any(~np.isfinite(values))
        for values in (grid, b_values, d_values, c_values)
    ):
        raise ValueError("times and coefficients must be finite")
    if not np.isfinite(mean_reversion):
        raise ValueError("mean_reversion must be finite")

    def interpolate(values: FloatArray) -> Callable[[float], float]:
        return lambda time: float(np.interp(time, grid, values))

    b_at = interpolate(b_values)
    d_at = interpolate(d_values)
    c_at = interpolate(c_values)

    def rhs(time: float, state: FloatArray) -> FloatArray:
        b = b_at(time)
        return np.asarray(
            [
                c_at(time) * b - mean_reversion * state[0],
                d_at(time) * b * state[0],
                0.5 * b * b,
            ],
            dtype=float,
        )

    # Restart at every interpolation knot.  Besides improving accuracy, this
    # makes the oracle insensitive to an adaptive integrator stepping across a
    # kink in a piecewise-linear deterministic coefficient.
    terminal = np.zeros(3, dtype=float)
    for left, right in pairwise(grid):
        solution = solve_ivp(
            rhs,
            (float(left), float(right)),
            terminal,
            rtol=relative_tolerance,
            atol=absolute_tolerance,
            max_step=float(right - left) / 4.0,
        )
        if not solution.success:
            raise RuntimeError("Gaussian-limit ODE failed: " + str(solution.message))
        terminal = np.asarray(solution.y[:, -1], dtype=float)
    cross_integral = float(terminal[1])
    transform_argument = complex(phi)
    return GaussianLimitResult(
        baseline_log_mgf=transform_argument**2 * float(terminal[2]),
        first_order_log_correction=-transform_argument**3 * cross_integral,
        cross_variation_integral=cross_integral,
    )


def time_dependent_multidimensional_gaussian_limit(
    *,
    phi: complex,
    times: ArrayLike,
    rate_drift_matrix: ArrayLike,
    rate_diffusion_matrix: ArrayLike,
    swap_loading: ArrayLike,
    swap_loading_jacobian: ArrayLike,
    volatility: ArrayLike,
    relative_tolerance: float = 2.0e-11,
    absolute_tolerance: float = 2.0e-13,
) -> GaussianLimitResult:
    """Matrix Gaussian oracle for ``Z in R^n`` and ``W in R^m``.

    This calculation is forward in calendar time and independent of the E1
    polynomial solver.  Define ``J`` by

    ``J' = K(t) J + sigma(t)^2 G(t) a0(t)``, ``J(0)=0``.

    Then the cross-variation integral is
    ``I=int sigma^2 a0.T H J dt`` and the log-transform correction is
    ``-phi**3 I``.
    """

    grid = np.asarray(times, dtype=float)
    drift = np.asarray(rate_drift_matrix, dtype=float)
    diffusion = np.asarray(rate_diffusion_matrix, dtype=float)
    loading = np.asarray(swap_loading, dtype=float)
    jacobian = np.asarray(swap_loading_jacobian, dtype=float)
    sigma = np.asarray(volatility, dtype=float)
    if grid.ndim != 1 or grid.size < 2 or grid[0] != 0.0 or np.any(np.diff(grid) <= 0.0):
        raise ValueError("times must be strictly increasing and start at zero")
    if drift.ndim != 3 or drift.shape[0] != grid.size or drift.shape[1] != drift.shape[2]:
        raise ValueError("rate_drift_matrix must have shape (time, n, n)")
    state_dimension = drift.shape[1]
    if diffusion.ndim != 3 or diffusion.shape[:2] != (grid.size, state_dimension):
        raise ValueError("rate_diffusion_matrix must have shape (time, n, m)")
    brownian_dimension = diffusion.shape[2]
    if loading.shape != (grid.size, brownian_dimension):
        raise ValueError("swap_loading must have shape (time, m)")
    if jacobian.shape != (grid.size, brownian_dimension, state_dimension):
        raise ValueError("swap_loading_jacobian must have shape (time, m, n)")
    if sigma.shape != grid.shape:
        raise ValueError("volatility must align with times")
    arrays = (grid, drift, diffusion, loading, jacobian, sigma)
    if any(np.any(~np.isfinite(values)) for values in arrays):
        raise ValueError("all paths must be finite")

    def interpolate(values: FloatArray, time: float) -> FloatArray:
        flat = values.reshape(values.shape[0], -1)
        result = np.asarray(
            [np.interp(time, grid, flat[:, index]) for index in range(flat.shape[1])]
        )
        return result.reshape(values.shape[1:])

    def rhs(time: float, state: FloatArray) -> FloatArray:
        k = interpolate(drift, time)
        g = interpolate(diffusion, time)
        a0 = interpolate(loading, time)
        h = interpolate(jacobian, time)
        sigma_value = float(np.interp(time, grid, sigma))
        sigma_squared = sigma_value * sigma_value
        j = state[:state_dimension]
        return np.concatenate(
            (
                k @ j + sigma_squared * (g @ a0),
                np.asarray(
                    [
                        sigma_squared * (a0 @ h @ j),
                        0.5 * sigma_squared * (a0 @ a0),
                    ]
                ),
            )
        )

    terminal = np.zeros(state_dimension + 2, dtype=float)
    for left, right in pairwise(grid):
        solution = solve_ivp(
            rhs,
            (float(left), float(right)),
            terminal,
            rtol=relative_tolerance,
            atol=absolute_tolerance,
            max_step=float(right - left) / 4.0,
        )
        if not solution.success:
            raise RuntimeError("Matrix Gaussian-limit ODE failed: " + str(solution.message))
        terminal = np.asarray(solution.y[:, -1], dtype=float)
    cross_integral = float(terminal[-2])
    transform_argument = complex(phi)
    return GaussianLimitResult(
        baseline_log_mgf=transform_argument**2 * float(terminal[-1]),
        first_order_log_correction=-transform_argument**3 * cross_integral,
        cross_variation_integral=cross_integral,
    )
