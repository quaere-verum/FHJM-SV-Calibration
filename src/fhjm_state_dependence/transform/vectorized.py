"""Vectorized fixed-grid solver for repeated Fourier-surface evaluation.

This module implements the same scalar E1 and first-variation equations as
``transform.py`` while evolving every Fourier argument together with RK4.  It
is intended for calibration after parity with the transparent adaptive oracle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .model import CoefficientPath

ComplexArray = NDArray[np.complex128]
CorrectionMode = Literal["x", "xy"]


@dataclass(frozen=True)
class VectorizedTransformResult:
    phi: ComplexArray
    baseline_log_mgf: ComplexArray
    first_order_log_correction: ComplexArray
    additive_mgf: ComplexArray
    terminal_baseline_coefficients: ComplexArray
    terminal_p0_coefficients: ComplexArray
    integration_steps: int


def _derivative(polynomial: ComplexArray, order: int = 1) -> ComplexArray:
    result = polynomial
    for _ in range(order):
        if result.shape[1] <= 1:
            return np.zeros((result.shape[0], 1), dtype=np.complex128)
        powers = np.arange(1, result.shape[1], dtype=float)
        result = result[:, 1:] * powers[None, :]
    return result


def _add(*polynomials: ComplexArray) -> ComplexArray:
    size = max(polynomial.shape[1] for polynomial in polynomials)
    result = np.zeros((polynomials[0].shape[0], size), dtype=np.complex128)
    for polynomial in polynomials:
        result[:, : polynomial.shape[1]] += polynomial
    return result


def _scale(polynomial: ComplexArray, scalar: complex | ComplexArray) -> ComplexArray:
    values = np.asarray(scalar, dtype=np.complex128)
    if values.ndim == 0:
        return polynomial * values
    return polynomial * values.reshape(-1, 1)


def _multiply(
    left: ComplexArray,
    right: ComplexArray,
    maximum_degree: int | None = None,
) -> ComplexArray:
    size = left.shape[1] + right.shape[1] - 1
    if maximum_degree is not None:
        size = min(size, maximum_degree + 1)
    result = np.zeros((left.shape[0], size), dtype=np.complex128)
    for left_degree in range(left.shape[1]):
        maximum_right = min(right.shape[1], size - left_degree)
        for right_degree in range(maximum_right):
            result[:, left_degree + right_degree] += (
                left[:, left_degree] * right[:, right_degree]
            )
    return result


def _trim(polynomial: ComplexArray, degree: int) -> ComplexArray:
    result = np.zeros((polynomial.shape[0], degree + 1), dtype=np.complex128)
    width = min(result.shape[1], polynomial.shape[1])
    result[:, :width] = polynomial[:, :width]
    return result


def _rhs(
    tau: float,
    state: tuple[ComplexArray, ComplexArray, ComplexArray, ComplexArray],
    *,
    coefficients: CoefficientPath,
    phi: ComplexArray,
    correction_mode: CorrectionMode,
    polynomial_degree: int,
) -> tuple[ComplexArray, ComplexArray, ComplexArray, ComplexArray]:
    affine, p0, px, py = state
    values = coefficients.at(coefficients.expiry - tau)
    count = phi.size
    theta = coefficients.theta
    sigma2 = np.repeat(
        np.asarray([[theta * theta, 2.0 * theta, 1.0]], dtype=np.complex128),
        count,
        axis=0,
    )
    volatility_drift = np.repeat(
        np.asarray(
            [[values["kappa0"], -values["kappa1"], -values["kappa2"]]],
            dtype=np.complex128,
        ),
        count,
        axis=0,
    )
    psi = _derivative(affine)
    variance = values["beta"] ** 2 + values["epsilon"] ** 2
    baseline_full = _add(
        _multiply(volatility_drift, psi),
        _scale(
            _multiply(
                sigma2,
                _add(
                    np.column_stack(
                        (
                            2.0 * affine[:, 2],
                        )
                    ),
                    _multiply(psi, psi),
                ),
            ),
            0.5 * variance,
        ),
        _scale(
            _multiply(sigma2, psi),
            -phi * values["beta"] * values["loading_0"],
        ),
        _scale(sigma2, 0.5 * phi * phi * values["loading_0"] ** 2),
    )
    chi_v = _add(
        volatility_drift,
        _scale(_multiply(sigma2, psi), variance),
        _scale(
            sigma2,
            -phi * values["beta"] * values["loading_0"],
        ),
    )

    def volatility_operator(polynomial: ComplexArray) -> ComplexArray:
        return _add(
            _scale(
                _multiply(sigma2, _derivative(polynomial, 2)),
                0.5 * variance,
            ),
            _multiply(chi_v, _derivative(polynomial)),
        )

    source_common = _multiply(
        sigma2,
        _add(
            (phi * phi * values["loading_0"]).reshape(-1, 1),
            _scale(psi, -phi * values["beta"]),
        ),
    )
    source_x = _scale(source_common, values["loading_x"])
    loading_y = values["loading_y"] if correction_mode == "xy" else 0.0
    source_y = _scale(source_common, loading_y)
    variance_gap = np.repeat(
        np.asarray(
            [[theta * theta - values["mean_sigma"] ** 2, 2.0 * theta, 1.0]],
            dtype=np.complex128,
        ),
        count,
        axis=0,
    )
    rate_y_drift = _scale(variance_gap, values["alpha"] ** 2)
    rate_x_drift = _scale(rate_y_drift, values["log_annuity_x"])
    chi_x = _add(
        rate_x_drift,
        _scale(_multiply(sigma2, psi), values["alpha"] * values["beta"]),
        _scale(sigma2, -phi * values["alpha"] * values["loading_0"]),
    )
    rhs_x = _add(
        volatility_operator(px),
        _scale(px, -coefficients.rate_mean_reversion),
        source_x,
    )
    rhs_y = _add(
        volatility_operator(py),
        _scale(py, -2.0 * coefficients.rate_mean_reversion),
        px,
        source_y,
    )
    rhs_0 = _add(
        volatility_operator(p0),
        _multiply(chi_x, px),
        _multiply(rate_y_drift, py),
        _scale(
            _multiply(sigma2, _derivative(px)),
            values["alpha"] * values["beta"],
        ),
    )
    return (
        _trim(baseline_full, 2),
        _trim(rhs_0, polynomial_degree),
        _trim(rhs_x, polynomial_degree),
        _trim(rhs_y, polynomial_degree),
    )


def _combine(
    state: tuple[ComplexArray, ComplexArray, ComplexArray, ComplexArray],
    increment: tuple[ComplexArray, ComplexArray, ComplexArray, ComplexArray],
    scale: float,
) -> tuple[ComplexArray, ComplexArray, ComplexArray, ComplexArray]:
    return tuple(value + scale * change for value, change in zip(state, increment))


def solve_transform_grid_rk4(
    coefficients: CoefficientPath,
    phi: ComplexArray,
    *,
    correction_mode: CorrectionMode = "xy",
    polynomial_degree: int = 6,
    steps_per_year: int = 128,
) -> VectorizedTransformResult:
    """Advance all transform arguments together on a deterministic RK4 grid."""

    if correction_mode not in ("x", "xy"):
        raise ValueError("correction_mode must be 'x' or 'xy'")
    if polynomial_degree < 2:
        raise ValueError("polynomial_degree must be at least two")
    if steps_per_year < 4:
        raise ValueError("steps_per_year must be at least four")
    arguments = np.asarray(phi, dtype=np.complex128).reshape(-1)
    if arguments.size == 0 or np.any(~np.isfinite(arguments)):
        raise ValueError("phi must be a non-empty finite vector")
    integration_steps = max(8, int(np.ceil(coefficients.expiry * steps_per_year)))
    step = coefficients.expiry / integration_steps
    width = polynomial_degree + 1
    state = (
        np.zeros((arguments.size, 3), dtype=np.complex128),
        np.zeros((arguments.size, width), dtype=np.complex128),
        np.zeros((arguments.size, width), dtype=np.complex128),
        np.zeros((arguments.size, width), dtype=np.complex128),
    )
    for index in range(integration_steps):
        tau = index * step
        k1 = _rhs(
            tau,
            state,
            coefficients=coefficients,
            phi=arguments,
            correction_mode=correction_mode,
            polynomial_degree=polynomial_degree,
        )
        k2 = _rhs(
            tau + 0.5 * step,
            _combine(state, k1, 0.5 * step),
            coefficients=coefficients,
            phi=arguments,
            correction_mode=correction_mode,
            polynomial_degree=polynomial_degree,
        )
        k3 = _rhs(
            tau + 0.5 * step,
            _combine(state, k2, 0.5 * step),
            coefficients=coefficients,
            phi=arguments,
            correction_mode=correction_mode,
            polynomial_degree=polynomial_degree,
        )
        k4 = _rhs(
            tau + step,
            _combine(state, k3, step),
            coefficients=coefficients,
            phi=arguments,
            correction_mode=correction_mode,
            polynomial_degree=polynomial_degree,
        )
        state = tuple(
            value
            + (step / 6.0)
            * (slope1 + 2.0 * slope2 + 2.0 * slope3 + slope4)
            for value, slope1, slope2, slope3, slope4 in zip(state, k1, k2, k3, k4)
        )
    affine, p0, _, _ = state
    initial_v = coefficients.initial_volatility - coefficients.theta
    powers_affine = initial_v ** np.arange(3)
    powers_correction = initial_v ** np.arange(width)
    baseline = affine @ powers_affine
    correction = p0 @ powers_correction
    baseline_mgf = np.exp(baseline)
    return VectorizedTransformResult(
        phi=arguments.copy(),
        baseline_log_mgf=baseline,
        first_order_log_correction=correction,
        additive_mgf=baseline_mgf * (1.0 + correction),
        terminal_baseline_coefficients=affine.copy(),
        terminal_p0_coefficients=p0.copy(),
        integration_steps=integration_steps,
    )
