"""Common-random-number Monte Carlo oracle for the loading homotopy."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm, qmc

from .model import CoefficientPath

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


@dataclass(frozen=True)
class PathFunctionals:
    baseline_increment: FloatArray
    first_order_increment: FloatArray
    terminal_x: FloatArray
    terminal_y: FloatArray
    terminal_sigma: FloatArray


@dataclass(frozen=True)
class MGFMonteCarloResult:
    phi: ComplexArray
    baseline_mgf_mean: ComplexArray
    baseline_mgf_standard_error: FloatArray
    derivative_mean: ComplexArray
    derivative_standard_error: FloatArray
    log_derivative_mean: ComplexArray
    full_linear_mgf_mean: ComplexArray
    full_linear_mgf_standard_error: FloatArray
    replicate_baseline_mgf: ComplexArray
    replicate_derivative: ComplexArray
    replicate_full_linear_mgf: ComplexArray


def sobol_normals(*, path_count: int, step_count: int, seed: int) -> tuple[FloatArray, FloatArray]:
    if path_count <= 0 or path_count & (path_count - 1):
        raise ValueError("path_count must be a positive power of two.")
    sampler = qmc.Sobol(d=2 * step_count, scramble=True, seed=seed)
    uniforms = sampler.random_base2(int(np.log2(path_count)))
    normals = norm.ppf(np.clip(uniforms, 1.0e-12, 1.0 - 1.0e-12))
    normals = normals.reshape(path_count, 2, step_count)
    return np.ascontiguousarray(normals[:, 0]), np.ascontiguousarray(normals[:, 1])


def _implicit_log_vol_step(
    log_sigma: FloatArray,
    *,
    dt: float,
    dw_rate: FloatArray,
    dw_orthogonal: FloatArray,
    alpha: float,
    beta: float,
    epsilon: float,
    log_annuity_x: float,
    kappa1: float,
    kappa2: float,
    theta: float,
) -> FloatArray:
    variance = beta * beta + epsilon * epsilon
    rhs = log_sigma + beta * dw_rate + epsilon * dw_orthogonal
    constant = -kappa1 + kappa2 * theta - 0.5 * variance
    quadratic = kappa2 - alpha * beta * log_annuity_x
    if quadratic <= 0.0:
        raise FloatingPointError("Annuity-measure log-volatility drift lost monotonicity.")
    candidate = np.clip(log_sigma, -12.0, 12.0)
    candidate = np.clip(
        rhs
        + dt
        * (
            constant
            + kappa1 * theta * np.exp(-candidate)
            - quadratic * np.exp(candidate)
        ),
        -12.0,
        12.0,
    )
    for _ in range(8):
        clipped = np.clip(candidate, -14.0, 14.0)
        exp_value = np.exp(clipped)
        exp_inverse = np.exp(-clipped)
        drift = constant + kappa1 * theta * exp_inverse - quadratic * exp_value
        derivative = 1.0 + dt * (
            kappa1 * theta * exp_inverse + quadratic * exp_value
        )
        candidate -= (candidate - dt * drift - rhs) / derivative
    return candidate


def simulate_path_functionals(
    coefficients: CoefficientPath,
    *,
    normal_rate: FloatArray,
    normal_orthogonal: FloatArray,
    correction_mode: str = "x",
) -> PathFunctionals:
    """Simulate Delta S_0 and its exact derivative with respect to gamma.

    The state process does not depend on gamma under the frozen annuity drift,
    so Delta S_gamma = Delta S_0 + gamma H holds pathwise for the state-linear
    loading.  This makes H an unusually clean transform-derivative oracle.
    """

    z0 = np.asarray(normal_rate, dtype=float)
    z1 = np.asarray(normal_orthogonal, dtype=float)
    if z0.shape != z1.shape or z0.ndim != 2:
        raise ValueError("normal arrays must align as (paths, steps).")
    if z0.shape[1] != coefficients.times.size - 1:
        raise ValueError("Normal step count must align with coefficient grid.")
    if correction_mode not in ("x", "xy"):
        raise ValueError("correction_mode must be 'x' or 'xy'.")

    path_count = z0.shape[0]
    x = np.zeros(path_count)
    y = np.zeros(path_count)
    log_sigma = np.full(path_count, np.log(coefficients.initial_volatility))
    baseline = np.zeros(path_count)
    first_order = np.zeros(path_count)
    lam = coefficients.rate_mean_reversion

    for index in range(z0.shape[1]):
        time = float(coefficients.times[index])
        dt = float(coefficients.times[index + 1] - time)
        root_dt = np.sqrt(dt)
        dw_rate = root_dt * z0[:, index]
        dw_orthogonal = root_dt * z1[:, index]
        sigma = np.exp(np.clip(log_sigma, -14.0, 14.0))

        alpha = float(coefficients.alpha[index])
        beta = float(coefficients.beta[index])
        epsilon = float(coefficients.epsilon[index])
        log_annuity_x = float(coefficients.log_annuity_x[index])
        loading_0 = float(coefficients.loading_0[index])
        loading_x = float(coefficients.loading_x[index])
        loading_y = (
            float(coefficients.loading_y[index]) if correction_mode == "xy" else 0.0
        )
        xi = x - float(coefficients.mean_x[index])
        eta = y - float(coefficients.mean_y[index])
        loading_increment = loading_x * xi + loading_y * eta

        baseline += sigma * loading_0 * dw_rate
        first_order += sigma * loading_increment * dw_rate

        next_log_sigma = _implicit_log_vol_step(
            log_sigma,
            dt=dt,
            dw_rate=dw_rate,
            dw_orthogonal=dw_orthogonal,
            alpha=alpha,
            beta=beta,
            epsilon=epsilon,
            log_annuity_x=log_annuity_x,
            kappa1=coefficients.structural_kappa1,
            kappa2=coefficients.structural_kappa2,
            theta=coefficients.theta,
        )

        rate_volatility = alpha * sigma
        old_x = x
        old_y = y
        x = old_x + (
            old_y - lam * old_x + rate_volatility**2 * log_annuity_x
        ) * dt + rate_volatility * dw_rate
        y = old_y + (rate_volatility**2 - 2.0 * lam * old_y) * dt
        log_sigma = next_log_sigma

    return PathFunctionals(
        baseline_increment=baseline,
        first_order_increment=first_order,
        terminal_x=x,
        terminal_y=y,
        terminal_sigma=np.exp(np.clip(log_sigma, -14.0, 14.0)),
    )


def estimate_mgf_replicates(
    coefficients: CoefficientPath,
    phi: ComplexArray,
    *,
    paths_per_replicate: int = 8192,
    replicates: int = 8,
    seed: int = 20260825,
    correction_mode: str = "x",
) -> MGFMonteCarloResult:
    arguments = np.asarray(phi, dtype=np.complex128).reshape(-1)
    if arguments.size == 0:
        raise ValueError("phi must be non-empty.")
    baseline_values = []
    derivative_values = []
    full_values = []
    for replicate in range(replicates):
        z0, z1 = sobol_normals(
            path_count=paths_per_replicate,
            step_count=coefficients.times.size - 1,
            seed=seed + 7919 * replicate,
        )
        paths = simulate_path_functionals(
            coefficients,
            normal_rate=z0,
            normal_orthogonal=z1,
            correction_mode=correction_mode,
        )
        exponent = -paths.baseline_increment[:, None] * arguments[None, :]
        baseline_weight = np.exp(exponent)
        baseline_values.append(np.mean(baseline_weight, axis=0))
        derivative_values.append(
            np.mean(
                -arguments[None, :]
                * paths.first_order_increment[:, None]
                * baseline_weight,
                axis=0,
            )
        )
        full_values.append(
            np.mean(
                np.exp(
                    -(paths.baseline_increment + paths.first_order_increment)[:, None]
                    * arguments[None, :]
                ),
                axis=0,
            )
        )
    baseline_array = np.asarray(baseline_values)
    derivative_array = np.asarray(derivative_values)
    full_array = np.asarray(full_values)

    def standard_error(values: ComplexArray) -> FloatArray:
        if values.shape[0] <= 1:
            return np.zeros(values.shape[1])
        centered = values - np.mean(values, axis=0)
        # Root mean squared complex deviation divided by sqrt(R).
        variance = np.sum(np.abs(centered) ** 2, axis=0) / (values.shape[0] - 1)
        return np.sqrt(variance / values.shape[0])

    baseline_mean = np.mean(baseline_array, axis=0)
    derivative_mean = np.mean(derivative_array, axis=0)
    return MGFMonteCarloResult(
        phi=arguments,
        baseline_mgf_mean=baseline_mean,
        baseline_mgf_standard_error=standard_error(baseline_array),
        derivative_mean=derivative_mean,
        derivative_standard_error=standard_error(derivative_array),
        log_derivative_mean=derivative_mean / baseline_mean,
        full_linear_mgf_mean=np.mean(full_array, axis=0),
        full_linear_mgf_standard_error=standard_error(full_array),
        replicate_baseline_mgf=baseline_array,
        replicate_derivative=derivative_array,
        replicate_full_linear_mgf=full_array,
    )
