"""Deterministic one-dimensional PDE oracle for the exact first derivative.

The oracle works in ell = log(sigma), where the volatility diffusion is
constant.  It solves the exact frozen-loading transform and the exact gamma
derivative simultaneously.  The only approximation is the finite log-vol grid,
time stepping, and remote reflecting boundaries; all are checked by refinement.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import bmat, csr_matrix, diags, eye
from scipy.sparse.linalg import spsolve

from .model import CoefficientPath


@dataclass(frozen=True)
class PDEOracleSettings:
    log_sigma_minimum: float = -3.5
    log_sigma_maximum: float = 1.7
    spatial_points: int = 241
    time_steps_per_year: int = 48
    correction_mode: str = "x"

    def __post_init__(self) -> None:
        if self.log_sigma_minimum >= self.log_sigma_maximum:
            raise ValueError("Invalid log-volatility domain.")
        if self.spatial_points < 41:
            raise ValueError("spatial_points must be at least 41.")
        if self.time_steps_per_year < 4:
            raise ValueError("time_steps_per_year must be at least four.")
        if self.correction_mode not in ("x", "xy"):
            raise ValueError("correction_mode must be 'x' or 'xy'.")


@dataclass(frozen=True)
class PDEOracleResult:
    phi: complex
    baseline_mgf: complex
    derivative_mgf: complex
    log_derivative: complex
    log_sigma_grid: np.ndarray
    terminal_baseline_grid: np.ndarray
    terminal_derivative_grid: np.ndarray


def _derivative_matrices(points: int, spacing: float) -> tuple[csr_matrix, csr_matrix]:
    """Central interior differences with remote reflecting boundaries."""

    d1 = diags(
        diagonals=[-0.5 * np.ones(points - 1), 0.5 * np.ones(points - 1)],
        offsets=[-1, 1],
        shape=(points, points),
        dtype=float,
        format="lil",
    ) / spacing
    # Neumann boundary condition: first derivative is zero.
    d1[0, :] = 0.0
    d1[-1, :] = 0.0

    d2 = diags(
        diagonals=[
            np.ones(points - 1),
            -2.0 * np.ones(points),
            np.ones(points - 1),
        ],
        offsets=[-1, 0, 1],
        shape=(points, points),
        dtype=float,
        format="lil",
    ) / (spacing * spacing)
    # Reflecting ghost nodes: f_{-1}=f_1 and f_M=f_{M-2}.
    d2[0, :] = 0.0
    d2[0, 0] = -2.0 / (spacing * spacing)
    d2[0, 1] = 2.0 / (spacing * spacing)
    d2[-1, :] = 0.0
    d2[-1, -1] = -2.0 / (spacing * spacing)
    d2[-1, -2] = 2.0 / (spacing * spacing)
    return d1.tocsr(), d2.tocsr()


def _block_generator(
    *,
    coefficients: CoefficientPath,
    calendar_time: float,
    phi: complex,
    log_sigma: np.ndarray,
    d1: csr_matrix,
    d2: csr_matrix,
    correction_mode: str,
) -> csr_matrix:
    values = coefficients.at(calendar_time)
    sigma = np.exp(log_sigma)
    sigma2 = sigma * sigma
    alpha = values["alpha"]
    beta = values["beta"]
    epsilon = values["epsilon"]
    loading_0 = values["loading_0"]
    loading_x = values["loading_x"]
    loading_y = values["loading_y"] if correction_mode == "xy" else 0.0
    log_annuity_x = values["log_annuity_x"]
    mean_sigma = values["mean_sigma"]
    variance = beta * beta + epsilon * epsilon
    v = sigma - coefficients.theta
    volatility_drift = values["kappa0"] - values["kappa1"] * v - values["kappa2"] * v * v
    log_drift = volatility_drift / sigma - 0.5 * variance

    identity = eye(log_sigma.size, dtype=np.complex128, format="csr")
    base_drift = log_drift - phi * beta * loading_0 * sigma
    potential = 0.5 * phi * phi * loading_0 * loading_0 * sigma2
    operator = (
        0.5 * variance * d2.astype(np.complex128)
        + diags(base_drift.astype(np.complex128)) @ d1.astype(np.complex128)
        + diags(potential.astype(np.complex128))
    ).tocsr()

    source_common = (
        -phi * beta * diags(sigma.astype(np.complex128)) @ d1.astype(np.complex128)
        + diags((phi * phi * loading_0 * sigma2).astype(np.complex128))
    )
    source_x = loading_x * source_common
    source_y = loading_y * source_common

    r_y = alpha * alpha * (sigma2 - mean_sigma * mean_sigma)
    r_x = log_annuity_x * r_y
    coupling_x = (
        diags((r_x - phi * alpha * loading_0 * sigma2).astype(np.complex128))
        + alpha * beta * diags(sigma.astype(np.complex128)) @ d1.astype(np.complex128)
    ).tocsr()
    coupling_y = diags(r_y.astype(np.complex128)).tocsr()
    zero = csr_matrix(operator.shape, dtype=np.complex128)
    lam = coefficients.rate_mean_reversion

    # State order: f0, gx, gy, g0.  f1 = g0 + gx*xi + gy*eta.
    return bmat(
        [
            [operator, zero, zero, zero],
            [source_x, operator - lam * identity, zero, zero],
            [source_y, identity, operator - 2.0 * lam * identity, zero],
            [zero, coupling_x, coupling_y, operator],
        ],
        format="csr",
        dtype=np.complex128,
    )


def solve_pde_oracle(
    coefficients: CoefficientPath,
    phi: complex,
    *,
    settings: PDEOracleSettings | None = None,
) -> PDEOracleResult:
    chosen = settings or PDEOracleSettings()
    grid = np.linspace(
        chosen.log_sigma_minimum,
        chosen.log_sigma_maximum,
        chosen.spatial_points,
    )
    spacing = float(grid[1] - grid[0])
    d1, d2 = _derivative_matrices(chosen.spatial_points, spacing)
    steps = max(1, round(coefficients.expiry * chosen.time_steps_per_year))
    dt = coefficients.expiry / steps
    size = chosen.spatial_points
    state = np.zeros(4 * size, dtype=np.complex128)
    state[:size] = 1.0
    identity = eye(4 * size, dtype=np.complex128, format="csr")

    # Crank--Nicolson at calendar-time midpoints.
    for step in range(steps):
        tau_mid = (step + 0.5) * dt
        calendar_time = coefficients.expiry - tau_mid
        generator = _block_generator(
            coefficients=coefficients,
            calendar_time=calendar_time,
            phi=complex(phi),
            log_sigma=grid,
            d1=d1,
            d2=d2,
            correction_mode=chosen.correction_mode,
        )
        left = identity - 0.5 * dt * generator
        right = (identity + 0.5 * dt * generator) @ state
        state = spsolve(left, right)
        if np.any(~np.isfinite(state.real)) or np.any(~np.isfinite(state.imag)):
            raise FloatingPointError("PDE oracle produced non-finite values.")

    initial_log_sigma = float(np.log(coefficients.initial_volatility))
    baseline_grid = state[:size]
    derivative_grid = state[3 * size :]
    baseline = complex(
        np.interp(initial_log_sigma, grid, baseline_grid.real)
        + 1j * np.interp(initial_log_sigma, grid, baseline_grid.imag)
    )
    derivative = complex(
        np.interp(initial_log_sigma, grid, derivative_grid.real)
        + 1j * np.interp(initial_log_sigma, grid, derivative_grid.imag)
    )
    return PDEOracleResult(
        phi=complex(phi),
        baseline_mgf=baseline,
        derivative_mgf=derivative,
        log_derivative=derivative / baseline,
        log_sigma_grid=grid,
        terminal_baseline_grid=baseline_grid,
        terminal_derivative_grid=derivative_grid,
    )
