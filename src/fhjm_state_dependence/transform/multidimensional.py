"""Transparent multidimensional first-variation transform reference.

This module implements the matrix proposition from the Phase-1 audit without
calling the upstream authors' repository.  It is intentionally a NumPy/SciPy
oracle rather than a production kernel.

For ``Z in R^n``, curve Brownian motion ``W in R^m``, and independent
``B in R^r``, the frozen dynamics are

    dZ = (K Z + r(v)) dt + sigma G dW,
    dv = b_v(v) dt + sigma (beta.T dW + epsilon.T dB),
    dS = sigma (a0 + gamma H Z).T dW.

All deterministic arrays are stored in calendar time and evaluated at
``T - tau`` inside the backward ODE.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from .model import CoefficientPath
from .polynomial import add, derivative, evaluate, multiply, scale, trim

ComplexArray = NDArray[np.complex128]
FloatArray = NDArray[np.float64]


def _interpolate_tensor(times: FloatArray, values: FloatArray, time: float) -> FloatArray:
    """Linearly interpolate a tensor whose leading axis is calendar time."""

    flat = values.reshape(values.shape[0], -1)
    interpolated = np.asarray(
        [np.interp(time, times, flat[:, column]) for column in range(flat.shape[1])],
        dtype=float,
    )
    return interpolated.reshape(values.shape[1:])


@dataclass(frozen=True)
class MultidimensionalCoefficientPath:
    """Calendar-time coefficients for the matrix first-variation system."""

    times: FloatArray
    mean_sigma: FloatArray  # deterministic proxy for E[sigma], not E[sigma**2]
    rate_drift_matrix: FloatArray
    state_drift_polynomial: FloatArray
    rate_diffusion_matrix: FloatArray
    volatility_common_loading: FloatArray
    volatility_orthogonal_loading: FloatArray
    swap_loading: FloatArray
    swap_loading_jacobian: FloatArray
    kappa0: FloatArray
    kappa1: FloatArray
    kappa2: FloatArray
    theta: float
    initial_volatility: float
    initial_state: FloatArray

    def __post_init__(self) -> None:
        times = np.asarray(self.times, dtype=float)
        if times.ndim != 1 or times.size < 2 or times[0] != 0.0:
            raise ValueError("times must be a vector of at least two points starting at zero")
        if np.any(np.diff(times) <= 0.0) or np.any(~np.isfinite(times)):
            raise ValueError("times must be finite and strictly increasing")

        rate_drift = np.asarray(self.rate_drift_matrix, dtype=float)
        if rate_drift.ndim != 3 or rate_drift.shape[0] != times.size:
            raise ValueError("rate_drift_matrix must have shape (time, n, n)")
        state_dimension = rate_drift.shape[1]
        if state_dimension < 1 or rate_drift.shape[2] != state_dimension:
            raise ValueError("rate_drift_matrix must be square with positive state dimension")

        rate_diffusion = np.asarray(self.rate_diffusion_matrix, dtype=float)
        if rate_diffusion.ndim != 3 or rate_diffusion.shape[:2] != (
            times.size,
            state_dimension,
        ):
            raise ValueError("rate_diffusion_matrix must have shape (time, n, m)")
        brownian_dimension = rate_diffusion.shape[2]
        if brownian_dimension < 1:
            raise ValueError("the curve Brownian dimension must be positive")

        common = np.asarray(self.volatility_common_loading, dtype=float)
        orthogonal = np.asarray(self.volatility_orthogonal_loading, dtype=float)
        swap_loading = np.asarray(self.swap_loading, dtype=float)
        jacobian = np.asarray(self.swap_loading_jacobian, dtype=float)
        state_drift = np.asarray(self.state_drift_polynomial, dtype=float)
        if common.shape != (times.size, brownian_dimension):
            raise ValueError("volatility_common_loading must have shape (time, m)")
        if orthogonal.ndim != 2 or orthogonal.shape[0] != times.size:
            raise ValueError("volatility_orthogonal_loading must have shape (time, r)")
        if swap_loading.shape != (times.size, brownian_dimension):
            raise ValueError("swap_loading must have shape (time, m)")
        if jacobian.shape != (times.size, brownian_dimension, state_dimension):
            raise ValueError("swap_loading_jacobian must have shape (time, m, n)")
        if state_drift.shape != (times.size, state_dimension, 3):
            raise ValueError("state_drift_polynomial must have shape (time, n, 3)")

        vectors = {
            "mean_sigma": np.asarray(self.mean_sigma, dtype=float),
            "kappa0": np.asarray(self.kappa0, dtype=float),
            "kappa1": np.asarray(self.kappa1, dtype=float),
            "kappa2": np.asarray(self.kappa2, dtype=float),
        }
        for name, values in vectors.items():
            if values.shape != times.shape:
                raise ValueError(f"{name} must align with times")
        initial_state = np.asarray(self.initial_state, dtype=float)
        if initial_state.shape != (state_dimension,):
            raise ValueError("initial_state must have shape (n,)")
        if not np.isfinite(self.theta) or not np.isfinite(self.initial_volatility):
            raise ValueError("volatility levels must be finite")

        arrays = (
            rate_drift,
            state_drift,
            rate_diffusion,
            common,
            orthogonal,
            swap_loading,
            jacobian,
            initial_state,
            *vectors.values(),
        )
        if any(np.any(~np.isfinite(values)) for values in arrays):
            raise ValueError("all coefficient arrays must be finite")

        object.__setattr__(self, "times", times.copy())
        object.__setattr__(self, "rate_drift_matrix", rate_drift.copy())
        object.__setattr__(self, "state_drift_polynomial", state_drift.copy())
        object.__setattr__(self, "rate_diffusion_matrix", rate_diffusion.copy())
        object.__setattr__(self, "volatility_common_loading", common.copy())
        object.__setattr__(self, "volatility_orthogonal_loading", orthogonal.copy())
        object.__setattr__(self, "swap_loading", swap_loading.copy())
        object.__setattr__(self, "swap_loading_jacobian", jacobian.copy())
        object.__setattr__(self, "initial_state", initial_state.copy())
        for name, values in vectors.items():
            object.__setattr__(self, name, values.copy())

    @property
    def expiry(self) -> float:
        return float(self.times[-1])

    @property
    def state_dimension(self) -> int:
        return int(self.rate_drift_matrix.shape[1])

    @property
    def brownian_dimension(self) -> int:
        return int(self.rate_diffusion_matrix.shape[2])

    def at(self, calendar_time: float) -> dict[str, FloatArray | float]:
        """Interpolate every path at one calendar time."""

        time = float(np.clip(calendar_time, self.times[0], self.times[-1]))
        tensor_names = (
            "rate_drift_matrix",
            "state_drift_polynomial",
            "rate_diffusion_matrix",
            "volatility_common_loading",
            "volatility_orthogonal_loading",
            "swap_loading",
            "swap_loading_jacobian",
        )
        result: dict[str, FloatArray | float] = {
            name: _interpolate_tensor(self.times, getattr(self, name), time)
            for name in tensor_names
        }
        for name in ("mean_sigma", "kappa0", "kappa1", "kappa2"):
            result[name] = float(np.interp(time, self.times, getattr(self, name)))
        return result


@dataclass(frozen=True)
class MultidimensionalTransformSettings:
    polynomial_degree: int = 6
    relative_tolerance: float = 2.0e-9
    absolute_tolerance: float = 2.0e-11
    maximum_step: float | None = None

    def __post_init__(self) -> None:
        if self.polynomial_degree < 2:
            raise ValueError("polynomial_degree must be at least two")
        if self.relative_tolerance <= 0.0 or self.absolute_tolerance <= 0.0:
            raise ValueError("ODE tolerances must be positive")
        if self.maximum_step is not None and self.maximum_step <= 0.0:
            raise ValueError("maximum_step must be positive")


@dataclass(frozen=True)
class MultidimensionalTransformResult:
    phi: complex
    baseline_log_mgf: complex
    first_order_log_correction: complex
    additive_mgf: complex
    exponential_mgf: complex
    terminal_baseline_coefficients: ComplexArray
    terminal_p0_coefficients: ComplexArray
    terminal_state_coefficients: ComplexArray
    function_evaluations: int
    accepted_time_points: int


def from_scalar_coefficient_path(
    coefficients: CoefficientPath, *, include_y_loading: bool = False
) -> MultidimensionalCoefficientPath:
    """Embed the scalar Cheyette coefficient path into the matrix system."""

    count = coefficients.times.size
    rate_drift = np.zeros((count, 2, 2), dtype=float)
    rate_drift[:, 0, 0] = -coefficients.rate_mean_reversion
    rate_drift[:, 0, 1] = 1.0
    rate_drift[:, 1, 1] = -2.0 * coefficients.rate_mean_reversion

    rate_diffusion = np.zeros((count, 2, 1), dtype=float)
    rate_diffusion[:, 0, 0] = coefficients.alpha
    common = coefficients.beta[:, None]
    orthogonal = coefficients.epsilon[:, None]
    swap_loading = coefficients.loading_0[:, None]
    jacobian = np.zeros((count, 1, 2), dtype=float)
    jacobian[:, 0, 0] = coefficients.loading_x
    if include_y_loading:
        jacobian[:, 0, 1] = coefficients.loading_y

    sigma2_gap = np.column_stack(
        (
            coefficients.theta**2 - coefficients.mean_sigma**2,
            np.full(count, 2.0 * coefficients.theta),
            np.ones(count),
        )
    )
    rate_y_drift = coefficients.alpha[:, None] ** 2 * sigma2_gap
    state_drift = np.zeros((count, 2, 3), dtype=float)
    state_drift[:, 0, :] = coefficients.log_annuity_x[:, None] * rate_y_drift
    state_drift[:, 1, :] = rate_y_drift
    return MultidimensionalCoefficientPath(
        times=coefficients.times,
        mean_sigma=coefficients.mean_sigma,
        rate_drift_matrix=rate_drift,
        state_drift_polynomial=state_drift,
        rate_diffusion_matrix=rate_diffusion,
        volatility_common_loading=common,
        volatility_orthogonal_loading=orthogonal,
        swap_loading=swap_loading,
        swap_loading_jacobian=jacobian,
        kappa0=coefficients.kappa0,
        kappa1=coefficients.kappa1,
        kappa2=coefficients.kappa2,
        theta=coefficients.theta,
        initial_volatility=coefficients.initial_volatility,
        initial_state=np.zeros(2, dtype=float),
    )


def _unpack(
    state: ComplexArray, degree: int, state_dimension: int
) -> tuple[ComplexArray, ComplexArray, ComplexArray]:
    width = degree + 1
    affine = state[:3]
    p0 = state[3 : 3 + width]
    state_coefficients = state[3 + width :].reshape(state_dimension, width)
    return affine, p0, state_coefficients


def _baseline_full_rhs(
    *,
    affine: ComplexArray,
    phi: complex,
    theta: float,
    kappa0: float,
    kappa1: float,
    kappa2: float,
    variance: float,
    swap_beta_covariance: float,
    swap_variance: float,
) -> ComplexArray:
    sigma2 = np.asarray([theta * theta, 2.0 * theta, 1.0], dtype=np.complex128)
    drift = np.asarray([kappa0, -kappa1, -kappa2], dtype=np.complex128)
    psi = derivative(affine)
    return add(
        multiply(drift, psi),
        scale(
            multiply(
                sigma2,
                add(np.asarray([2.0 * affine[2]], dtype=np.complex128), multiply(psi, psi)),
            ),
            0.5 * variance,
        ),
        scale(multiply(sigma2, psi), -phi * swap_beta_covariance),
        scale(sigma2, 0.5 * phi * phi * swap_variance),
    )


def _rhs(
    tau: float,
    state: ComplexArray,
    *,
    coefficients: MultidimensionalCoefficientPath,
    phi: complex,
    settings: MultidimensionalTransformSettings,
) -> ComplexArray:
    degree = settings.polynomial_degree
    state_dimension = coefficients.state_dimension
    affine, p0, p = _unpack(state, degree, state_dimension)
    values = coefficients.at(coefficients.expiry - tau)
    rate_drift = np.asarray(values["rate_drift_matrix"], dtype=float)
    state_drift = np.asarray(values["state_drift_polynomial"], dtype=float)
    rate_diffusion = np.asarray(values["rate_diffusion_matrix"], dtype=float)
    beta = np.asarray(values["volatility_common_loading"], dtype=float)
    epsilon = np.asarray(values["volatility_orthogonal_loading"], dtype=float)
    swap_loading = np.asarray(values["swap_loading"], dtype=float)
    loading_jacobian = np.asarray(values["swap_loading_jacobian"], dtype=float)
    variance = float(beta @ beta + epsilon @ epsilon)
    swap_beta_covariance = float(swap_loading @ beta)
    swap_variance = float(swap_loading @ swap_loading)
    sigma2 = np.asarray(
        [coefficients.theta**2, 2.0 * coefficients.theta, 1.0],
        dtype=np.complex128,
    )
    volatility_drift = np.asarray(
        [values["kappa0"], -values["kappa1"], -values["kappa2"]],
        dtype=np.complex128,
    )
    psi = derivative(affine)
    baseline_full = _baseline_full_rhs(
        affine=affine,
        phi=phi,
        theta=coefficients.theta,
        kappa0=float(values["kappa0"]),
        kappa1=float(values["kappa1"]),
        kappa2=float(values["kappa2"]),
        variance=variance,
        swap_beta_covariance=swap_beta_covariance,
        swap_variance=swap_variance,
    )

    chi_v = add(
        volatility_drift,
        scale(multiply(sigma2, psi), variance),
        scale(sigma2, -phi * swap_beta_covariance),
    )

    def volatility_operator(polynomial: ComplexArray) -> ComplexArray:
        return add(
            scale(multiply(sigma2, derivative(polynomial, 2)), 0.5 * variance),
            multiply(chi_v, derivative(polynomial)),
        )

    h_a0 = loading_jacobian.T @ swap_loading
    h_beta = loading_jacobian.T @ beta
    rate_beta = rate_diffusion @ beta
    rate_a0 = rate_diffusion @ swap_loading
    rhs_state: list[ComplexArray] = []
    for index in range(state_dimension):
        source = multiply(
            sigma2,
            add(
                np.asarray([phi * phi * h_a0[index]], dtype=np.complex128),
                scale(psi, -phi * h_beta[index]),
            ),
        )
        drift_coupling = add(
            *(scale(p[other], rate_drift[other, index]) for other in range(state_dimension))
        )
        rhs_state.append(add(volatility_operator(p[index]), drift_coupling, source))

    rhs_zero_terms: list[ComplexArray] = [volatility_operator(p0)]
    for index in range(state_dimension):
        chi_state = add(
            np.asarray(state_drift[index], dtype=np.complex128),
            scale(multiply(sigma2, psi), rate_beta[index]),
            scale(sigma2, -phi * rate_a0[index]),
        )
        rhs_zero_terms.extend(
            (
                multiply(chi_state, p[index]),
                scale(multiply(sigma2, derivative(p[index])), rate_beta[index]),
            )
        )
    rhs_zero = add(*rhs_zero_terms)
    return np.concatenate(
        (
            trim(baseline_full, 2),
            trim(rhs_zero, degree),
            *(trim(value, degree) for value in rhs_state),
        )
    )


def solve_multidimensional_transform(
    coefficients: MultidimensionalCoefficientPath,
    phi: complex,
    *,
    settings: MultidimensionalTransformSettings | None = None,
) -> MultidimensionalTransformResult:
    """Solve the generic matrix E1 baseline and first loading variation."""

    chosen = settings or MultidimensionalTransformSettings()
    argument = complex(phi)
    if not np.isfinite(argument.real) or not np.isfinite(argument.imag):
        raise ValueError("phi must be finite")
    width = chosen.polynomial_degree + 1
    initial = np.zeros(
        3 + width * (1 + coefficients.state_dimension), dtype=np.complex128
    )
    maximum_step = chosen.maximum_step
    if maximum_step is None:
        maximum_step = min(0.125, coefficients.expiry / 8.0)
    solution = solve_ivp(
        lambda tau, state: _rhs(
            tau,
            state,
            coefficients=coefficients,
            phi=argument,
            settings=chosen,
        ),
        (0.0, coefficients.expiry),
        initial,
        rtol=chosen.relative_tolerance,
        atol=chosen.absolute_tolerance,
        max_step=maximum_step,
    )
    if not solution.success:
        raise RuntimeError("Multidimensional transform ODE failed: " + str(solution.message))
    terminal = np.asarray(solution.y[:, -1], dtype=np.complex128)
    affine, p0, p = _unpack(terminal, chosen.polynomial_degree, coefficients.state_dimension)
    initial_v = coefficients.initial_volatility - coefficients.theta
    baseline = evaluate(affine, initial_v)
    correction = evaluate(p0, initial_v) + sum(
        coefficients.initial_state[index] * evaluate(p[index], initial_v)
        for index in range(coefficients.state_dimension)
    )
    baseline_mgf = np.exp(baseline)
    return MultidimensionalTransformResult(
        phi=argument,
        baseline_log_mgf=baseline,
        first_order_log_correction=correction,
        additive_mgf=baseline_mgf * (1.0 + correction),
        exponential_mgf=np.exp(baseline + correction),
        terminal_baseline_coefficients=affine.copy(),
        terminal_p0_coefficients=p0.copy(),
        terminal_state_coefficients=p.copy(),
        function_evaluations=int(solution.nfev),
        accepted_time_points=int(solution.t.size),
    )


def solve_multidimensional_transform_batch(
    coefficients: MultidimensionalCoefficientPath,
    phi: ComplexArray,
    *,
    settings: MultidimensionalTransformSettings | None = None,
) -> tuple[MultidimensionalTransformResult, ...]:
    """Transparent batch wrapper for parity with production grid interfaces."""

    arguments = np.asarray(phi, dtype=np.complex128).reshape(-1)
    return tuple(
        solve_multidimensional_transform(coefficients, value, settings=settings)
        for value in arguments
    )
