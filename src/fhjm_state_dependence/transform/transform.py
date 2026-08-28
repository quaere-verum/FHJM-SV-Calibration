"""First-order state-loading transform around the lognormal E1 baseline.

The transform convention is

    M(phi) = E[exp(-phi * (S_T - S_t))].

At gamma=0 the swap loading is deterministic.  The published E1 baseline uses
log M = A0 + A1 v + A2 v^2, v = sigma - theta.  We differentiate the log-PDE
with respect to the homotopy

    a_gamma = a0 + gamma * (a_x xi + a_y eta)

and represent the first derivative as

    P = p0(v) + p_x(v) xi + p_y(v) eta.

The p-functions are projected onto ascending monomials through a configurable
degree.  No Numba or repository imports are used.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from .model import CoefficientPath
from .polynomial import add, derivative, evaluate, multiply, scale, tail_norm, trim

ComplexArray = NDArray[np.complex128]
CorrectionMode = Literal["x", "xy"]


@dataclass(frozen=True)
class TransformSettings:
    polynomial_degree: int = 6
    correction_mode: CorrectionMode = "x"
    relative_tolerance: float = 2.0e-9
    absolute_tolerance: float = 2.0e-11
    maximum_step: float | None = None
    diagnostic_time_points: int = 81
    collect_diagnostics: bool = True

    def __post_init__(self) -> None:
        if self.polynomial_degree < 2:
            raise ValueError("The correction degree must be at least two.")
        if self.correction_mode not in ("x", "xy"):
            raise ValueError("correction_mode must be 'x' or 'xy'.")
        if self.relative_tolerance <= 0.0 or self.absolute_tolerance <= 0.0:
            raise ValueError("ODE tolerances must be positive.")
        if self.maximum_step is not None and self.maximum_step <= 0.0:
            raise ValueError("maximum_step must be positive.")
        if self.diagnostic_time_points < 3:
            raise ValueError("diagnostic_time_points must be at least three.")
        if not isinstance(self.collect_diagnostics, bool):
            raise TypeError("collect_diagnostics must be boolean.")


@dataclass(frozen=True)
class TransformDiagnostics:
    function_evaluations: int
    accepted_time_points: int
    baseline_discarded_coefficient_norm: float
    correction_discarded_coefficient_norm: float
    correction_discarded_value_ratio: float
    maximum_absolute_state: float


@dataclass(frozen=True)
class TransformResult:
    phi: complex
    baseline_log_mgf: complex
    first_order_log_correction: complex
    additive_mgf: complex
    exponential_mgf: complex
    terminal_baseline_coefficients: ComplexArray
    terminal_p0_coefficients: ComplexArray
    terminal_px_coefficients: ComplexArray
    terminal_py_coefficients: ComplexArray
    diagnostics: TransformDiagnostics


def _baseline_full_rhs(
    *,
    affine: ComplexArray,
    phi: complex,
    theta: float,
    loading_0: float,
    kappa0: float,
    kappa1: float,
    kappa2: float,
    beta: float,
    epsilon: float,
) -> ComplexArray:
    """Return all v^0,...,v^4 coefficients of the E1 log-PDE RHS."""

    sigma2 = np.asarray([theta * theta, 2.0 * theta, 1.0], dtype=np.complex128)
    drift = np.asarray([kappa0, -kappa1, -kappa2], dtype=np.complex128)
    psi = derivative(affine)
    psi2 = multiply(psi, psi)
    variance = beta * beta + epsilon * epsilon
    terms = [
        multiply(drift, psi),
        scale(multiply(sigma2, add(np.asarray([2.0 * affine[2]]), psi2)), 0.5 * variance),
        scale(multiply(sigma2, psi), -phi * beta * loading_0),
        scale(sigma2, 0.5 * phi * phi * loading_0 * loading_0),
    ]
    return add(*terms)


def published_e1_rhs_closed_form(
    affine: ComplexArray,
    *,
    phi: complex,
    theta: float,
    loading_0: float,
    kappa0: float,
    kappa1: float,
    kappa2: float,
    beta: float,
    epsilon: float,
) -> ComplexArray:
    """The published three-equation E1 RHS, retained as an independent check."""

    first = affine[1]
    second = affine[2]
    q = theta
    q2 = q * q
    variance = beta * beta + epsilon * epsilon
    q_variance = q * variance
    q2_variance = q2 * variance
    loading_beta_phi = loading_0 * beta * phi
    loading_squared_phi2 = loading_0 * loading_0 * phi * phi
    return np.asarray(
        [
            0.5 * q2_variance * first * first
            + (kappa0 - q2 * loading_beta_phi) * first
            + q2_variance * second
            + 0.5 * q2 * loading_squared_phi2,
            q_variance * first * first
            + 2.0 * q2_variance * first * second
            + (-kappa1 - 2.0 * q * loading_beta_phi) * first
            + 2.0 * (kappa0 + q_variance - q2 * loading_beta_phi) * second
            + q * loading_squared_phi2,
            0.5 * variance * first * first
            + 4.0 * q_variance * first * second
            + 2.0 * q2_variance * second * second
            + (-kappa2 - loading_beta_phi) * first
            + (variance - 2.0 * kappa1 - 4.0 * q * loading_beta_phi) * second
            + 0.5 * loading_squared_phi2,
        ],
        dtype=np.complex128,
    )


def _correction_full_rhs(
    *,
    affine: ComplexArray,
    p0: ComplexArray,
    px: ComplexArray,
    py: ComplexArray,
    phi: complex,
    path_values: dict[str, float],
    rate_mean_reversion: float,
    theta: float,
    correction_mode: CorrectionMode,
) -> tuple[ComplexArray, ComplexArray, ComplexArray]:
    """Return untruncated p0, px, py polynomial RHS values."""

    alpha = path_values["alpha"]
    beta = path_values["beta"]
    epsilon = path_values["epsilon"]
    mean_sigma = path_values["mean_sigma"]
    log_annuity_x = path_values["log_annuity_x"]
    loading_0 = path_values["loading_0"]
    loading_x = path_values["loading_x"]
    loading_y = path_values["loading_y"] if correction_mode == "xy" else 0.0
    kappa0 = path_values["kappa0"]
    kappa1 = path_values["kappa1"]
    kappa2 = path_values["kappa2"]

    sigma2 = np.asarray([theta * theta, 2.0 * theta, 1.0], dtype=np.complex128)
    volatility_drift = np.asarray([kappa0, -kappa1, -kappa2], dtype=np.complex128)
    psi = derivative(affine)
    variance = beta * beta + epsilon * epsilon

    chi_v = add(
        volatility_drift,
        scale(multiply(sigma2, psi), variance),
        scale(sigma2, -phi * beta * loading_0),
    )

    def volatility_operator(polynomial: ComplexArray) -> ComplexArray:
        return add(
            scale(multiply(sigma2, derivative(polynomial, 2)), 0.5 * variance),
            multiply(chi_v, derivative(polynomial)),
        )

    source_common = multiply(
        sigma2,
        add(
            np.asarray([phi * phi * loading_0], dtype=np.complex128),
            scale(psi, -phi * beta),
        ),
    )
    source_x = scale(source_common, loading_x)
    source_y = scale(source_common, loading_y)

    rate_variance_gap = np.asarray(
        [theta * theta - mean_sigma * mean_sigma, 2.0 * theta, 1.0],
        dtype=np.complex128,
    )
    r_y = scale(rate_variance_gap, alpha * alpha)
    r_x = scale(r_y, log_annuity_x)
    chi_x = add(
        r_x,
        scale(multiply(sigma2, psi), alpha * beta),
        scale(sigma2, -phi * alpha * loading_0),
    )

    rhs_x = add(volatility_operator(px), scale(px, -rate_mean_reversion), source_x)
    rhs_y = add(
        volatility_operator(py),
        scale(py, -2.0 * rate_mean_reversion),
        px,
        source_y,
    )
    rhs_0 = add(
        volatility_operator(p0),
        multiply(chi_x, px),
        multiply(r_y, py),
        scale(multiply(sigma2, derivative(px)), alpha * beta),
    )
    return rhs_0, rhs_x, rhs_y


def _unpack(state: ComplexArray, degree: int) -> tuple[ComplexArray, ComplexArray, ComplexArray, ComplexArray]:
    width = degree + 1
    affine = state[:3]
    p0 = state[3 : 3 + width]
    px = state[3 + width : 3 + 2 * width]
    py = state[3 + 2 * width : 3 + 3 * width]
    return affine, p0, px, py


def _rhs(
    tau: float,
    state: ComplexArray,
    *,
    coefficients: CoefficientPath,
    phi: complex,
    settings: TransformSettings,
) -> ComplexArray:
    degree = settings.polynomial_degree
    affine, p0, px, py = _unpack(state, degree)
    calendar_time = coefficients.expiry - tau
    values = coefficients.at(calendar_time)
    baseline_full = _baseline_full_rhs(
        affine=affine,
        phi=phi,
        theta=coefficients.theta,
        loading_0=values["loading_0"],
        kappa0=values["kappa0"],
        kappa1=values["kappa1"],
        kappa2=values["kappa2"],
        beta=values["beta"],
        epsilon=values["epsilon"],
    )
    rhs_0, rhs_x, rhs_y = _correction_full_rhs(
        affine=affine,
        p0=p0,
        px=px,
        py=py,
        phi=phi,
        path_values=values,
        rate_mean_reversion=coefficients.rate_mean_reversion,
        theta=coefficients.theta,
        correction_mode=settings.correction_mode,
    )
    return np.concatenate(
        (
            trim(baseline_full, 2),
            trim(rhs_0, degree),
            trim(rhs_x, degree),
            trim(rhs_y, degree),
        )
    )


def _diagnostics(
    solution,
    *,
    coefficients: CoefficientPath,
    phi: complex,
    settings: TransformSettings,
) -> TransformDiagnostics:
    sample_times = np.linspace(0.0, coefficients.expiry, settings.diagnostic_time_points)
    samples = solution.sol(sample_times)
    baseline_tail = 0.0
    correction_tail = 0.0
    correction_ratio = 0.0
    maximum_state = float(np.max(np.abs(samples)))
    # Evaluate discarded correction values on a conservative sigma range.  This
    # diagnostic is not used by the solver; it measures projection adequacy.
    volatility_nodes = np.asarray([-0.65, -0.4, -0.2, 0.0, 0.25, 0.55, 0.9])
    for index, tau in enumerate(sample_times):
        state = samples[:, index]
        affine, p0, px, py = _unpack(state, settings.polynomial_degree)
        values = coefficients.at(coefficients.expiry - float(tau))
        baseline_full = _baseline_full_rhs(
            affine=affine,
            phi=phi,
            theta=coefficients.theta,
            loading_0=values["loading_0"],
            kappa0=values["kappa0"],
            kappa1=values["kappa1"],
            kappa2=values["kappa2"],
            beta=values["beta"],
            epsilon=values["epsilon"],
        )
        full = _correction_full_rhs(
            affine=affine,
            p0=p0,
            px=px,
            py=py,
            phi=phi,
            path_values=values,
            rate_mean_reversion=coefficients.rate_mean_reversion,
            theta=coefficients.theta,
            correction_mode=settings.correction_mode,
        )
        baseline_tail = max(baseline_tail, tail_norm(baseline_full, 2))
        for polynomial in full:
            correction_tail = max(
                correction_tail,
                tail_norm(polynomial, settings.polynomial_degree),
            )
            retained = trim(polynomial, settings.polynomial_degree)
            discarded = polynomial.copy()
            discarded[: min(discarded.size, settings.polynomial_degree + 1)] = 0.0
            numerator = max(abs(evaluate(discarded, v)) for v in volatility_nodes)
            denominator = max(
                max(abs(evaluate(retained, v)) for v in volatility_nodes), 1.0e-14
            )
            correction_ratio = max(correction_ratio, float(numerator / denominator))
    return TransformDiagnostics(
        function_evaluations=int(solution.nfev),
        accepted_time_points=int(solution.t.size),
        baseline_discarded_coefficient_norm=baseline_tail,
        correction_discarded_coefficient_norm=correction_tail,
        correction_discarded_value_ratio=correction_ratio,
        maximum_absolute_state=maximum_state,
    )


def solve_transform(
    coefficients: CoefficientPath,
    phi: complex,
    *,
    settings: TransformSettings | None = None,
) -> TransformResult:
    """Solve one E1 baseline plus first-order state-loading correction."""

    chosen = settings or TransformSettings()
    if not np.isfinite(phi.real) or not np.isfinite(phi.imag):
        raise ValueError("phi must be finite.")
    width = chosen.polynomial_degree + 1
    initial = np.zeros(3 + 3 * width, dtype=np.complex128)
    max_step = chosen.maximum_step
    if max_step is None:
        max_step = min(0.125, coefficients.expiry / 8.0)
    solution = solve_ivp(
        lambda tau, state: _rhs(
            tau,
            state,
            coefficients=coefficients,
            phi=complex(phi),
            settings=chosen,
        ),
        (0.0, coefficients.expiry),
        initial,
        rtol=chosen.relative_tolerance,
        atol=chosen.absolute_tolerance,
        max_step=max_step,
        dense_output=chosen.collect_diagnostics,
    )
    if not solution.success:
        raise RuntimeError("Transform ODE failed: " + str(solution.message))
    terminal = np.asarray(solution.y[:, -1], dtype=np.complex128)
    affine, p0, px, py = _unpack(terminal, chosen.polynomial_degree)
    initial_v = coefficients.initial_volatility - coefficients.theta
    baseline = evaluate(affine, initial_v)
    correction = evaluate(p0, initial_v)  # xi0 = eta0 = 0
    baseline_mgf = np.exp(baseline)
    additive = baseline_mgf * (1.0 + correction)
    exponential = np.exp(baseline + correction)
    return TransformResult(
        phi=complex(phi),
        baseline_log_mgf=baseline,
        first_order_log_correction=correction,
        additive_mgf=additive,
        exponential_mgf=exponential,
        terminal_baseline_coefficients=affine.copy(),
        terminal_p0_coefficients=p0.copy(),
        terminal_px_coefficients=px.copy(),
        terminal_py_coefficients=py.copy(),
        diagnostics=(
            _diagnostics(
                solution,
                coefficients=coefficients,
                phi=complex(phi),
                settings=chosen,
            )
            if chosen.collect_diagnostics
            else TransformDiagnostics(
                function_evaluations=int(solution.nfev),
                accepted_time_points=int(solution.t.size),
                baseline_discarded_coefficient_norm=float("nan"),
                correction_discarded_coefficient_norm=float("nan"),
                correction_discarded_value_ratio=float("nan"),
                maximum_absolute_state=float(np.max(np.abs(solution.y))),
            )
        ),
    )


def solve_transform_batch(
    coefficients: CoefficientPath,
    phi: ComplexArray,
    *,
    settings: TransformSettings | None = None,
) -> tuple[TransformResult, ...]:
    """Reference batch interface; intentionally transparent rather than JIT-compiled."""

    arguments = np.asarray(phi, dtype=np.complex128).reshape(-1)
    return tuple(solve_transform(coefficients, value, settings=settings) for value in arguments)
