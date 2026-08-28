"""One-factor Cheyette/FHJM model ingredients used by the transform study.

The module is deliberately independent of the uploaded repository.  It keeps
only the scalar bond representation, deterministic expected-state reduction,
and coefficient derivatives needed by the first-order swap-loading expansion.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Curve:
    """Continuously compounded flat or piecewise-linear zero-rate curve."""

    rate: float = 0.025

    node_times: tuple[float, ...] = ()
    node_zero_rates: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        times = np.asarray(self.node_times, dtype=float)
        rates = np.asarray(self.node_zero_rates, dtype=float)
        if times.size == 0 and rates.size == 0:
            if not np.isfinite(self.rate):
                raise ValueError("Flat curve rate must be finite.")
            return
        if times.ndim != 1 or rates.shape != times.shape or times.size < 2:
            raise ValueError("Curve nodes must be aligned one-dimensional vectors.")
        if np.any(~np.isfinite(times)) or np.any(~np.isfinite(rates)):
            raise ValueError("Curve nodes must be finite.")
        if times[0] != 0.0 or np.any(np.diff(times) <= 0.0):
            raise ValueError("Curve times must start at zero and increase strictly.")
        object.__setattr__(self, "node_times", tuple(float(x) for x in times))
        object.__setattr__(self, "node_zero_rates", tuple(float(x) for x in rates))

    @property
    def is_flat(self) -> bool:
        return not self.node_times

    def zero_rate(self, maturity: FloatArray | float) -> FloatArray:
        maturities = np.asarray(maturity, dtype=float)
        if np.any(maturities < 0.0):
            raise ValueError("Curve maturities must be non-negative.")
        if self.is_flat:
            return np.full_like(maturities, self.rate, dtype=float)
        return np.interp(maturities, self.node_times, self.node_zero_rates)

    def discount(self, maturity: FloatArray | float) -> FloatArray:
        maturities = np.asarray(maturity, dtype=float)
        return np.exp(-self.zero_rate(maturities) * maturities)


@dataclass(frozen=True)
class SwapSpec:
    name: str
    expiry: float
    tenor: float
    fixed_interval: float = 1.0

    def __post_init__(self) -> None:
        if min(self.expiry, self.tenor, self.fixed_interval) <= 0.0:
            raise ValueError("Expiry, tenor, and fixed interval must be positive.")
        ratio = self.tenor / self.fixed_interval
        if not np.isclose(ratio, round(ratio)):
            raise ValueError("Tenor must be a multiple of fixed_interval.")

    @property
    def maturity(self) -> float:
        return self.expiry + self.tenor

    @property
    def payment_times(self) -> FloatArray:
        count = round(self.tenor / self.fixed_interval)
        return self.expiry + self.fixed_interval * np.arange(1, count + 1)

    @property
    def accruals(self) -> FloatArray:
        return np.full(self.payment_times.size, self.fixed_interval)


@dataclass(frozen=True)
class StructuralParameters:
    rate_mean_reversion: float = 0.06
    kappa1: float = 0.25
    kappa2: float = 0.40
    theta: float = 1.0
    initial_volatility: float = 1.0

    def __post_init__(self) -> None:
        values = np.asarray(
            [
                self.rate_mean_reversion,
                self.kappa1,
                self.kappa2,
                self.theta,
                self.initial_volatility,
            ],
            dtype=float,
        )
        if np.any(~np.isfinite(values)):
            raise ValueError("Structural parameters must be finite.")
        if self.rate_mean_reversion <= 0.0:
            raise ValueError("Rate mean reversion must be positive.")
        if self.kappa1 < 0.0 or self.kappa2 < 0.0:
            raise ValueError("Volatility mean-reversion speeds must be non-negative.")
        if self.theta <= 0.0 or self.initial_volatility <= 0.0:
            raise ValueError("Volatility levels must be positive.")


@dataclass(frozen=True)
class Schedule:
    """Piecewise-constant alpha, beta, epsilon schedule."""

    alpha: FloatArray
    beta: FloatArray
    epsilon: FloatArray
    knot_times: FloatArray

    def __post_init__(self) -> None:
        alpha = np.asarray(self.alpha, dtype=float)
        beta = np.asarray(self.beta, dtype=float)
        epsilon = np.asarray(self.epsilon, dtype=float)
        knots = np.asarray(self.knot_times, dtype=float)
        if alpha.ndim != 1 or alpha.size == 0:
            raise ValueError("alpha must be a non-empty vector.")
        if beta.shape != alpha.shape or epsilon.shape != alpha.shape:
            raise ValueError("alpha, beta, and epsilon must align.")
        if knots.shape != (alpha.size - 1,):
            raise ValueError("knot_times must have bucket_count - 1 elements.")
        if knots.size and np.any(np.diff(knots) <= 0.0):
            raise ValueError("knot_times must increase.")
        if np.any(alpha <= 0.0) or np.any(epsilon < 0.0):
            raise ValueError("alpha must be positive and epsilon non-negative.")
        if any(np.any(~np.isfinite(x)) for x in (alpha, beta, epsilon, knots)):
            raise ValueError("Schedule values must be finite.")
        object.__setattr__(self, "alpha", alpha.copy())
        object.__setattr__(self, "beta", beta.copy())
        object.__setattr__(self, "epsilon", epsilon.copy())
        object.__setattr__(self, "knot_times", knots.copy())

    def values_at(self, times: FloatArray | float) -> tuple[FloatArray, FloatArray, FloatArray]:
        values = np.asarray(times, dtype=float)
        indices = np.searchsorted(self.knot_times, values, side="right")
        return self.alpha[indices], self.beta[indices], self.epsilon[indices]


@dataclass(frozen=True)
class SwapDerivatives:
    annuity: FloatArray
    floating_value: FloatArray
    swap_rate: FloatArray
    swap_rate_x: FloatArray
    swap_rate_xx: FloatArray
    swap_rate_xy: FloatArray
    log_annuity_x: FloatArray


@dataclass(frozen=True)
class CoefficientPath:
    """Deterministic calendar-time paths entering the transform."""

    times: FloatArray
    mean_x: FloatArray
    mean_y: FloatArray
    mean_sigma: FloatArray  # deterministic proxy for E[sigma], not E[sigma**2]
    alpha: FloatArray
    beta: FloatArray
    epsilon: FloatArray
    log_annuity_x: FloatArray
    loading_0: FloatArray
    loading_x: FloatArray
    loading_y: FloatArray
    kappa0: FloatArray
    kappa1: FloatArray
    kappa2: FloatArray
    rate_mean_reversion: float
    structural_kappa1: float
    structural_kappa2: float
    theta: float
    initial_volatility: float

    @property
    def expiry(self) -> float:
        return float(self.times[-1])

    def at(self, time: float) -> dict[str, float]:
        """Linearly interpolate all deterministic coefficients."""

        t = float(np.clip(time, self.times[0], self.times[-1]))
        names = (
            "mean_x",
            "mean_y",
            "mean_sigma",
            "alpha",
            "beta",
            "epsilon",
            "log_annuity_x",
            "loading_0",
            "loading_x",
            "loading_y",
            "kappa0",
            "kappa1",
            "kappa2",
        )
        return {name: float(np.interp(t, self.times, getattr(self, name))) for name in names}


def cheyette_b(time: float, maturity: FloatArray | float, mean_reversion: float) -> FloatArray:
    tau = np.maximum(np.asarray(maturity, dtype=float) - float(time), 0.0)
    return -np.expm1(-mean_reversion * tau) / mean_reversion


def _bond_derivatives(
    *,
    time: float,
    maturity: FloatArray,
    x: FloatArray,
    y: FloatArray,
    curve: Curve,
    mean_reversion: float,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    maturities = np.asarray(maturity, dtype=float)
    xv = np.asarray(x, dtype=float)
    yv = np.asarray(y, dtype=float)
    b = cheyette_b(time, maturities, mean_reversion)
    base = curve.discount(maturities) / float(curve.discount(time))
    p = base * np.exp(-xv[..., None] * b - 0.5 * yv[..., None] * b * b)
    px = -b * p
    py = -0.5 * b * b * p
    pxx = b * b * p
    pxy = 0.5 * b * b * b * p
    return p, px, py, pxx, pxy


def swap_derivatives(
    *,
    time: float,
    x: FloatArray | float,
    y: FloatArray | float,
    swap: SwapSpec,
    curve: Curve,
    mean_reversion: float,
) -> SwapDerivatives:
    """Return swap rate, first derivative, and mixed second derivatives."""

    xv = np.asarray(x, dtype=float)
    yv = np.asarray(y, dtype=float)
    fixed = _bond_derivatives(
        time=time,
        maturity=swap.payment_times,
        x=xv,
        y=yv,
        curve=curve,
        mean_reversion=mean_reversion,
    )
    accruals = swap.accruals
    annuity = np.sum(fixed[0] * accruals, axis=-1)
    annuity_x = np.sum(fixed[1] * accruals, axis=-1)
    annuity_y = np.sum(fixed[2] * accruals, axis=-1)
    annuity_xx = np.sum(fixed[3] * accruals, axis=-1)
    annuity_xy = np.sum(fixed[4] * accruals, axis=-1)

    floating = _bond_derivatives(
        time=time,
        maturity=np.asarray([swap.expiry, swap.maturity]),
        x=xv,
        y=yv,
        curve=curve,
        mean_reversion=mean_reversion,
    )
    weights = np.asarray([1.0, -1.0])
    numerator = np.sum(floating[0] * weights, axis=-1)
    numerator_x = np.sum(floating[1] * weights, axis=-1)
    numerator_y = np.sum(floating[2] * weights, axis=-1)
    numerator_xx = np.sum(floating[3] * weights, axis=-1)
    numerator_xy = np.sum(floating[4] * weights, axis=-1)

    swap_rate = numerator / annuity
    swap_rate_x = numerator_x / annuity - numerator * annuity_x / annuity**2
    swap_rate_xx = (
        numerator_xx / annuity
        - numerator * annuity_xx / annuity**2
        - 2.0 * numerator_x * annuity_x / annuity**2
        + 2.0 * numerator * annuity_x**2 / annuity**3
    )
    swap_rate_xy = (
        numerator_xy / annuity
        - numerator_x * annuity_y / annuity**2
        - numerator_y * annuity_x / annuity**2
        - numerator * annuity_xy / annuity**2
        + 2.0 * numerator * annuity_x * annuity_y / annuity**3
    )
    return SwapDerivatives(
        annuity=annuity,
        floating_value=numerator,
        swap_rate=swap_rate,
        swap_rate_x=swap_rate_x,
        swap_rate_xx=swap_rate_xx,
        swap_rate_xy=swap_rate_xy,
        log_annuity_x=annuity_x / annuity,
    )


def prepare_coefficients(
    *,
    swap: SwapSpec,
    curve: Curve,
    structural: StructuralParameters,
    schedule: Schedule,
    steps_per_year: int = 24,
    rtol: float = 1.0e-10,
    atol: float = 1.0e-12,
) -> CoefficientPath:
    """Prepare the expected-state path and first loading derivatives.

    The expected-state closure is the same zeroth-order closure used by the
    frozen-coefficient model.  The swap loading itself is then Taylor-expanded
    around that path; no additional fitted parameters are introduced.
    """

    if steps_per_year < 1:
        raise ValueError("steps_per_year must be positive.")
    count = max(1, round(swap.expiry * steps_per_year))
    times = np.linspace(0.0, swap.expiry, count + 1)
    lam = structural.rate_mean_reversion
    theta = structural.theta

    def rhs(time: float, state: FloatArray) -> FloatArray:
        x, y, sigma = state
        alpha, beta, _ = schedule.values_at(time)
        a = float(alpha)
        b = float(beta)
        deriv = swap_derivatives(
            time=min(time, swap.expiry),
            x=float(x),
            y=float(y),
            swap=swap,
            curve=curve,
            mean_reversion=lam,
        )
        log_a_x = float(deriv.log_annuity_x)
        rate_variance = a * a * sigma * sigma
        sigma_drift = (
            (structural.kappa1 + structural.kappa2 * sigma) * (theta - sigma)
            + a * b * sigma * sigma * log_a_x
        )
        return np.asarray(
            [
                y - lam * x + rate_variance * log_a_x,
                rate_variance - 2.0 * lam * y,
                sigma_drift,
            ]
        )

    solution = solve_ivp(
        rhs,
        (0.0, swap.expiry),
        np.asarray([0.0, 0.0, structural.initial_volatility]),
        t_eval=times,
        rtol=rtol,
        atol=atol,
        max_step=1.0 / steps_per_year,
    )
    if not solution.success:
        raise RuntimeError("Expected-state ODE failed: " + str(solution.message))
    mean_x, mean_y, mean_sigma = solution.y
    if np.any(mean_sigma <= 0.0) or np.any(~np.isfinite(solution.y)):
        raise FloatingPointError("Expected-state path is invalid.")

    alpha, beta, epsilon = schedule.values_at(times)
    log_annuity_x = np.empty_like(times)
    loading_0 = np.empty_like(times)
    loading_x = np.empty_like(times)
    loading_y = np.empty_like(times)
    for index, time in enumerate(times):
        deriv = swap_derivatives(
            time=float(time),
            x=float(mean_x[index]),
            y=float(mean_y[index]),
            swap=swap,
            curve=curve,
            mean_reversion=lam,
        )
        log_annuity_x[index] = float(deriv.log_annuity_x)
        loading_0[index] = alpha[index] * float(deriv.swap_rate_x)
        loading_x[index] = alpha[index] * float(deriv.swap_rate_xx)
        loading_y[index] = alpha[index] * float(deriv.swap_rate_xy)

    annuity_beta = alpha * beta * log_annuity_x
    kappa0 = annuity_beta * theta * theta
    kappa1 = (
        structural.kappa1
        - structural.kappa2 * theta
        + 2.0 * (structural.kappa2 - annuity_beta) * theta
    )
    kappa2 = structural.kappa2 - annuity_beta
    if np.any(kappa2 <= 0.0):
        raise ValueError("Annuity-measure quadratic drift lost the strong-solution sign.")

    return CoefficientPath(
        times=times,
        mean_x=mean_x,
        mean_y=mean_y,
        mean_sigma=mean_sigma,
        alpha=np.asarray(alpha),
        beta=np.asarray(beta),
        epsilon=np.asarray(epsilon),
        log_annuity_x=log_annuity_x,
        loading_0=loading_0,
        loading_x=loading_x,
        loading_y=loading_y,
        kappa0=kappa0,
        kappa1=kappa1,
        kappa2=kappa2,
        rate_mean_reversion=lam,
        structural_kappa1=structural.kappa1,
        structural_kappa2=structural.kappa2,
        theta=theta,
        initial_volatility=structural.initial_volatility,
    )


def initial_forward_and_annuity(
    *, swap: SwapSpec, curve: Curve, structural: StructuralParameters
) -> tuple[float, float]:
    deriv = swap_derivatives(
        time=0.0,
        x=0.0,
        y=0.0,
        swap=swap,
        curve=curve,
        mean_reversion=structural.rate_mean_reversion,
    )
    return float(deriv.swap_rate), float(deriv.annuity)
