"""Transparent one-factor FHJM/Cheyette lognormal-SV experiment.

Independent NumPy/SciPy implementation for controlled synthetic calibration
experiments.  It follows the scalar Cheyette bond representation and the
quadratic-drift lognormal volatility dynamics used by Sepp--Rakhmonov.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq
from scipy.special import ndtr
from scipy.stats import norm, qmc

Array = NDArray[np.float64]
LoadingMode = Literal["constant", "linear_x", "linear_xy", "quadratic", "exact"]
MeasureMode = Literal["frozen", "exact"]


@dataclass(frozen=True)
class Curve:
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

    def zero_rate(self, maturity: Array | float) -> Array:
        maturities = np.asarray(maturity, dtype=float)
        if np.any(maturities < 0.0):
            raise ValueError("Curve maturities must be non-negative.")
        if self.is_flat:
            return np.full_like(maturities, self.rate, dtype=float)
        return np.interp(maturities, self.node_times, self.node_zero_rates)

    def discount(self, maturity: Array | float) -> Array:
        maturities = np.asarray(maturity, dtype=float)
        return np.exp(-self.zero_rate(maturities) * maturities)

    def instantaneous_forward(self, maturity: Array | float) -> Array:
        """Piecewise-linear-zero instantaneous forward, right-sided at nodes."""

        maturities = np.asarray(maturity, dtype=float)
        zeros = self.zero_rate(maturities)
        if self.is_flat:
            return zeros
        times = np.asarray(self.node_times)
        rates = np.asarray(self.node_zero_rates)
        slopes = np.diff(rates) / np.diff(times)
        indices = np.searchsorted(times[1:], maturities, side="right")
        indices = np.clip(indices, 0, slopes.size - 1)
        interior = (maturities >= times[0]) & (maturities < times[-1])
        slope = np.where(interior, slopes[indices], 0.0)
        return zeros + maturities * slope

    def as_dict(self) -> dict[str, object]:
        if self.is_flat:
            return {"kind": "flat", "rate": self.rate}
        return {
            "kind": "piecewise_linear_zero_rate",
            "node_times": list(self.node_times),
            "node_zero_rates": list(self.node_zero_rates),
        }


@dataclass(frozen=True)
class SwapSpec:
    name: str
    expiry: float
    tenor: float
    fixed_interval: float = 1.0

    def __post_init__(self) -> None:
        if min(self.expiry, self.tenor, self.fixed_interval) <= 0.0:
            raise ValueError("Expiry, tenor and fixed interval must be positive.")
        if not np.isclose(
            self.tenor / self.fixed_interval, round(self.tenor / self.fixed_interval)
        ):
            raise ValueError("Tenor must be a multiple of fixed_interval.")

    @property
    def maturity(self) -> float:
        return self.expiry + self.tenor

    @property
    def payment_times(self) -> Array:
        n = round(self.tenor / self.fixed_interval)
        return self.expiry + self.fixed_interval * np.arange(1, n + 1)

    @property
    def accruals(self) -> Array:
        return np.full(self.payment_times.size, self.fixed_interval)


@dataclass(frozen=True)
class StructuralParameters:
    rate_mean_reversion: float = 0.06
    kappa1: float = 0.25
    kappa2: float = 0.40
    theta: float = 1.0
    initial_volatility: float = 1.0


@dataclass(frozen=True)
class Schedule:
    alpha: Array
    beta: Array
    epsilon: Array
    knot_times: Array

    def __post_init__(self) -> None:
        a = np.asarray(self.alpha, float)
        b = np.asarray(self.beta, float)
        e = np.asarray(self.epsilon, float)
        k = np.asarray(self.knot_times, float)
        if a.ndim != 1 or a.size == 0 or b.shape != a.shape or e.shape != a.shape:
            raise ValueError("alpha/beta/epsilon must be aligned non-empty vectors.")
        if k.shape != (a.size - 1,) or np.any(np.diff(k) <= 0.0):
            raise ValueError("Invalid knot_times.")
        if (
            np.any(a <= 0.0)
            or np.any(e < 0.0)
            or any(np.any(~np.isfinite(v)) for v in (a, b, e, k))
        ):
            raise ValueError("Invalid schedule values.")
        object.__setattr__(self, "alpha", a.copy())
        object.__setattr__(self, "beta", b.copy())
        object.__setattr__(self, "epsilon", e.copy())
        object.__setattr__(self, "knot_times", k.copy())

    @property
    def bucket_count(self) -> int:
        return int(self.alpha.size)

    def values_at(self, times: Array) -> tuple[Array, Array, Array]:
        idx = np.searchsorted(self.knot_times, np.asarray(times, float), side="right")
        return self.alpha[idx], self.beta[idx], self.epsilon[idx]


@dataclass(frozen=True)
class SwapQuantities:
    annuity: Array
    floating_value: Array
    swap_rate: Array
    swap_rate_x: Array
    swap_rate_xx: Array
    swap_rate_xy: Array
    log_annuity_x: Array


@dataclass(frozen=True)
class DeterministicCoefficientPath:
    times: Array
    mean_x: Array
    mean_y: Array
    mean_sigma: Array  # deterministic proxy for E[sigma], not E[sigma**2]
    log_annuity_x: Array
    loading: Array
    loading_x: Array
    loading_y: Array
    loading_xx: Array
    loading_xy: Array
    loading_yy: Array


@dataclass(frozen=True)
class SimulationResult:
    terminal_swap_rate: Array
    terminal_x: Array
    terminal_y: Array
    terminal_sigma: Array
    coefficient_statistics: dict[str, float]


def cheyette_loading(
    time: float | Array, maturity: float | Array, mean_reversion: float
) -> Array:
    tau = np.maximum(np.asarray(maturity, float) - np.asarray(time, float), 0.0)
    return -np.expm1(-mean_reversion * tau) / mean_reversion


def bond_and_derivatives(
    *,
    time: float,
    maturity: Array,
    x: Array,
    y: Array,
    curve: Curve,
    mean_reversion: float,
) -> tuple[Array, Array, Array, Array, Array]:
    T = np.asarray(maturity, float)
    xv = np.asarray(x, float)
    yv = np.asarray(y, float)
    g = cheyette_loading(time, T, mean_reversion)
    base = curve.discount(T) / float(curve.discount(time))
    p = base * np.exp(-xv[..., None] * g - 0.5 * yv[..., None] * g * g)
    return p, -g * p, -0.5 * g * g * p, g * g * p, 0.5 * g * g * g * p


def swap_quantities(
    *,
    time: float,
    x: Array | float,
    y: Array | float,
    swap: SwapSpec,
    curve: Curve,
    mean_reversion: float,
) -> SwapQuantities:
    xv = np.asarray(x, float)
    yv = np.asarray(y, float)
    f = bond_and_derivatives(
        time=time,
        maturity=swap.payment_times,
        x=xv,
        y=yv,
        curve=curve,
        mean_reversion=mean_reversion,
    )
    d = swap.accruals
    A = np.sum(f[0] * d, axis=-1)
    Ax = np.sum(f[1] * d, axis=-1)
    Ay = np.sum(f[2] * d, axis=-1)
    Axx = np.sum(f[3] * d, axis=-1)
    Axy = np.sum(f[4] * d, axis=-1)
    fl = bond_and_derivatives(
        time=time,
        maturity=np.asarray([swap.expiry, swap.maturity]),
        x=xv,
        y=yv,
        curve=curve,
        mean_reversion=mean_reversion,
    )
    w = np.asarray([1.0, -1.0])
    N = np.sum(fl[0] * w, axis=-1)
    Nx = np.sum(fl[1] * w, axis=-1)
    Ny = np.sum(fl[2] * w, axis=-1)
    Nxx = np.sum(fl[3] * w, axis=-1)
    Nxy = np.sum(fl[4] * w, axis=-1)
    S = N / A
    Sx = Nx / A - N * Ax / A**2
    Sxx = Nxx / A - N * Axx / A**2 - 2 * Nx * Ax / A**2 + 2 * N * Ax * Ax / A**3
    Sxy = (
        Nxy / A
        - Nx * Ay / A**2
        - Ny * Ax / A**2
        - N * Axy / A**2
        + 2 * N * Ax * Ay / A**3
    )
    return SwapQuantities(A, N, S, Sx, Sxx, Sxy, Ax / A)


def _expected_rhs(
    t: float,
    state: Array,
    *,
    swap: SwapSpec,
    curve: Curve,
    structural: StructuralParameters,
    schedule: Schedule,
) -> Array:
    x, y, sigma = state
    a, b, _ = schedule.values_at(np.asarray([t]))
    a = float(a[0])
    b = float(b[0])
    q = swap_quantities(
        time=min(t, swap.expiry),
        x=np.asarray(x),
        y=np.asarray(y),
        swap=swap,
        curve=curve,
        mean_reversion=structural.rate_mean_reversion,
    )
    la = float(q.log_annuity_x)
    v = a * a * sigma * sigma
    return np.asarray(
        [
            y - structural.rate_mean_reversion * x + v * la,
            v - 2 * structural.rate_mean_reversion * y,
            (structural.kappa1 + structural.kappa2 * sigma) * (structural.theta - sigma)
            + a * b * sigma * sigma * la,
        ]
    )


def deterministic_coefficient_path(
    *,
    swap: SwapSpec,
    curve: Curve,
    structural: StructuralParameters,
    schedule: Schedule,
    times: Array,
) -> DeterministicCoefficientPath:
    grid = np.asarray(times, float)
    states = np.empty((3, grid.size))
    states[:, 0] = [0.0, 0.0, structural.initial_volatility]
    for i in range(grid.size - 1):
        t = float(grid[i])
        dt = float(grid[i + 1] - grid[i])
        z = states[:, i]
        k1 = _expected_rhs(
            t, z, swap=swap, curve=curve, structural=structural, schedule=schedule
        )
        km = _expected_rhs(
            t + 0.5 * dt,
            z + 0.5 * dt * k1,
            swap=swap,
            curve=curve,
            structural=structural,
            schedule=schedule,
        )
        states[:, i + 1] = z + dt * km
    mx, my, ms = states
    if np.any(ms <= 0.0) or np.any(~np.isfinite(states)):
        raise FloatingPointError("Invalid expected-state path")
    alpha, _, _ = schedule.values_at(grid)
    la = np.empty(grid.size)
    l = np.empty(grid.size)
    lx = np.empty(grid.size)
    ly = np.empty(grid.size)
    lxx = np.empty(grid.size)
    lxy = np.empty(grid.size)
    lyy = np.empty(grid.size)
    for i, t in enumerate(grid):
        q = swap_quantities(
            time=float(t),
            x=np.asarray(mx[i]),
            y=np.asarray(my[i]),
            swap=swap,
            curve=curve,
            mean_reversion=structural.rate_mean_reversion,
        )
        la[i] = float(q.log_annuity_x)
        l[i] = alpha[i] * float(q.swap_rate_x)
        lx[i] = alpha[i] * float(q.swap_rate_xx)
        ly[i] = alpha[i] * float(q.swap_rate_xy)
        hx = np.finfo(float).eps ** 0.2 * max(1e-2, abs(mx[i]))
        hy = np.finfo(float).eps ** 0.2 * max(1e-2, abs(my[i]))
        time_value = float(t)
        alpha_value = float(alpha[i])

        def derivatives(x, y, *, time_value=time_value, alpha_value=alpha_value):
            value = swap_quantities(
                time=time_value,
                x=np.asarray(x),
                y=np.asarray(y),
                swap=swap,
                curve=curve,
                mean_reversion=structural.rate_mean_reversion,
            )
            return alpha_value * float(value.swap_rate_xx), alpha_value * float(
                value.swap_rate_xy
            )

        x2p = derivatives(mx[i] + 2 * hx, my[i])
        xp = derivatives(mx[i] + hx, my[i])
        xm = derivatives(mx[i] - hx, my[i])
        x2m = derivatives(mx[i] - 2 * hx, my[i])
        y2p = derivatives(mx[i], my[i] + 2 * hy)
        yp = derivatives(mx[i], my[i] + hy)
        ym = derivatives(mx[i], my[i] - hy)
        y2m = derivatives(mx[i], my[i] - 2 * hy)
        lxx[i] = (-x2p[0] + 8 * xp[0] - 8 * xm[0] + x2m[0]) / (12 * hx)
        lxy[i] = (-y2p[0] + 8 * yp[0] - 8 * ym[0] + y2m[0]) / (12 * hy)
        lyy[i] = (-y2p[1] + 8 * yp[1] - 8 * ym[1] + y2m[1]) / (12 * hy)
    return DeterministicCoefficientPath(grid, mx, my, ms, la, l, lx, ly, lxx, lxy, lyy)


def sobol_normals(
    *, path_count: int, step_count: int, seed: int
) -> tuple[Array, Array]:
    if path_count <= 0 or path_count & (path_count - 1):
        raise ValueError("path_count must be power of two")
    u = qmc.Sobol(d=2 * step_count, scramble=True, seed=seed).random_base2(
        int(np.log2(path_count))
    )
    z = norm.ppf(np.clip(u, 1e-12, 1 - 1e-12)).reshape(path_count, 2, step_count)
    return np.ascontiguousarray(z[:, 0]), np.ascontiguousarray(z[:, 1])


def _implicit_log_vol_step(
    L: Array,
    *,
    dt: float,
    dw0: Array,
    dw1: Array,
    alpha: float,
    beta: float,
    epsilon: float,
    log_annuity_x: Array,
    structural: StructuralParameters,
) -> Array:
    v = beta * beta + epsilon * epsilon
    rhs = L + beta * dw0 + epsilon * dw1
    c = -structural.kappa1 + structural.kappa2 * structural.theta - 0.5 * v
    q = structural.kappa2 - alpha * beta * log_annuity_x
    if np.any(q <= 1e-8):
        raise FloatingPointError("Annuity-measure drift lost monotonicity")
    old = np.clip(L, -12, 12)
    val = np.clip(
        rhs
        + dt
        * (c + structural.kappa1 * structural.theta * np.exp(-old) - q * np.exp(old)),
        -12,
        12,
    )
    for _ in range(7):
        vc = np.clip(val, -14, 14)
        ep = np.exp(vc)
        em = np.exp(-vc)
        drift = c + structural.kappa1 * structural.theta * em - q * ep
        val -= (val - dt * drift - rhs) / (
            1 + dt * (structural.kappa1 * structural.theta * em + q * ep)
        )
    return val


def simulate_projected_swap_rate(
    *,
    swap: SwapSpec,
    curve: Curve,
    structural: StructuralParameters,
    schedule: Schedule,
    time_grid: Array,
    normal_rate: Array,
    normal_orthogonal: Array,
    loading_mode: LoadingMode,
    measure_mode: MeasureMode = "frozen",
    collect_coefficient_statistics: bool = False,
) -> SimulationResult:
    times = np.asarray(time_grid, float)
    z0 = np.asarray(normal_rate, float)
    z1 = np.asarray(normal_orthogonal, float)
    n = times.size - 1
    det = deterministic_coefficient_path(
        swap=swap, curve=curve, structural=structural, schedule=schedule, times=times
    )
    al, be, ep = schedule.values_at(times[:-1])
    p = z0.shape[0]
    x = np.zeros(p)
    y = np.zeros(p)
    L = np.full(p, np.log(structural.initial_volatility))
    q0 = swap_quantities(
        time=0.0,
        x=np.asarray(0.0),
        y=np.asarray(0.0),
        swap=swap,
        curve=curve,
        mean_reversion=structural.rate_mean_reversion,
    )
    S = np.full(p, float(q0.swap_rate))
    ec = elx = elxy = eq = en = ein = exi = eyi = exyi = 0.0
    for i in range(n):
        dt = float(times[i + 1] - times[i])
        dw0 = np.sqrt(dt) * z0[:, i]
        dw1 = np.sqrt(dt) * z1[:, i]
        a = float(al[i])
        b = float(be[i])
        e = float(ep[i])
        sig = np.exp(np.clip(L, -14, 14))
        dx = x - det.mean_x[i]
        dy = y - det.mean_y[i]
        c = det.loading[i]
        linx = c + det.loading_x[i] * dx
        linxy = linx + det.loading_y[i] * dy
        quadratic = linxy + 0.5 * (
            det.loading_xx[i] * dx * dx
            + 2 * det.loading_xy[i] * dx * dy
            + det.loading_yy[i] * dy * dy
        )
        need = (
            loading_mode == "exact"
            or measure_mode == "exact"
            or collect_coefficient_statistics
        )
        if need:
            qe = swap_quantities(
                time=float(times[i]),
                x=x,
                y=y,
                swap=swap,
                curve=curve,
                mean_reversion=structural.rate_mean_reversion,
            )
            exact = a * qe.swap_rate_x
        else:
            exact = np.empty(0)
        loading = {
            "constant": np.full(p, c),
            "linear_x": linx,
            "linear_xy": linxy,
            "quadratic": quadratic,
            "exact": exact,
        }[loading_mode]
        la = (
            np.full(p, det.log_annuity_x[i])
            if measure_mode == "frozen"
            else qe.log_annuity_x
        )
        S += sig * loading * dw0
        if collect_coefficient_statistics:
            w = sig * sig * dt
            x_increment = linx - c
            y_increment = linxy - linx
            ec += float(np.mean(w * (exact - c) ** 2))
            elx += float(np.mean(w * (exact - linx) ** 2))
            elxy += float(np.mean(w * (exact - linxy) ** 2))
            eq += float(np.mean(w * (exact - quadratic) ** 2))
            en += float(np.mean(w * exact**2))
            ein += float(np.mean(w * (x_increment + y_increment) ** 2))
            exi += float(np.mean(w * x_increment**2))
            eyi += float(np.mean(w * y_increment**2))
            exyi += float(np.mean(w * 2.0 * x_increment * y_increment))
        nextL = _implicit_log_vol_step(
            L,
            dt=dt,
            dw0=dw0,
            dw1=dw1,
            alpha=a,
            beta=b,
            epsilon=e,
            log_annuity_x=la,
            structural=structural,
        )
        rv = a * sig
        ox = x
        oy = y
        x = (
            ox
            + (oy - structural.rate_mean_reversion * ox + rv * rv * la) * dt
            + rv * dw0
        )
        y = oy + (rv * rv - 2 * structural.rate_mean_reversion * oy) * dt
        L = nextL
    stats = {}
    if collect_coefficient_statistics:
        den = max(en, 1e-30)
        stats = {
            "exact_loading_energy": en,
            "frozen_error_energy": ec,
            "linear_x_error_energy": elx,
            "linear_xy_error_energy": elxy,
            "quadratic_error_energy": eq,
            "linear_increment_energy": ein,
            "x_increment_energy": exi,
            "y_increment_energy": eyi,
            "xy_increment_cross_energy": exyi,
            "constant_relative_loading_mse": ec / den,
            "linear_x_relative_loading_mse": elx / den,
            "linear_xy_relative_loading_mse": elxy / den,
            "quadratic_relative_loading_mse": eq / den,
            "linear_increment_energy_ratio": ein / den,
            "y_increment_share": eyi / max(ein, 1e-30),
        }
    return SimulationResult(S, x, y, np.exp(np.clip(L, -14, 14)), stats)


def call_prices_from_terminal(terminal: Array, strikes: Array) -> Array:
    return np.mean(
        np.maximum(np.asarray(terminal)[:, None] - np.asarray(strikes)[None, :], 0.0),
        axis=0,
    )


def bachelier_call_price(
    forward: float, strike: Array | float, expiry: float, volatility: Array | float
) -> Array:
    k = np.asarray(strike, float)
    vol = np.asarray(volatility, float)
    std = np.maximum(vol * np.sqrt(expiry), 1e-16)
    d = (forward - k) / std
    return (forward - k) * ndtr(d) + std * np.exp(-0.5 * d * d) / np.sqrt(2 * np.pi)


def bachelier_vega(
    forward: float, strike: Array | float, expiry: float, volatility: Array | float
) -> Array:
    k = np.asarray(strike, float)
    vol = np.asarray(volatility, float)
    std = np.maximum(vol * np.sqrt(expiry), 1e-16)
    d = (forward - k) / std
    return np.sqrt(expiry) * np.exp(-0.5 * d * d) / np.sqrt(2 * np.pi)


def implied_bachelier_volatility(
    forward: float, strike: float, expiry: float, price: float
) -> float:
    intrinsic = max(forward - strike, 0.0)
    if price <= intrinsic + 1e-14:
        return 0.0
    f = lambda v: float(bachelier_call_price(forward, strike, expiry, v)) - price
    upper = 0.01
    while f(upper) < 0 and upper < 5:
        upper *= 2
    return float(brentq(f, 1e-12, upper, xtol=1e-13, rtol=1e-12))


def implied_bachelier_volatility_vector(
    forward: float, strikes: Array, expiry: float, prices: Array
) -> Array:
    return np.asarray(
        [
            implied_bachelier_volatility(forward, float(k), expiry, float(p))
            for k, p in zip(strikes, prices, strict=True)
        ]
    )
