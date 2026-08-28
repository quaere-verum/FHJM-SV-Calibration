"""Calibration helpers for the standalone FHJM loading experiment."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .model import *

VEGA_FLOOR_FRACTION = 0.20
CALIBRATION_DIFF_STEP = 5.0e-4
CALIBRATION_TOLERANCE = 2.0e-6


@dataclass(frozen=True)
class InstrumentExperiment:
    swap: SwapSpec
    time_grid: Array
    forward: float
    train_strikes: Array
    holdout_strikes: Array
    z0_train: Array
    z1_train: Array
    z0_validation: Array
    z1_validation: Array


@dataclass(frozen=True)
class Surface:
    prices: Array
    vols: Array
    vegas: Array
    slices: tuple[slice, ...]
    strike_kind: str


@dataclass(frozen=True)
class ParameterCodec:
    bucket_count: int
    alpha_reference: float = 0.012
    beta_scale: float = 0.25
    epsilon_reference: float = 0.25
    alpha_lower: float = 0.004
    alpha_upper: float = 0.025
    beta_lower: float = -0.45
    beta_upper: float = 0.10
    epsilon_lower: float = 0.03
    epsilon_upper: float = 0.50

    @property
    def count(self) -> int:
        return 3 * self.bucket_count

    def encode(self, s: Schedule) -> Array:
        return np.concatenate(
            [
                np.log(s.alpha / self.alpha_reference),
                s.beta / self.beta_scale,
                np.log(s.epsilon / self.epsilon_reference),
            ]
        )

    def decode(self, u: Array, knots: Array) -> Schedule:
        n = self.bucket_count
        u = np.asarray(u, float)
        return Schedule(
            self.alpha_reference * np.exp(u[:n]),
            self.beta_scale * u[n : 2 * n],
            self.epsilon_reference * np.exp(u[2 * n :]),
            np.asarray(knots, float),
        )

    @property
    def lower(self) -> Array:
        n = self.bucket_count
        return np.concatenate(
            [
                np.full(n, np.log(self.alpha_lower / self.alpha_reference)),
                np.full(n, self.beta_lower / self.beta_scale),
                np.full(n, np.log(self.epsilon_lower / self.epsilon_reference)),
            ]
        )

    @property
    def upper(self) -> Array:
        n = self.bucket_count
        return np.concatenate(
            [
                np.full(n, np.log(self.alpha_upper / self.alpha_reference)),
                np.full(n, self.beta_upper / self.beta_scale),
                np.full(n, np.log(self.epsilon_upper / self.epsilon_reference)),
            ]
        )


@dataclass(frozen=True)
class CalibrationResult:
    mode: str
    success: bool
    schedule: Schedule
    coordinates: Array
    cost: float
    fit_rmse_bp: float
    max_error_bp: float
    elapsed: float
    evaluations: int
    condition: float
    rank: int
    singular_values: Array
    right_singular_vectors: Array
    active_bounds: int


class PanelPricer:
    def __init__(
        self,
        instruments: tuple[InstrumentExperiment, ...],
        curve: Curve,
        structural: StructuralParameters,
    ):
        self.instruments = instruments
        self.curve = curve
        self.structural = structural

    def _draws(self, ins: InstrumentExperiment, draw_set: str) -> tuple[Array, Array]:
        return (
            (ins.z0_train, ins.z1_train)
            if draw_set == "train"
            else (ins.z0_validation, ins.z1_validation)
        )

    def prices(
        self,
        schedule: Schedule,
        mode: LoadingMode,
        measure: MeasureMode,
        draw_set: str,
        strike_kind: str,
    ) -> Array:
        out = []
        for ins in self.instruments:
            z0, z1 = self._draws(ins, draw_set)
            strikes = (
                ins.train_strikes if strike_kind == "train" else ins.holdout_strikes
            )
            sim = simulate_projected_swap_rate(
                swap=ins.swap,
                curve=self.curve,
                structural=self.structural,
                schedule=schedule,
                time_grid=ins.time_grid,
                normal_rate=z0,
                normal_orthogonal=z1,
                loading_mode=mode,
                measure_mode=measure,
            )
            out.append(call_prices_from_terminal(sim.terminal_swap_rate, strikes))
        return np.concatenate(out)

    def surface(
        self,
        schedule: Schedule,
        mode: LoadingMode,
        measure: MeasureMode,
        draw_set: str,
        strike_kind: str,
    ) -> Surface:
        ps = []
        vs = []
        ve = []
        slices = []
        off = 0
        for ins in self.instruments:
            z0, z1 = self._draws(ins, draw_set)
            strikes = (
                ins.train_strikes if strike_kind == "train" else ins.holdout_strikes
            )
            sim = simulate_projected_swap_rate(
                swap=ins.swap,
                curve=self.curve,
                structural=self.structural,
                schedule=schedule,
                time_grid=ins.time_grid,
                normal_rate=z0,
                normal_orthogonal=z1,
                loading_mode=mode,
                measure_mode=measure,
            )
            p = call_prices_from_terminal(sim.terminal_swap_rate, strikes)
            v = implied_bachelier_volatility_vector(
                ins.forward, strikes, ins.swap.expiry, p
            )
            vg = bachelier_vega(
                ins.forward, strikes, ins.swap.expiry, np.maximum(v, 1e-8)
            )
            atm = int(np.argmin(abs(strikes - ins.forward)))
            vg = np.maximum(vg, VEGA_FLOOR_FRACTION * vg[atm])
            ps.append(p)
            vs.append(v)
            ve.append(vg)
            slices.append(slice(off, off + len(strikes)))
            off += len(strikes)
        return Surface(
            np.concatenate(ps),
            np.concatenate(vs),
            np.concatenate(ve),
            tuple(slices),
            strike_kind,
        )


def build_instruments(
    *,
    swaps: tuple[SwapSpec, ...],
    curve: Curve,
    structural: StructuralParameters,
    true_schedule: Schedule,
    steps_per_year: int,
    train_paths: int,
    validation_paths: int,
    seed: int,
    train_moneyness: Array,
    holdout_moneyness: Array,
) -> tuple[InstrumentExperiment, ...]:
    out = []
    for i, swap in enumerate(swaps):
        n = round(swap.expiry * steps_per_year)
        grid = np.linspace(0, swap.expiry, n + 1)
        z0, z1 = sobol_normals(path_count=train_paths, step_count=n, seed=seed + 31 * i)
        v0, v1 = sobol_normals(
            path_count=validation_paths, step_count=n, seed=seed + 10003 + 31 * i
        )
        pilot = simulate_projected_swap_rate(
            swap=swap,
            curve=curve,
            structural=structural,
            schedule=true_schedule,
            time_grid=grid,
            normal_rate=v0,
            normal_orthogonal=v1,
            loading_mode="exact",
            measure_mode="exact",
        )
        f = float(
            swap_quantities(
                time=0,
                x=np.asarray(0.0),
                y=np.asarray(0.0),
                swap=swap,
                curve=curve,
                mean_reversion=structural.rate_mean_reversion,
            ).swap_rate
        )
        sd = float(np.std(pilot.terminal_swap_rate, ddof=1))
        out.append(
            InstrumentExperiment(
                swap,
                grid,
                f,
                f + np.asarray(train_moneyness) * sd,
                f + np.asarray(holdout_moneyness) * sd,
                z0,
                z1,
                v0,
                v1,
            )
        )
    return tuple(out)


def noisy_surface(
    base: Surface, instruments: tuple[InstrumentExperiment, ...], noise_bp: Array
) -> Surface:
    vols = np.maximum(base.vols + np.asarray(noise_bp) * 1e-4, 1e-6)
    prices = np.empty_like(base.prices)
    vegas = np.empty_like(base.vegas)
    for ins, sl in zip(instruments, base.slices, strict=True):
        k = ins.train_strikes if base.strike_kind == "train" else ins.holdout_strikes
        prices[sl] = bachelier_call_price(ins.forward, k, ins.swap.expiry, vols[sl])
        vg = bachelier_vega(ins.forward, k, ins.swap.expiry, vols[sl])
        atm = int(np.argmin(abs(k - ins.forward)))
        vegas[sl] = np.maximum(vg, VEGA_FLOOR_FRACTION * vg[atm])
    return Surface(prices, vols, vegas, base.slices, base.strike_kind)


def _svd(j: Array) -> tuple[Array, float, int, Array]:
    _, s, right_vectors = np.linalg.svd(j, full_matrices=False)
    tol = max(j.shape) * np.finfo(float).eps * s[0]
    rank = int(np.sum(s > tol))
    cond = float(s[0] / s[-1]) if s[-1] > 0 else np.inf
    return s, cond, rank, right_vectors


def calibrate(
    *,
    pricer: PanelPricer,
    target: Surface,
    codec: ParameterCodec,
    knots: Array,
    mode: LoadingMode,
    start: Array,
    max_nfev: int = 45,
) -> CalibrationResult:
    count = 0

    def residual(u: Array) -> Array:
        nonlocal count
        count += 1
        p = pricer.prices(codec.decode(u, knots), mode, "frozen", "train", "train")
        return (p - target.prices) / target.vegas / 1e-4

    t = time.perf_counter()
    r = least_squares(
        residual,
        np.asarray(start),
        bounds=(codec.lower, codec.upper),
        jac="2-point",
        diff_step=CALIBRATION_DIFF_STEP,
        x_scale="jac",
        ftol=CALIBRATION_TOLERANCE,
        xtol=CALIBRATION_TOLERANCE,
        gtol=CALIBRATION_TOLERANCE,
        max_nfev=max_nfev,
    )
    elapsed = time.perf_counter() - t
    res = residual(r.x)
    s, cond, rank, right_vectors = _svd(r.jac)
    active = int(
        np.sum(
            np.isclose(r.x, codec.lower, atol=2e-4)
            | np.isclose(r.x, codec.upper, atol=2e-4)
        )
    )
    return CalibrationResult(
        mode=mode,
        success=bool(r.success),
        schedule=codec.decode(r.x, knots),
        coordinates=r.x,
        cost=float(r.cost),
        fit_rmse_bp=float(np.sqrt(np.mean(res * res))),
        max_error_bp=float(np.max(abs(res))),
        elapsed=elapsed,
        evaluations=count,
        condition=cond,
        rank=rank,
        singular_values=s,
        right_singular_vectors=right_vectors,
        active_bounds=active,
    )


def residual_jacobian(
    *,
    pricer: PanelPricer,
    target: Surface,
    codec: ParameterCodec,
    knots: Array,
    mode: LoadingMode,
    u: Array,
    step: float = 2e-3,
) -> Array:
    cols = []
    u = np.asarray(u, float)
    for i in range(len(u)):
        up = u.copy()
        dn = u.copy()
        up[i] = min(up[i] + step, codec.upper[i] - 1e-8)
        dn[i] = max(dn[i] - step, codec.lower[i] + 1e-8)
        pp = pricer.prices(codec.decode(up, knots), mode, "frozen", "train", "train")
        pm = pricer.prices(codec.decode(dn, knots), mode, "frozen", "train", "train")
        cols.append(
            ((pp - target.prices) / target.vegas - (pm - target.prices) / target.vegas)
            / (up[i] - dn[i])
            / 1e-4
        )
    return np.column_stack(cols)


def jacobian_summary(j: Array, noise_bp: float = 0.5) -> dict:
    s, c, r, right_vectors = _svd(j)
    pinv = np.linalg.pinv(j)
    cov = noise_bp**2 * pinv @ pinv.T
    return {
        "singular_values": s,
        "condition": c,
        "rank": r,
        "right_singular_vectors": right_vectors,
        "coordinate_std": np.sqrt(np.maximum(np.diag(cov), 0)),
        "amplification": float(np.linalg.norm(pinv, "fro")),
    }


def natural(s: Schedule) -> dict[str, Array]:
    nu = np.sqrt(s.beta * s.beta + s.epsilon * s.epsilon)
    rho = np.divide(s.beta, nu, out=np.zeros_like(nu), where=nu > 0)
    return {
        "alpha": s.alpha,
        "beta": s.beta,
        "epsilon": s.epsilon,
        "nu": nu,
        "rho": rho,
    }
