"""Fourier panel pricer for frozen and first-order corrected calibration."""

from __future__ import annotations

import time

import numpy as np
from scipy.optimize import least_squares

from fhjm_state_dependence.transform.batched_pde import (
    BatchedPDESettings,
    solve_baseline_pde_batch,
    solve_first_variation_pde_batch,
)
from fhjm_state_dependence.transform.fourier import FourierGrid, fourier_call_prices
from fhjm_state_dependence.transform.model import (
    Curve as TransformCurve,
)
from fhjm_state_dependence.transform.model import (
    Schedule as TransformSchedule,
)
from fhjm_state_dependence.transform.model import (
    StructuralParameters as TransformStructuralParameters,
)
from fhjm_state_dependence.transform.model import (
    SwapSpec as TransformSwapSpec,
)
from fhjm_state_dependence.transform.model import prepare_coefficients
from fhjm_state_dependence.transform.vectorized import solve_transform_grid_rk4

from .calibration import (
    CalibrationResult,
    InstrumentExperiment,
    ParameterCodec,
    Surface,
    _svd,
)
from .model import Curve, Schedule, StructuralParameters


def prepare_transform_coefficients(
    *,
    instrument: InstrumentExperiment,
    curve: Curve,
    structural: StructuralParameters,
    schedule: Schedule,
    steps_per_year: int,
):
    """Convert one independent experiment panel entry to transform inputs."""

    return prepare_coefficients(
        swap=TransformSwapSpec(
            instrument.swap.name,
            instrument.swap.expiry,
            instrument.swap.tenor,
            instrument.swap.fixed_interval,
        ),
        curve=TransformCurve(
            rate=curve.rate,
            node_times=curve.node_times,
            node_zero_rates=curve.node_zero_rates,
        ),
        structural=TransformStructuralParameters(
            structural.rate_mean_reversion,
            structural.kappa1,
            structural.kappa2,
            structural.theta,
            structural.initial_volatility,
        ),
        schedule=TransformSchedule(
            alpha=schedule.alpha,
            beta=schedule.beta,
            epsilon=schedule.epsilon,
            knot_times=schedule.knot_times,
        ),
        steps_per_year=steps_per_year,
    )


def exact_frozen_pde_price_pair(
    *,
    instruments: tuple[InstrumentExperiment, ...],
    curve: Curve,
    structural: StructuralParameters,
    schedule: Schedule,
    coefficient_steps_per_year: int = 96,
    pde_settings: BatchedPDESettings | None = None,
    fourier_grid: FourierGrid | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Price train and holdout strikes with one exact frozen PDE solve per swap."""

    settings = pde_settings or BatchedPDESettings(-4.5, 2.3, 401, 128)
    grid = fourier_grid or FourierGrid(
        transformed_step=0.025,
        negative_nodes=140,
        positive_nodes=88,
    )
    _, phi, weights = grid.nodes()
    train_prices: list[np.ndarray] = []
    holdout_prices: list[np.ndarray] = []
    for instrument in instruments:
        coefficients = prepare_transform_coefficients(
            instrument=instrument,
            curve=curve,
            structural=structural,
            schedule=schedule,
            steps_per_year=coefficient_steps_per_year,
        )
        pde = solve_baseline_pde_batch(coefficients, phi, settings=settings)
        train_prices.append(
            fourier_call_prices(
                forward=instrument.forward,
                strikes=instrument.train_strikes,
                mgf_values=pde.baseline_mgf,
                phi=phi,
                weights=weights,
            )
        )
        holdout_prices.append(
            fourier_call_prices(
                forward=instrument.forward,
                strikes=instrument.holdout_strikes,
                mgf_values=pde.baseline_mgf,
                phi=phi,
                weights=weights,
            )
        )
    return np.concatenate(train_prices), np.concatenate(holdout_prices)


def exact_frozen_pde_prices(
    *,
    instruments: tuple[InstrumentExperiment, ...],
    curve: Curve,
    structural: StructuralParameters,
    schedule: Schedule,
    strike_kind: str,
    coefficient_steps_per_year: int = 96,
    pde_settings: BatchedPDESettings | None = None,
    fourier_grid: FourierGrid | None = None,
) -> np.ndarray:
    """Price one strike panel with the exact frozen log-volatility PDE."""

    if strike_kind not in ("train", "holdout"):
        raise ValueError("strike_kind must be 'train' or 'holdout'")
    train, holdout = exact_frozen_pde_price_pair(
        instruments=instruments,
        curve=curve,
        structural=structural,
        schedule=schedule,
        coefficient_steps_per_year=coefficient_steps_per_year,
        pde_settings=pde_settings,
        fourier_grid=fourier_grid,
    )
    return train if strike_kind == "train" else holdout


class FourierPanelPricer:
    """Price all instruments with identical transform and quadrature settings."""

    def __init__(
        self,
        instruments: tuple[InstrumentExperiment, ...],
        curve: Curve,
        structural: StructuralParameters,
        *,
        coefficient_steps_per_year: int = 24,
        transform_steps_per_year: int = 64,
        polynomial_degree: int = 6,
        fourier_grid: FourierGrid | None = None,
    ) -> None:
        self.instruments = instruments
        self.curve = curve
        self.structural = structural
        self.coefficient_steps_per_year = coefficient_steps_per_year
        self.transform_steps_per_year = transform_steps_per_year
        self.polynomial_degree = polynomial_degree
        self.fourier_grid = fourier_grid or FourierGrid(
            transformed_step=0.05,
            negative_nodes=70,
            positive_nodes=44,
        )
        _, self.phi, self.weights = self.fourier_grid.nodes()
        self._cache: dict[tuple[object, ...], tuple[np.ndarray, np.ndarray]] = {}

    def _coefficient_path(self, schedule: Schedule, instrument: InstrumentExperiment):
        return prepare_transform_coefficients(
            instrument=instrument,
            curve=self.curve,
            structural=self.structural,
            schedule=schedule,
            steps_per_year=self.coefficient_steps_per_year,
        )

    def _key(self, schedule: Schedule, strike_kind: str) -> tuple[object, ...]:
        return (
            strike_kind,
            *np.round(schedule.alpha, 14),
            *np.round(schedule.beta, 14),
            *np.round(schedule.epsilon, 14),
        )

    def _both_prices(
        self,
        schedule: Schedule,
        strike_kind: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        key = self._key(schedule, strike_kind)
        if key in self._cache:
            return self._cache[key]
        frozen: list[np.ndarray] = []
        corrected: list[np.ndarray] = []
        for instrument in self.instruments:
            strikes = (
                instrument.train_strikes
                if strike_kind == "train"
                else instrument.holdout_strikes
            )
            coefficients = self._coefficient_path(schedule, instrument)
            result = solve_transform_grid_rk4(
                coefficients,
                self.phi,
                correction_mode="xy",
                polynomial_degree=self.polynomial_degree,
                steps_per_year=self.transform_steps_per_year,
            )
            baseline_mgf = np.exp(result.baseline_log_mgf)
            frozen.append(
                fourier_call_prices(
                    forward=instrument.forward,
                    strikes=strikes,
                    mgf_values=baseline_mgf,
                    phi=self.phi,
                    weights=self.weights,
                )
            )
            corrected.append(
                fourier_call_prices(
                    forward=instrument.forward,
                    strikes=strikes,
                    mgf_values=result.additive_mgf,
                    phi=self.phi,
                    weights=self.weights,
                )
            )
        pair = np.concatenate(frozen), np.concatenate(corrected)
        if len(self._cache) >= 256:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = pair
        return pair

    def prices(self, schedule: Schedule, mode: str, strike_kind: str) -> np.ndarray:
        if mode not in ("frozen", "corrected"):
            raise ValueError("mode must be 'frozen' or 'corrected'")
        pair = self._both_prices(schedule, strike_kind)
        return pair[0] if mode == "frozen" else pair[1]

    def clear_cache(self) -> None:
        self._cache.clear()


class LogVolatilityPDEPanelPricer:
    """Exact frozen and first-variation panel pricer on a log-volatility grid.

    This class deliberately exposes all spatial, temporal, and Fourier settings.
    It is the robust calibration fallback when the E1 polynomial approximation
    fails its refinement gate.
    """

    def __init__(
        self,
        instruments: tuple[InstrumentExperiment, ...],
        curve: Curve,
        structural: StructuralParameters,
        *,
        coefficient_steps_per_year: int = 96,
        pde_settings: BatchedPDESettings | None = None,
        fourier_grid: FourierGrid | None = None,
    ) -> None:
        self.instruments = instruments
        self.curve = curve
        self.structural = structural
        self.coefficient_steps_per_year = coefficient_steps_per_year
        self.pde_settings = pde_settings or BatchedPDESettings(
            -4.5,
            2.3,
            401,
            128,
            "xy",
        )
        self.fourier_grid = fourier_grid or FourierGrid(
            transformed_step=0.025,
            negative_nodes=140,
            positive_nodes=88,
        )
        _, self.phi, self.weights = self.fourier_grid.nodes()
        self._cache: dict[tuple[object, ...], tuple[np.ndarray, np.ndarray]] = {}

    def _key(self, schedule: Schedule, strike_kind: str) -> tuple[object, ...]:
        return (
            strike_kind,
            *np.round(schedule.alpha, 14),
            *np.round(schedule.beta, 14),
            *np.round(schedule.epsilon, 14),
        )

    def _both_prices(
        self,
        schedule: Schedule,
        strike_kind: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        if strike_kind not in ("train", "holdout"):
            raise ValueError("strike_kind must be 'train' or 'holdout'")
        key = self._key(schedule, strike_kind)
        if key in self._cache:
            return self._cache[key]
        frozen: list[np.ndarray] = []
        corrected: list[np.ndarray] = []
        for instrument in self.instruments:
            strikes = (
                instrument.train_strikes
                if strike_kind == "train"
                else instrument.holdout_strikes
            )
            coefficients = prepare_transform_coefficients(
                instrument=instrument,
                curve=self.curve,
                structural=self.structural,
                schedule=schedule,
                steps_per_year=self.coefficient_steps_per_year,
            )
            transform = solve_first_variation_pde_batch(
                coefficients,
                self.phi,
                settings=self.pde_settings,
            )
            frozen.append(
                fourier_call_prices(
                    forward=instrument.forward,
                    strikes=strikes,
                    mgf_values=transform.baseline_mgf,
                    phi=self.phi,
                    weights=self.weights,
                )
            )
            corrected.append(
                fourier_call_prices(
                    forward=instrument.forward,
                    strikes=strikes,
                    mgf_values=(
                        transform.baseline_mgf + transform.derivative_mgf
                    ),
                    phi=self.phi,
                    weights=self.weights,
                )
            )
        pair = np.concatenate(frozen), np.concatenate(corrected)
        if len(self._cache) >= 256:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = pair
        return pair

    def prices(self, schedule: Schedule, mode: str, strike_kind: str) -> np.ndarray:
        if mode not in ("frozen", "corrected"):
            raise ValueError("mode must be 'frozen' or 'corrected'")
        pair = self._both_prices(schedule, strike_kind)
        return pair[0] if mode == "frozen" else pair[1]

    def clear_cache(self) -> None:
        self._cache.clear()


def calibrate_fourier(
    *,
    pricer: FourierPanelPricer | LogVolatilityPDEPanelPricer,
    target: Surface,
    codec: ParameterCodec,
    knots: np.ndarray,
    mode: str,
    start: np.ndarray,
    max_nfev: int = 30,
) -> CalibrationResult:
    """Calibrate either reconstruction under one shared optimizer protocol."""

    evaluations = 0

    def residual(coordinates: np.ndarray) -> np.ndarray:
        nonlocal evaluations
        evaluations += 1
        prices = pricer.prices(codec.decode(coordinates, knots), mode, "train")
        return (prices - target.prices) / target.vegas / 1.0e-4

    started = time.perf_counter()
    result = least_squares(
        residual,
        np.asarray(start),
        bounds=(codec.lower, codec.upper),
        jac="2-point",
        diff_step=5.0e-4,
        x_scale="jac",
        ftol=2.0e-6,
        xtol=2.0e-6,
        gtol=2.0e-6,
        max_nfev=max_nfev,
    )
    elapsed = time.perf_counter() - started
    final_residual = residual(result.x)
    singular_values, condition, rank, right_vectors = _svd(result.jac)
    active_bounds = int(
        np.sum(
            np.isclose(result.x, codec.lower, atol=2.0e-4)
            | np.isclose(result.x, codec.upper, atol=2.0e-4)
        )
    )
    return CalibrationResult(
        mode=mode,
        success=bool(result.success),
        schedule=codec.decode(result.x, knots),
        coordinates=result.x,
        cost=float(result.cost),
        fit_rmse_bp=float(np.sqrt(np.mean(final_residual * final_residual))),
        max_error_bp=float(np.max(np.abs(final_residual))),
        elapsed=elapsed,
        evaluations=evaluations,
        condition=condition,
        rank=rank,
        singular_values=singular_values,
        right_singular_vectors=right_vectors,
        active_bounds=active_bounds,
    )
