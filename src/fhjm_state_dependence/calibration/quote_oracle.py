"""Accuracy-controlled nonlinear Monte Carlo quote oracle.

The principal quote estimate combines a high-path coarse-grid mean with an
independent, common-path fine-minus-coarse time-discretization correction.  This
is a two-level Monte Carlo estimator: it preserves the low variance of the
existing randomized-QMC surface while removing its resolved time-step bias.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .calibration import VEGA_FLOOR_FRACTION, InstrumentExperiment, Surface
from .model import (
    Curve,
    Schedule,
    StructuralParameters,
    bachelier_vega,
    call_prices_from_terminal,
    implied_bachelier_volatility_vector,
    simulate_projected_swap_rate,
    sobol_normals,
)


@dataclass(frozen=True)
class QuoteReplicates:
    train_prices: np.ndarray
    holdout_prices: np.ndarray


def _antithetic_normals(
    *,
    paths: int,
    steps: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if paths < 4 or paths % 2:
        raise ValueError("paths must be even and at least four")
    half = paths // 2
    if half & (half - 1):
        raise ValueError("paths / 2 must be a power of two")
    rate, orthogonal = sobol_normals(
        path_count=half,
        step_count=steps,
        seed=seed,
    )
    return (
        np.concatenate((rate, -rate)),
        np.concatenate((orthogonal, -orthogonal)),
    )


def _coarsen_normals(normals: np.ndarray, ratio: int) -> np.ndarray:
    values = np.asarray(normals, dtype=float)
    if ratio < 1 or values.shape[1] % ratio:
        raise ValueError("ratio must divide the fine step count")
    if ratio == 1:
        return values
    return values.reshape(values.shape[0], -1, ratio).sum(axis=2) / np.sqrt(ratio)


def _surface_from_prices(
    instruments: tuple[InstrumentExperiment, ...],
    prices: np.ndarray,
    strike_kind: str,
) -> Surface:
    blocks = np.asarray(prices, dtype=float)
    vols: list[np.ndarray] = []
    vegas: list[np.ndarray] = []
    slices: list[slice] = []
    offset = 0
    for instrument in instruments:
        strikes = (
            instrument.train_strikes
            if strike_kind == "train"
            else instrument.holdout_strikes
        )
        width = strikes.size
        block = blocks[offset : offset + width]
        vol = implied_bachelier_volatility_vector(
            instrument.forward,
            strikes,
            instrument.swap.expiry,
            block,
        )
        vega = bachelier_vega(
            instrument.forward,
            strikes,
            instrument.swap.expiry,
            np.maximum(vol, 1.0e-8),
        )
        atm = int(np.argmin(np.abs(strikes - instrument.forward)))
        vegas.append(np.maximum(vega, VEGA_FLOOR_FRACTION * vega[atm]))
        vols.append(vol)
        slices.append(slice(offset, offset + width))
        offset += width
    if offset != blocks.size:
        raise ValueError("Price vector does not align with the instrument panel")
    return Surface(
        blocks.copy(),
        np.concatenate(vols),
        np.concatenate(vegas),
        tuple(slices),
        strike_kind,
    )


def generate_quote_replicates(
    *,
    instruments: tuple[InstrumentExperiment, ...],
    curve: Curve,
    structural: StructuralParameters,
    schedule: Schedule,
    steps_per_year: int,
    paths: int,
    scrambles: int,
    seed: int,
) -> QuoteReplicates:
    """Generate exact-loading/exact-drift prices on one time grid."""

    train_replicates: list[np.ndarray] = []
    holdout_replicates: list[np.ndarray] = []
    for replicate in range(scrambles):
        train_blocks: list[np.ndarray] = []
        holdout_blocks: list[np.ndarray] = []
        for instrument_index, instrument in enumerate(instruments):
            steps = round(instrument.swap.expiry * steps_per_year)
            rate, orthogonal = _antithetic_normals(
                paths=paths,
                steps=steps,
                seed=seed + 1009 * replicate + 7919 * instrument_index,
            )
            simulation = simulate_projected_swap_rate(
                swap=instrument.swap,
                curve=curve,
                structural=structural,
                schedule=schedule,
                time_grid=np.linspace(0.0, instrument.swap.expiry, steps + 1),
                normal_rate=rate,
                normal_orthogonal=orthogonal,
                loading_mode="exact",
                measure_mode="exact",
            )
            train_blocks.append(
                call_prices_from_terminal(
                    simulation.terminal_swap_rate,
                    instrument.train_strikes,
                )
            )
            holdout_blocks.append(
                call_prices_from_terminal(
                    simulation.terminal_swap_rate,
                    instrument.holdout_strikes,
                )
            )
        train_replicates.append(np.concatenate(train_blocks))
        holdout_replicates.append(np.concatenate(holdout_blocks))
    return QuoteReplicates(
        train_prices=np.asarray(train_replicates),
        holdout_prices=np.asarray(holdout_replicates),
    )


def generate_control_difference_replicates(
    *,
    instruments: tuple[InstrumentExperiment, ...],
    curve: Curve,
    structural: StructuralParameters,
    schedule: Schedule,
    steps_per_year: int,
    paths: int,
    scrambles: int,
    seed: int,
) -> QuoteReplicates:
    """Generate exact-nonlinear minus frozen-baseline prices on common paths."""

    train_replicates: list[np.ndarray] = []
    holdout_replicates: list[np.ndarray] = []
    for replicate in range(scrambles):
        train_blocks: list[np.ndarray] = []
        holdout_blocks: list[np.ndarray] = []
        for instrument_index, instrument in enumerate(instruments):
            steps = round(instrument.swap.expiry * steps_per_year)
            rate, orthogonal = _antithetic_normals(
                paths=paths,
                steps=steps,
                seed=seed + 1009 * replicate + 7919 * instrument_index,
            )
            common = {
                "swap": instrument.swap,
                "curve": curve,
                "structural": structural,
                "schedule": schedule,
                "time_grid": np.linspace(0.0, instrument.swap.expiry, steps + 1),
                "normal_rate": rate,
                "normal_orthogonal": orthogonal,
            }
            frozen = simulate_projected_swap_rate(
                **common,
                loading_mode="constant",
                measure_mode="frozen",
            ).terminal_swap_rate
            exact = simulate_projected_swap_rate(
                **common,
                loading_mode="exact",
                measure_mode="exact",
            ).terminal_swap_rate
            train_blocks.append(
                call_prices_from_terminal(exact, instrument.train_strikes)
                - call_prices_from_terminal(frozen, instrument.train_strikes)
            )
            holdout_blocks.append(
                call_prices_from_terminal(exact, instrument.holdout_strikes)
                - call_prices_from_terminal(frozen, instrument.holdout_strikes)
            )
        train_replicates.append(np.concatenate(train_blocks))
        holdout_replicates.append(np.concatenate(holdout_blocks))
    return QuoteReplicates(
        train_prices=np.asarray(train_replicates),
        holdout_prices=np.asarray(holdout_replicates),
    )


def generate_control_time_correction_replicates(
    *,
    instruments: tuple[InstrumentExperiment, ...],
    curve: Curve,
    structural: StructuralParameters,
    schedule: Schedule,
    coarse_steps_per_year: int,
    richardson_steps_per_year: int,
    fine_steps_per_year: int,
    paths: int,
    scrambles: int,
    seed: int,
) -> QuoteReplicates:
    """Generate Richardson corrections for the nonlinear-minus-frozen control."""

    if not coarse_steps_per_year < richardson_steps_per_year < fine_steps_per_year:
        raise ValueError("Time levels must be strictly increasing")
    if fine_steps_per_year % coarse_steps_per_year:
        raise ValueError("fine_steps_per_year must be divisible by the coarse level")
    if fine_steps_per_year % richardson_steps_per_year:
        raise ValueError("fine_steps_per_year must be divisible by the Richardson level")
    coarse_ratio = fine_steps_per_year // coarse_steps_per_year
    richardson_ratio = fine_steps_per_year // richardson_steps_per_year
    train_replicates: list[np.ndarray] = []
    holdout_replicates: list[np.ndarray] = []
    for replicate in range(scrambles):
        train_blocks: list[np.ndarray] = []
        holdout_blocks: list[np.ndarray] = []
        for instrument_index, instrument in enumerate(instruments):
            fine_steps = round(instrument.swap.expiry * fine_steps_per_year)
            fine_rate, fine_orthogonal = _antithetic_normals(
                paths=paths,
                steps=fine_steps,
                seed=seed + 1009 * replicate + 7919 * instrument_index,
            )

            def difference(
                rate: np.ndarray,
                orthogonal: np.ndarray,
                *,
                instrument=instrument,
            ) -> tuple[np.ndarray, np.ndarray]:
                steps = rate.shape[1]
                common = {
                    "swap": instrument.swap,
                    "curve": curve,
                    "structural": structural,
                    "schedule": schedule,
                    "time_grid": np.linspace(
                        0.0,
                        instrument.swap.expiry,
                        steps + 1,
                    ),
                    "normal_rate": rate,
                    "normal_orthogonal": orthogonal,
                }
                frozen = simulate_projected_swap_rate(
                    **common,
                    loading_mode="constant",
                    measure_mode="frozen",
                ).terminal_swap_rate
                exact = simulate_projected_swap_rate(
                    **common,
                    loading_mode="exact",
                    measure_mode="exact",
                ).terminal_swap_rate
                return (
                    call_prices_from_terminal(exact, instrument.train_strikes)
                    - call_prices_from_terminal(frozen, instrument.train_strikes),
                    call_prices_from_terminal(exact, instrument.holdout_strikes)
                    - call_prices_from_terminal(frozen, instrument.holdout_strikes),
                )

            fine_train, fine_holdout = difference(fine_rate, fine_orthogonal)
            richardson_train, richardson_holdout = difference(
                _coarsen_normals(fine_rate, richardson_ratio),
                _coarsen_normals(fine_orthogonal, richardson_ratio),
            )
            coarse_train, coarse_holdout = difference(
                _coarsen_normals(fine_rate, coarse_ratio),
                _coarsen_normals(fine_orthogonal, coarse_ratio),
            )
            train_blocks.append(
                2.0 * fine_train - richardson_train - coarse_train
            )
            holdout_blocks.append(
                2.0 * fine_holdout - richardson_holdout - coarse_holdout
            )
        train_replicates.append(np.concatenate(train_blocks))
        holdout_replicates.append(np.concatenate(holdout_blocks))
    return QuoteReplicates(
        train_prices=np.asarray(train_replicates),
        holdout_prices=np.asarray(holdout_replicates),
    )


def generate_time_correction_replicates(
    *,
    instruments: tuple[InstrumentExperiment, ...],
    curve: Curve,
    structural: StructuralParameters,
    schedule: Schedule,
    coarse_steps_per_year: int,
    fine_steps_per_year: int,
    richardson_steps_per_year: int | None,
    paths: int,
    scrambles: int,
    seed: int,
) -> QuoteReplicates:
    """Generate paired fine-grid or Richardson-minus-coarse corrections."""

    if fine_steps_per_year % coarse_steps_per_year:
        raise ValueError("fine_steps_per_year must be divisible by coarse_steps_per_year")
    ratio = fine_steps_per_year // coarse_steps_per_year
    if richardson_steps_per_year is not None:
        if not coarse_steps_per_year < richardson_steps_per_year < fine_steps_per_year:
            raise ValueError("Richardson level must lie strictly between coarse and fine")
        if fine_steps_per_year % richardson_steps_per_year:
            raise ValueError("fine_steps_per_year must be divisible by the Richardson level")
        richardson_ratio = fine_steps_per_year // richardson_steps_per_year
    train_replicates: list[np.ndarray] = []
    holdout_replicates: list[np.ndarray] = []
    for replicate in range(scrambles):
        train_blocks: list[np.ndarray] = []
        holdout_blocks: list[np.ndarray] = []
        for instrument_index, instrument in enumerate(instruments):
            fine_steps = round(instrument.swap.expiry * fine_steps_per_year)
            coarse_steps = fine_steps // ratio
            fine_rate, fine_orthogonal = _antithetic_normals(
                paths=paths,
                steps=fine_steps,
                seed=seed + 1009 * replicate + 7919 * instrument_index,
            )
            common = {
                "swap": instrument.swap,
                "curve": curve,
                "structural": structural,
                "schedule": schedule,
                "loading_mode": "exact",
                "measure_mode": "exact",
            }
            fine = simulate_projected_swap_rate(
                **common,
                time_grid=np.linspace(0.0, instrument.swap.expiry, fine_steps + 1),
                normal_rate=fine_rate,
                normal_orthogonal=fine_orthogonal,
            ).terminal_swap_rate
            coarse = simulate_projected_swap_rate(
                **common,
                time_grid=np.linspace(0.0, instrument.swap.expiry, coarse_steps + 1),
                normal_rate=_coarsen_normals(fine_rate, ratio),
                normal_orthogonal=_coarsen_normals(fine_orthogonal, ratio),
            ).terminal_swap_rate
            train_fine = call_prices_from_terminal(fine, instrument.train_strikes)
            train_coarse = call_prices_from_terminal(coarse, instrument.train_strikes)
            holdout_fine = call_prices_from_terminal(fine, instrument.holdout_strikes)
            holdout_coarse = call_prices_from_terminal(
                coarse,
                instrument.holdout_strikes,
            )
            if richardson_steps_per_year is None:
                train_correction = train_fine - train_coarse
                holdout_correction = holdout_fine - holdout_coarse
            else:
                richardson_steps = fine_steps // richardson_ratio
                richardson = simulate_projected_swap_rate(
                    **common,
                    time_grid=np.linspace(
                        0.0,
                        instrument.swap.expiry,
                        richardson_steps + 1,
                    ),
                    normal_rate=_coarsen_normals(fine_rate, richardson_ratio),
                    normal_orthogonal=_coarsen_normals(
                        fine_orthogonal,
                        richardson_ratio,
                    ),
                ).terminal_swap_rate
                train_richardson = call_prices_from_terminal(
                    richardson,
                    instrument.train_strikes,
                )
                holdout_richardson = call_prices_from_terminal(
                    richardson,
                    instrument.holdout_strikes,
                )
                # First-order weak Richardson extrapolation: 2 P_h - P_2h.
                train_correction = 2.0 * train_fine - train_richardson - train_coarse
                holdout_correction = (
                    2.0 * holdout_fine - holdout_richardson - holdout_coarse
                )
            train_blocks.append(train_correction)
            holdout_blocks.append(holdout_correction)
        train_replicates.append(np.concatenate(train_blocks))
        holdout_replicates.append(np.concatenate(holdout_blocks))
    return QuoteReplicates(
        train_prices=np.asarray(train_replicates),
        holdout_prices=np.asarray(holdout_replicates),
    )


def _mean_standard_error(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or array.shape[0] < 2:
        raise ValueError("At least two aligned replicates are required")
    return np.mean(array, axis=0), np.std(array, axis=0, ddof=1) / np.sqrt(array.shape[0])


def multilevel_quote_oracle(
    *,
    instruments: tuple[InstrumentExperiment, ...],
    curve: Curve,
    structural: StructuralParameters,
    schedule: Schedule,
    coarse_steps_per_year: int,
    fine_steps_per_year: int,
    richardson_steps_per_year: int | None,
    base_paths: int,
    base_scrambles: int,
    correction_paths: int,
    correction_scrambles: int,
    seed: int,
) -> tuple[Surface, Surface, dict[str, object]]:
    """Return a two-level time-bias-corrected quote surface."""

    base = generate_quote_replicates(
        instruments=instruments,
        curve=curve,
        structural=structural,
        schedule=schedule,
        steps_per_year=coarse_steps_per_year,
        paths=base_paths,
        scrambles=base_scrambles,
        seed=seed,
    )
    correction = generate_time_correction_replicates(
        instruments=instruments,
        curve=curve,
        structural=structural,
        schedule=schedule,
        coarse_steps_per_year=coarse_steps_per_year,
        fine_steps_per_year=fine_steps_per_year,
        richardson_steps_per_year=richardson_steps_per_year,
        paths=correction_paths,
        scrambles=correction_scrambles,
        seed=seed + 104729,
    )
    base_train, base_train_se = _mean_standard_error(base.train_prices)
    base_holdout, base_holdout_se = _mean_standard_error(base.holdout_prices)
    correction_train, correction_train_se = _mean_standard_error(correction.train_prices)
    correction_holdout, correction_holdout_se = _mean_standard_error(
        correction.holdout_prices
    )
    train = _surface_from_prices(instruments, base_train + correction_train, "train")
    holdout = _surface_from_prices(
        instruments,
        base_holdout + correction_holdout,
        "holdout",
    )
    train_price_se = np.sqrt(base_train_se**2 + correction_train_se**2)
    holdout_price_se = np.sqrt(base_holdout_se**2 + correction_holdout_se**2)
    train_se_bp = train_price_se / train.vegas / 1.0e-4
    holdout_se_bp = holdout_price_se / holdout.vegas / 1.0e-4
    return train, holdout, {
        "estimator": (
            "coarse_mean_plus_independent_paired_fine_minus_coarse"
            if richardson_steps_per_year is None
            else "coarse_mean_plus_independent_paired_Richardson_minus_coarse"
        ),
        "coarse_steps_per_year": coarse_steps_per_year,
        "fine_steps_per_year": fine_steps_per_year,
        "richardson_steps_per_year": richardson_steps_per_year,
        "base_paths_per_scramble": base_paths,
        "base_scrambles": base_scrambles,
        "correction_paths_per_scramble": correction_paths,
        "correction_scrambles": correction_scrambles,
        "maximum_train_normal_vol_se_bp": float(np.max(train_se_bp)),
        "maximum_holdout_normal_vol_se_bp": float(np.max(holdout_se_bp)),
        "maximum_train_time_correction_normal_vol_bp": float(
            np.max(np.abs(correction_train / train.vegas / 1.0e-4))
        ),
        "maximum_holdout_time_correction_normal_vol_bp": float(
            np.max(np.abs(correction_holdout / holdout.vegas / 1.0e-4))
        ),
        "maximum_train_time_correction_se_bp": float(
            np.max(correction_train_se / train.vegas / 1.0e-4)
        ),
        "maximum_holdout_time_correction_se_bp": float(
            np.max(correction_holdout_se / holdout.vegas / 1.0e-4)
        ),
        "train_normal_vol_se_bp": train_se_bp,
        "holdout_normal_vol_se_bp": holdout_se_bp,
        "train_time_correction_normal_vol_bp": correction_train / train.vegas / 1.0e-4,
        "holdout_time_correction_normal_vol_bp": (
            correction_holdout / holdout.vegas / 1.0e-4
        ),
        "base_train_price_replicates": base.train_prices,
        "base_holdout_price_replicates": base.holdout_prices,
        "time_correction_train_price_replicates": correction.train_prices,
        "time_correction_holdout_price_replicates": correction.holdout_prices,
    }


def control_variate_multilevel_quote_oracle(
    *,
    instruments: tuple[InstrumentExperiment, ...],
    curve: Curve,
    structural: StructuralParameters,
    schedule: Schedule,
    frozen_train_prices: np.ndarray,
    frozen_holdout_prices: np.ndarray,
    coarse_steps_per_year: int,
    richardson_steps_per_year: int,
    fine_steps_per_year: int,
    base_paths: int,
    base_scrambles: int,
    correction_paths: int,
    correction_scrambles: int,
    seed: int,
) -> tuple[Surface, Surface, dict[str, object]]:
    """Estimate exact nonlinear quotes around a deterministic frozen PDE control."""

    base = generate_control_difference_replicates(
        instruments=instruments,
        curve=curve,
        structural=structural,
        schedule=schedule,
        steps_per_year=coarse_steps_per_year,
        paths=base_paths,
        scrambles=base_scrambles,
        seed=seed,
    )
    correction = generate_control_time_correction_replicates(
        instruments=instruments,
        curve=curve,
        structural=structural,
        schedule=schedule,
        coarse_steps_per_year=coarse_steps_per_year,
        richardson_steps_per_year=richardson_steps_per_year,
        fine_steps_per_year=fine_steps_per_year,
        paths=correction_paths,
        scrambles=correction_scrambles,
        seed=seed + 104729,
    )
    base_train, base_train_se = _mean_standard_error(base.train_prices)
    base_holdout, base_holdout_se = _mean_standard_error(base.holdout_prices)
    correction_train, correction_train_se = _mean_standard_error(correction.train_prices)
    correction_holdout, correction_holdout_se = _mean_standard_error(
        correction.holdout_prices
    )
    train = _surface_from_prices(
        instruments,
        np.asarray(frozen_train_prices) + base_train + correction_train,
        "train",
    )
    holdout = _surface_from_prices(
        instruments,
        np.asarray(frozen_holdout_prices) + base_holdout + correction_holdout,
        "holdout",
    )
    train_price_se = np.sqrt(base_train_se**2 + correction_train_se**2)
    holdout_price_se = np.sqrt(base_holdout_se**2 + correction_holdout_se**2)
    train_se_bp = train_price_se / train.vegas / 1.0e-4
    holdout_se_bp = holdout_price_se / holdout.vegas / 1.0e-4
    total_train_difference = base_train + correction_train
    total_holdout_difference = base_holdout + correction_holdout
    return train, holdout, {
        "estimator": (
            "exact_frozen_PDE_plus_common_path_nonlinear_minus_frozen_"
            "plus_Richardson_time_correction"
        ),
        "coarse_steps_per_year": coarse_steps_per_year,
        "richardson_steps_per_year": richardson_steps_per_year,
        "fine_steps_per_year": fine_steps_per_year,
        "base_paths_per_scramble": base_paths,
        "base_scrambles": base_scrambles,
        "correction_paths_per_scramble": correction_paths,
        "correction_scrambles": correction_scrambles,
        "maximum_train_normal_vol_se_bp": float(np.max(train_se_bp)),
        "maximum_holdout_normal_vol_se_bp": float(np.max(holdout_se_bp)),
        "maximum_train_total_difference_normal_vol_bp": float(
            np.max(np.abs(total_train_difference / train.vegas / 1.0e-4))
        ),
        "maximum_holdout_total_difference_normal_vol_bp": float(
            np.max(np.abs(total_holdout_difference / holdout.vegas / 1.0e-4))
        ),
        "maximum_train_time_correction_normal_vol_bp": float(
            np.max(np.abs(correction_train / train.vegas / 1.0e-4))
        ),
        "maximum_holdout_time_correction_normal_vol_bp": float(
            np.max(np.abs(correction_holdout / holdout.vegas / 1.0e-4))
        ),
        "maximum_train_time_correction_se_bp": float(
            np.max(correction_train_se / train.vegas / 1.0e-4)
        ),
        "maximum_holdout_time_correction_se_bp": float(
            np.max(correction_holdout_se / holdout.vegas / 1.0e-4)
        ),
        "train_normal_vol_se_bp": train_se_bp,
        "holdout_normal_vol_se_bp": holdout_se_bp,
        "train_total_difference_normal_vol_bp": (
            total_train_difference / train.vegas / 1.0e-4
        ),
        "holdout_total_difference_normal_vol_bp": (
            total_holdout_difference / holdout.vegas / 1.0e-4
        ),
        "train_time_correction_normal_vol_bp": correction_train / train.vegas / 1.0e-4,
        "holdout_time_correction_normal_vol_bp": (
            correction_holdout / holdout.vegas / 1.0e-4
        ),
        "control_difference_train_price_replicates": base.train_prices,
        "control_difference_holdout_price_replicates": base.holdout_prices,
        "time_correction_train_price_replicates": correction.train_prices,
        "time_correction_holdout_price_replicates": correction.holdout_prices,
    }
