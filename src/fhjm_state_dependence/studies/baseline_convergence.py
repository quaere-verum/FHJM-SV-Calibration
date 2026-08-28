#!/usr/bin/env python3
"""Separate frozen Monte Carlo time bias from the frozen E1 approximation.

The Monte Carlo levels share Brownian paths: fine-grid increments are summed to
form every coarser grid.  This makes level differences much more precise than
differences between independently generated surfaces.  Fourier integration,
transform time stepping, and deterministic coefficient preparation are also
refined independently.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fhjm_state_dependence.calibration.calibration import (
    VEGA_FLOOR_FRACTION,
    build_instruments,
)
from fhjm_state_dependence.calibration.fourier import FourierPanelPricer
from fhjm_state_dependence.calibration.model import (
    Curve,
    bachelier_vega,
    call_prices_from_terminal,
    implied_bachelier_volatility_vector,
    simulate_projected_swap_rate,
    sobol_normals,
)
from fhjm_state_dependence.studies.ordinary_calibration import (
    HOLDOUT_MONEYNESS,
    SWAPS,
    TRAIN_MONEYNESS,
    _json_value,
    scenario,
)
from fhjm_state_dependence.transform.fourier import FourierGrid


def nested_antithetic_normals(
    *,
    paths: int,
    fine_steps: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return antithetic fine-grid Sobol normal draws."""

    if paths < 4 or paths % 2:
        raise ValueError("paths must be even and at least four")
    half = paths // 2
    if half & (half - 1):
        raise ValueError("paths / 2 must be a power of two")
    rate, orthogonal = sobol_normals(
        path_count=half,
        step_count=fine_steps,
        seed=seed,
    )
    return (
        np.concatenate((rate, -rate)),
        np.concatenate((orthogonal, -orthogonal)),
    )


def coarsen_normals(normals: np.ndarray, ratio: int) -> np.ndarray:
    """Aggregate standard normals into normalized coarse Brownian increments."""

    values = np.asarray(normals, dtype=float)
    if ratio < 1 or values.shape[1] % ratio:
        raise ValueError("ratio must divide the fine step count")
    if ratio == 1:
        return values
    return values.reshape(values.shape[0], -1, ratio).sum(axis=2) / np.sqrt(ratio)


def _standard_error(values: np.ndarray) -> np.ndarray:
    if values.shape[0] < 2:
        return np.full(values.shape[1:], np.nan)
    return np.std(values, axis=0, ddof=1) / np.sqrt(values.shape[0])


def run(
    name: str,
    *,
    paths: int,
    scrambles: int,
    levels: tuple[int, ...],
    seed: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    if len(levels) < 2 or tuple(sorted(set(levels))) != levels:
        raise ValueError("levels must be strictly increasing")
    finest = levels[-1]
    if any(finest % level for level in levels):
        raise ValueError("every level must divide the finest level")

    structural, truth = scenario(name)
    curve = Curve(0.025)
    # Reproduce the Phase-4 strike panel exactly; only the subsequent pricing
    # time grid is varied.
    instruments = build_instruments(
        swaps=SWAPS,
        curve=curve,
        structural=structural,
        true_schedule=truth,
        steps_per_year=16,
        train_paths=256,
        validation_paths=512,
        seed=seed,
        train_moneyness=TRAIN_MONEYNESS,
        holdout_moneyness=HOLDOUT_MONEYNESS,
    )
    standard_fourier = FourierPanelPricer(instruments, curve, structural)
    refined_fourier = FourierPanelPricer(
        instruments,
        curve,
        structural,
        coefficient_steps_per_year=96,
        transform_steps_per_year=192,
        polynomial_degree=6,
        fourier_grid=FourierGrid(
            transformed_step=0.025,
            negative_nodes=140,
            positive_nodes=88,
        ),
    )
    standard_prices = standard_fourier.prices(truth, "frozen", "train")
    refined_prices = refined_fourier.prices(truth, "frozen", "train")

    rows: list[dict[str, object]] = []
    diagnostics: list[dict[str, object]] = []
    offset = 0
    for instrument_index, instrument in enumerate(instruments):
        strikes = instrument.train_strikes
        width = strikes.size
        e_standard = standard_prices[offset : offset + width]
        e_refined = refined_prices[offset : offset + width]
        offset += width
        replicate_prices = {
            level: [] for level in levels
        }
        fine_step_count = round(instrument.swap.expiry * finest)
        for replicate in range(scrambles):
            fine_rate, fine_orthogonal = nested_antithetic_normals(
                paths=paths,
                fine_steps=fine_step_count,
                seed=seed + 1009 * replicate + 7919 * instrument_index,
            )
            for level in levels:
                step_count = round(instrument.swap.expiry * level)
                ratio = fine_step_count // step_count
                simulation = simulate_projected_swap_rate(
                    swap=instrument.swap,
                    curve=curve,
                    structural=structural,
                    schedule=truth,
                    time_grid=np.linspace(0.0, instrument.swap.expiry, step_count + 1),
                    normal_rate=coarsen_normals(fine_rate, ratio),
                    normal_orthogonal=coarsen_normals(fine_orthogonal, ratio),
                    loading_mode="constant",
                    measure_mode="frozen",
                )
                replicate_prices[level].append(
                    call_prices_from_terminal(simulation.terminal_swap_rate, strikes)
                )
        arrays = {level: np.asarray(values) for level, values in replicate_prices.items()}
        means = {level: np.mean(values, axis=0) for level, values in arrays.items()}
        ses = {level: _standard_error(values) for level, values in arrays.items()}
        finest_vol = implied_bachelier_volatility_vector(
            instrument.forward,
            strikes,
            instrument.swap.expiry,
            means[finest],
        )
        vegas = bachelier_vega(
            instrument.forward,
            strikes,
            instrument.swap.expiry,
            finest_vol,
        )
        atm = int(np.argmin(np.abs(strikes - instrument.forward)))
        vegas = np.maximum(vegas, VEGA_FLOOR_FRACTION * vegas[atm])

        previous = levels[-2]
        extrapolated_replicates = 2.0 * arrays[finest] - arrays[previous]
        extrapolated = np.mean(extrapolated_replicates, axis=0)
        extrapolated_se = _standard_error(extrapolated_replicates)
        for strike_index, strike in enumerate(strikes):
            for level in levels:
                paired = arrays[level] - arrays[finest]
                rows.append(
                    {
                        "scenario": name,
                        "instrument": instrument.swap.name,
                        "strike": float(strike),
                        "moneyness_sd": float(TRAIN_MONEYNESS[strike_index]),
                        "level_steps_per_year": level,
                        "mc_price": means[level][strike_index],
                        "mc_price_se": ses[level][strike_index],
                        "mc_normal_vol_se_bp": (
                            ses[level][strike_index] / vegas[strike_index] / 1.0e-4
                        ),
                        "paired_minus_finest_price": np.mean(paired, axis=0)[strike_index],
                        "paired_minus_finest_price_se": _standard_error(paired)[strike_index],
                        "paired_minus_finest_normal_vol_se_bp": (
                            _standard_error(paired)[strike_index]
                            / vegas[strike_index]
                            / 1.0e-4
                        ),
                        "standard_fourier_price": e_standard[strike_index],
                        "refined_fourier_price": e_refined[strike_index],
                        "mc_minus_refined_fourier_normal_vol_bp": (
                            (means[level][strike_index] - e_refined[strike_index])
                            / vegas[strike_index]
                            / 1.0e-4
                        ),
                        "paired_minus_finest_normal_vol_bp": (
                            np.mean(paired, axis=0)[strike_index]
                            / vegas[strike_index]
                            / 1.0e-4
                        ),
                        "fourier_refinement_normal_vol_bp": (
                            (e_standard[strike_index] - e_refined[strike_index])
                            / vegas[strike_index]
                            / 1.0e-4
                        ),
                        "richardson_mc_price": extrapolated[strike_index],
                        "richardson_mc_price_se": extrapolated_se[strike_index],
                        "richardson_normal_vol_se_bp": (
                            extrapolated_se[strike_index]
                            / vegas[strike_index]
                            / 1.0e-4
                        ),
                        "richardson_minus_refined_fourier_normal_vol_bp": (
                            (extrapolated[strike_index] - e_refined[strike_index])
                            / vegas[strike_index]
                            / 1.0e-4
                        ),
                    }
                )
        diagnostics.append(
            {
                "instrument": instrument.swap.name,
                "maximum_absolute_fourier_refinement_normal_vol_bp": float(
                    np.max(np.abs((e_standard - e_refined) / vegas / 1.0e-4))
                ),
                "maximum_absolute_mc_minus_refined_fourier_normal_vol_bp": {
                    str(level): float(
                        np.max(np.abs((means[level] - e_refined) / vegas / 1.0e-4))
                    )
                    for level in levels
                },
                "maximum_absolute_paired_minus_finest_normal_vol_bp": {
                    str(level): float(
                        np.max(np.abs((means[level] - means[finest]) / vegas / 1.0e-4))
                    )
                    for level in levels[:-1]
                },
                "maximum_mc_normal_vol_se_bp": {
                    str(level): float(np.max(ses[level] / vegas / 1.0e-4))
                    for level in levels
                },
                "maximum_paired_minus_finest_normal_vol_se_bp": {
                    str(level): float(
                        np.max(_standard_error(arrays[level] - arrays[finest]) / vegas / 1.0e-4)
                    )
                    for level in levels[:-1]
                },
                "maximum_richardson_normal_vol_se_bp": float(
                    np.max(extrapolated_se / vegas / 1.0e-4)
                ),
                "maximum_absolute_richardson_minus_refined_fourier_normal_vol_bp": float(
                    np.max(np.abs((extrapolated - e_refined) / vegas / 1.0e-4))
                ),
            }
        )
        print(f"{name}: completed {instrument.swap.name}", flush=True)
    return pd.DataFrame(rows), {
        "scenario": name,
        "paths_per_scramble": paths,
        "scrambles": scrambles,
        "levels_steps_per_year": list(levels),
        "diagnostics": diagnostics,
        "interpretation": (
            "Richardson values assume first-order weak convergence and are diagnostic; "
            "the paired level sequence is the primary time-discretization evidence."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--paths", type=int, default=32768)
    parser.add_argument("--scrambles", type=int, default=8)
    parser.add_argument("--levels", type=int, nargs="+", default=(8, 16, 32, 64))
    parser.add_argument("--seed", type=int, default=20260826)
    arguments = parser.parse_args()
    frame, diagnostics = run(
        arguments.scenario,
        paths=arguments.paths,
        scrambles=arguments.scrambles,
        levels=tuple(arguments.levels),
        seed=arguments.seed,
    )
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(arguments.output_dir / f"{arguments.scenario}_baseline_convergence.csv", index=False)
    (arguments.output_dir / f"{arguments.scenario}_baseline_convergence.json").write_text(
        json.dumps(_json_value(diagnostics), indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
