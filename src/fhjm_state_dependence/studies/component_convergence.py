#!/usr/bin/env python3
"""Nested time-step convergence for every Monte Carlo decomposition component."""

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
from fhjm_state_dependence.calibration.model import (
    Curve,
    Schedule,
    StructuralParameters,
    bachelier_vega,
    call_prices_from_terminal,
    implied_bachelier_volatility_vector,
    simulate_projected_swap_rate,
)
from fhjm_state_dependence.studies.baseline_convergence import (
    _standard_error,
    coarsen_normals,
    nested_antithetic_normals,
)
from fhjm_state_dependence.studies.ordinary_calibration import (
    HOLDOUT_MONEYNESS,
    SWAPS,
    TRAIN_MONEYNESS,
    _json_value,
    scenario,
)

COMPONENTS = (
    "A",
    "B_minus_A",
    "C_minus_B",
    "D_minus_C",
    "linear_gamma_derivative",
    "linear_gamma_remainder",
)


def run(
    name: str,
    *,
    paths: int,
    scrambles: int,
    levels: tuple[int, ...],
    seed: int,
    structural_override: StructuralParameters | None = None,
    truth_override: Schedule | None = None,
    curve_override: Curve | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    if len(levels) < 2 or tuple(sorted(set(levels))) != levels:
        raise ValueError("levels must be strictly increasing")
    finest = levels[-1]
    if any(finest % level for level in levels):
        raise ValueError("every level must divide the finest level")
    default_structural, default_truth = (
        scenario(name)
        if structural_override is None or truth_override is None
        else (structural_override, truth_override)
    )
    structural = structural_override or default_structural
    truth = truth_override or default_truth
    curve = curve_override or Curve(0.025)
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
    rows: list[dict[str, object]] = []
    diagnostics: list[dict[str, object]] = []
    for instrument_index, instrument in enumerate(instruments):
        strikes = instrument.train_strikes
        fine_step_count = round(instrument.swap.expiry * finest)
        replicate_values = {
            level: {component: [] for component in COMPONENTS} for level in levels
        }
        for replicate in range(scrambles):
            fine_rate, fine_orthogonal = nested_antithetic_normals(
                paths=paths,
                fine_steps=fine_step_count,
                seed=seed + 1009 * replicate + 7919 * instrument_index,
            )
            for level in levels:
                step_count = round(instrument.swap.expiry * level)
                ratio = fine_step_count // step_count
                arguments = {
                    "swap": instrument.swap,
                    "curve": curve,
                    "structural": structural,
                    "schedule": truth,
                    "time_grid": np.linspace(
                        0.0,
                        instrument.swap.expiry,
                        step_count + 1,
                    ),
                    "normal_rate": coarsen_normals(fine_rate, ratio),
                    "normal_orthogonal": coarsen_normals(fine_orthogonal, ratio),
                }
                terminal_a = simulate_projected_swap_rate(
                    **arguments,
                    loading_mode="constant",
                    measure_mode="frozen",
                ).terminal_swap_rate
                terminal_b = simulate_projected_swap_rate(
                    **arguments,
                    loading_mode="linear_xy",
                    measure_mode="frozen",
                ).terminal_swap_rate
                terminal_c = simulate_projected_swap_rate(
                    **arguments,
                    loading_mode="exact",
                    measure_mode="frozen",
                ).terminal_swap_rate
                terminal_d = simulate_projected_swap_rate(
                    **arguments,
                    loading_mode="exact",
                    measure_mode="exact",
                ).terminal_swap_rate
                prices = {
                    "A": call_prices_from_terminal(terminal_a, strikes),
                    "B": call_prices_from_terminal(terminal_b, strikes),
                    "C": call_prices_from_terminal(terminal_c, strikes),
                    "D": call_prices_from_terminal(terminal_d, strikes),
                }
                linear_increment = terminal_b - terminal_a
                gamma_derivative = np.mean(
                    linear_increment[:, None]
                    * (terminal_a[:, None] > strikes[None, :]),
                    axis=0,
                )
                values = {
                    "A": prices["A"],
                    "B_minus_A": prices["B"] - prices["A"],
                    "C_minus_B": prices["C"] - prices["B"],
                    "D_minus_C": prices["D"] - prices["C"],
                    "linear_gamma_derivative": gamma_derivative,
                    "linear_gamma_remainder": (
                        prices["B"] - prices["A"] - gamma_derivative
                    ),
                }
                for component, value in values.items():
                    replicate_values[level][component].append(value)
        arrays = {
            level: {
                component: np.asarray(values)
                for component, values in level_values.items()
            }
            for level, level_values in replicate_values.items()
        }
        finest_d = (
            arrays[finest]["A"]
            + arrays[finest]["B_minus_A"]
            + arrays[finest]["C_minus_B"]
            + arrays[finest]["D_minus_C"]
        )
        finest_d_mean = np.mean(finest_d, axis=0)
        target_vol = implied_bachelier_volatility_vector(
            instrument.forward,
            strikes,
            instrument.swap.expiry,
            finest_d_mean,
        )
        vegas = bachelier_vega(
            instrument.forward,
            strikes,
            instrument.swap.expiry,
            target_vol,
        )
        atm = int(np.argmin(np.abs(strikes - instrument.forward)))
        vegas = np.maximum(vegas, VEGA_FLOOR_FRACTION * vegas[atm])
        instrument_diagnostics: dict[str, object] = {"instrument": instrument.swap.name}
        for component in COMPONENTS:
            component_diagnostics: dict[str, object] = {}
            finest_array = arrays[finest][component]
            previous_array = arrays[levels[-2]][component]
            richardson_reference = 2.0 * finest_array - previous_array
            richardson_correction = richardson_reference - arrays[levels[0]][component]
            for level in levels:
                values = arrays[level][component]
                paired = values - finest_array
                mean = np.mean(values, axis=0)
                paired_mean = np.mean(paired, axis=0)
                paired_se = _standard_error(paired)
                for strike_index, strike in enumerate(strikes):
                    rows.append(
                        {
                            "scenario": name,
                            "instrument": instrument.swap.name,
                            "strike": float(strike),
                            "moneyness_sd": float(TRAIN_MONEYNESS[strike_index]),
                            "component": component,
                            "level_steps_per_year": level,
                            "component_price": mean[strike_index],
                            "component_price_se": _standard_error(values)[strike_index],
                            "component_normal_vol_bp": (
                                mean[strike_index] / vegas[strike_index] / 1.0e-4
                            ),
                            "paired_minus_finest_normal_vol_bp": (
                                paired_mean[strike_index]
                                / vegas[strike_index]
                                / 1.0e-4
                            ),
                            "paired_minus_finest_normal_vol_se_bp": (
                                paired_se[strike_index]
                                / vegas[strike_index]
                                / 1.0e-4
                            ),
                        }
                    )
                if level != finest:
                    component_diagnostics[str(level)] = {
                        "maximum_absolute_paired_minus_finest_normal_vol_bp": float(
                            np.max(np.abs(paired_mean / vegas / 1.0e-4))
                        ),
                        "maximum_paired_minus_finest_normal_vol_se_bp": float(
                            np.max(paired_se / vegas / 1.0e-4)
                        ),
                    }
            richardson_mean = np.mean(richardson_reference, axis=0)
            correction_mean = np.mean(richardson_correction, axis=0)
            correction_se = _standard_error(richardson_correction)
            component_diagnostics["richardson"] = {
                "previous_steps_per_year": levels[-2],
                "fine_steps_per_year": finest,
                "maximum_absolute_reference_normal_vol_bp": float(
                    np.max(np.abs(richardson_mean / vegas / 1.0e-4))
                ),
                "maximum_absolute_correction_from_coarsest_normal_vol_bp": float(
                    np.max(np.abs(correction_mean / vegas / 1.0e-4))
                ),
                "maximum_correction_from_coarsest_normal_vol_se_bp": float(
                    np.max(correction_se / vegas / 1.0e-4)
                ),
            }
            instrument_diagnostics[component] = component_diagnostics
        diagnostics.append(instrument_diagnostics)
        print(f"{name}: completed {instrument.swap.name}", flush=True)
    return pd.DataFrame(rows), {
        "scenario": name,
        "curve": curve.as_dict(),
        "paths_per_scramble": paths,
        "scrambles": scrambles,
        "levels_steps_per_year": list(levels),
        "diagnostics": diagnostics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--paths", type=int, default=8192)
    parser.add_argument("--scrambles", type=int, default=4)
    parser.add_argument("--levels", type=int, nargs="+", default=(16, 32, 64, 128))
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
    frame.to_csv(
        arguments.output_dir / f"{arguments.scenario}_component_convergence.csv",
        index=False,
    )
    (arguments.output_dir / f"{arguments.scenario}_component_convergence.json").write_text(
        json.dumps(_json_value(diagnostics), indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
