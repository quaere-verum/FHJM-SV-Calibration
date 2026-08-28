#!/usr/bin/env python3
"""Common-random-number error decomposition and gamma-one remainder audit."""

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
from fhjm_state_dependence.calibration.fourier import (
    FourierPanelPricer,
    LogVolatilityPDEPanelPricer,
)
from fhjm_state_dependence.calibration.model import (
    Curve,
    Schedule,
    StructuralParameters,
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
from fhjm_state_dependence.transform.batched_pde import BatchedPDESettings
from fhjm_state_dependence.transform.fourier import FourierGrid


def _antithetic_normals(paths: int, steps: int, seed: int):
    z0, z1 = sobol_normals(path_count=paths // 2, step_count=steps, seed=seed)
    return np.concatenate((z0, -z0)), np.concatenate((z1, -z1))


def run(
    name: str,
    *,
    paths: int,
    scrambles: int,
    steps_per_year: int,
    strike_steps_per_year: int,
    seed: int,
    pde_settings: BatchedPDESettings,
    fourier_grid: FourierGrid,
    structural_override: StructuralParameters | None = None,
    truth_override: Schedule | None = None,
    curve_override: Curve | None = None,
):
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
        steps_per_year=strike_steps_per_year,
        train_paths=256,
        validation_paths=512,
        seed=seed,
        train_moneyness=TRAIN_MONEYNESS,
        holdout_moneyness=HOLDOUT_MONEYNESS,
    )
    fourier = FourierPanelPricer(instruments, curve, structural)
    frozen_fourier = fourier.prices(truth, "frozen", "train")
    corrected_fourier = fourier.prices(truth, "corrected", "train")
    pde_pricer = LogVolatilityPDEPanelPricer(
        instruments,
        curve,
        structural,
        coefficient_steps_per_year=96,
        pde_settings=pde_settings,
        fourier_grid=fourier_grid,
    )
    frozen_pde = pde_pricer.prices(truth, "frozen", "train")
    corrected_pde = pde_pricer.prices(truth, "corrected", "train")
    offset = 0
    rows = []
    gamma_records = []
    loading_records = []
    for instrument_index, instrument in enumerate(instruments):
        strikes = instrument.train_strikes
        simulation_time_grid = np.linspace(
            0.0,
            instrument.swap.expiry,
            round(instrument.swap.expiry * steps_per_year) + 1,
        )
        width = strikes.size
        e_prices = frozen_fourier[offset : offset + width]
        f_prices = corrected_fourier[offset : offset + width]
        g0_prices = frozen_pde[offset : offset + width]
        g_prices = corrected_pde[offset : offset + width]
        offset += width
        replicates: dict[str, list[np.ndarray]] = {
            key: []
            for key in (
                "A",
                "B",
                "C",
                "D",
                "Q",
                "gamma_derivative",
                "gamma_remainder",
            )
        }
        gamma_scaling = {gamma: [] for gamma in (0.25, 0.125, 0.0625)}
        transform_remainder = []
        loading_statistics = []
        for replicate in range(scrambles):
            z0, z1 = _antithetic_normals(
                paths,
                simulation_time_grid.size - 1,
                seed + 1009 * replicate + 7919 * instrument_index,
            )
            arguments = {
                "swap": instrument.swap,
                "curve": curve,
                "structural": structural,
                "schedule": truth,
                "time_grid": simulation_time_grid,
                "normal_rate": z0,
                "normal_orthogonal": z1,
                "measure_mode": "frozen",
            }
            simulation_a = simulate_projected_swap_rate(
                **arguments,
                loading_mode="constant",
            )
            simulation_b = simulate_projected_swap_rate(
                **arguments,
                loading_mode="linear_xy",
            )
            simulation_c = simulate_projected_swap_rate(
                **arguments,
                loading_mode="exact",
                collect_coefficient_statistics=True,
            )
            simulation_q = simulate_projected_swap_rate(
                **arguments,
                loading_mode="quadratic",
            )
            simulation_d = simulate_projected_swap_rate(
                **(arguments | {"measure_mode": "exact"}),
                loading_mode="exact",
            )
            terminals = {
                "A": simulation_a.terminal_swap_rate,
                "B": simulation_b.terminal_swap_rate,
                "C": simulation_c.terminal_swap_rate,
                "D": simulation_d.terminal_swap_rate,
                "Q": simulation_q.terminal_swap_rate,
            }
            for key, terminal in terminals.items():
                replicates[key].append(call_prices_from_terminal(terminal, strikes))
            # The theorem's loading homotopy is state-linear.  Its pathwise
            # derivative is therefore B - A; C - B is a separate loading-Taylor
            # remainder and must not be mixed into the gamma-one remainder.
            delta = terminals["B"] - terminals["A"]
            derivative = np.mean(
                delta[:, None] * (terminals["A"][:, None] > strikes[None, :]),
                axis=0,
            )
            exact_increment = replicates["B"][-1] - replicates["A"][-1]
            replicates["gamma_derivative"].append(derivative)
            replicates["gamma_remainder"].append(exact_increment - derivative)
            for gamma, scaling_values in gamma_scaling.items():
                plus = call_prices_from_terminal(terminals["A"] + gamma * delta, strikes)
                minus = call_prices_from_terminal(terminals["A"] - gamma * delta, strikes)
                scaling_values.append((plus - minus) / (2.0 * gamma) - derivative)

            phi = -0.5 + 5.0j
            baseline_increment = terminals["A"] - instrument.forward
            m0 = np.mean(np.exp(-phi * baseline_increment))
            m1 = np.mean(np.exp(-phi * (baseline_increment + delta)))
            first = np.mean(-phi * delta * np.exp(-phi * baseline_increment))
            nodes, weights = np.polynomial.legendre.leggauss(12)
            gamma_nodes = 0.5 * (nodes + 1.0)
            gamma_weights = 0.5 * weights
            integral = sum(
                weight
                * (1.0 - gamma)
                * np.mean(
                    phi
                    * phi
                    * delta
                    * delta
                    * np.exp(-phi * (baseline_increment + gamma * delta))
                )
                for gamma, weight in zip(gamma_nodes, gamma_weights, strict=True)
            )
            transform_remainder.append(
                {
                    "direct": m1 - m0 - first,
                    "integral": integral,
                }
            )
            loading_statistics.append(simulation_c.coefficient_statistics)

        means = {key: np.mean(value, axis=0) for key, value in replicates.items()}
        ses = {
            key: np.std(value, axis=0, ddof=1) / np.sqrt(scrambles)
            for key, value in replicates.items()
        }
        target_vol = implied_bachelier_volatility_vector(
            instrument.forward,
            strikes,
            instrument.swap.expiry,
            means["D"],
        )
        vega = bachelier_vega(
            instrument.forward,
            strikes,
            instrument.swap.expiry,
            target_vol,
        )
        vega = np.maximum(
            vega,
            VEGA_FLOOR_FRACTION
            * vega[np.argmin(np.abs(strikes - instrument.forward))],
        )
        components = {
            "B_minus_A": means["B"] - means["A"],
            "C_minus_B": means["C"] - means["B"],
            "D_minus_C": means["D"] - means["C"],
            "F_minus_E": f_prices - e_prices,
            "G_minus_G0": g_prices - g0_prices,
            "G_minus_F_aligned": (
                (g_prices - g0_prices) - (f_prices - e_prices)
            ),
            "B_minus_F": (
                means["B"] - means["A"] - (f_prices - e_prices)
            ),
            "B_minus_G": (
                means["B"] - means["A"] - (g_prices - g0_prices)
            ),
            "raw_B_minus_F": means["B"] - f_prices,
            "raw_B_minus_G": means["B"] - g_prices,
            "A_minus_E": means["A"] - e_prices,
            "A_minus_G0": means["A"] - g0_prices,
            "C_minus_Q": means["C"] - means["Q"],
            "gamma_one_remainder": means["gamma_remainder"],
        }
        component_price_ses = {
            "B_minus_A": np.std(
                np.asarray(replicates["B"]) - np.asarray(replicates["A"]),
                axis=0,
                ddof=1,
            )
            / np.sqrt(scrambles),
            "C_minus_B": np.std(
                np.asarray(replicates["C"]) - np.asarray(replicates["B"]),
                axis=0,
                ddof=1,
            )
            / np.sqrt(scrambles),
            "D_minus_C": np.std(
                np.asarray(replicates["D"]) - np.asarray(replicates["C"]),
                axis=0,
                ddof=1,
            )
            / np.sqrt(scrambles),
            "C_minus_Q": np.std(
                np.asarray(replicates["C"]) - np.asarray(replicates["Q"]),
                axis=0,
                ddof=1,
            )
            / np.sqrt(scrambles),
            "gamma_one_remainder": ses["gamma_remainder"],
        }
        # F and G are deterministic, so the uncertainty of either aligned
        # residual is exactly the uncertainty of the common-path B-A estimate.
        component_price_ses["B_minus_F"] = component_price_ses["B_minus_A"]
        component_price_ses["B_minus_G"] = component_price_ses["B_minus_A"]
        for strike_index, strike in enumerate(strikes):
            row = {
                "scenario": name,
                "instrument": instrument.swap.name,
                "expiry": instrument.swap.expiry,
                "tenor": instrument.swap.tenor,
                "strike": strike,
                "forward": instrument.forward,
                "moneyness_sd": TRAIN_MONEYNESS[strike_index],
                "target_normal_vol": target_vol[strike_index],
                "E_frozen_E1_price": e_prices[strike_index],
                "F_corrected_E1_price": f_prices[strike_index],
                "G0_frozen_PDE_price": g0_prices[strike_index],
                "G_corrected_PDE_price": g_prices[strike_index],
            }
            for component, values in components.items():
                row[f"{component}_price"] = values[strike_index]
                row[f"{component}_normal_vol_bp"] = (
                    values[strike_index] / vega[strike_index] / 1.0e-4
                )
            for component, price_se in component_price_ses.items():
                row[f"{component}_price_se"] = price_se[strike_index]
                row[f"{component}_normal_vol_bp_se"] = (
                    price_se[strike_index] / vega[strike_index] / 1.0e-4
                )
            rows.append(row)
        gamma_records.append(
            {
                "scenario": name,
                "instrument": instrument.swap.name,
                "central_difference_max_errors": {
                    str(gamma): float(np.max(np.abs(np.mean(values, axis=0))))
                    for gamma, values in gamma_scaling.items()
                },
                "gamma_one_remainder_max_price": float(
                    np.max(np.abs(means["gamma_remainder"]))
                ),
                "gamma_one_remainder_max_se": float(
                    np.max(ses["gamma_remainder"])
                ),
                "transform_integral_remainder_max_error": float(
                    np.max(
                        [abs(item["direct"] - item["integral"]) for item in transform_remainder]
                    )
                ),
            }
        )
        loading_records.append(
            {
                "scenario": name,
                "instrument": instrument.swap.name,
                **{
                    key: float(np.mean([item[key] for item in loading_statistics]))
                    for key in loading_statistics[0]
                },
            }
        )
        print(f"{name}: completed {instrument.swap.name}", flush=True)
    return pd.DataFrame(rows), {
        "scenario": name,
        "curve": curve.as_dict(),
        "paths_per_scramble": paths,
        "scrambles": scrambles,
        "steps_per_year": steps_per_year,
        "strike_steps_per_year": strike_steps_per_year,
        "pde_settings": pde_settings.__dict__,
        "fourier_grid": fourier_grid.__dict__,
        "gamma": gamma_records,
        "loading": loading_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--paths", type=int, default=32768)
    parser.add_argument("--scrambles", type=int, default=8)
    parser.add_argument("--steps-per-year", type=int, default=16)
    parser.add_argument("--strike-steps-per-year", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260826)
    parser.add_argument("--pde-log-minimum", type=float, default=-4.5)
    parser.add_argument("--pde-log-maximum", type=float, default=2.3)
    parser.add_argument("--pde-spatial-points", type=int, default=401)
    parser.add_argument("--pde-time-steps-per-year", type=int, default=128)
    parser.add_argument("--fourier-step", type=float, default=0.025)
    args = parser.parse_args()
    fourier_scale = 0.05 / args.fourier_step
    pde_settings = BatchedPDESettings(
        args.pde_log_minimum,
        args.pde_log_maximum,
        args.pde_spatial_points,
        args.pde_time_steps_per_year,
        "xy",
    )
    fourier_grid = FourierGrid(
        transformed_step=args.fourier_step,
        negative_nodes=round(70 * fourier_scale),
        positive_nodes=round(44 * fourier_scale),
    )
    frame, diagnostics = run(
        args.scenario,
        paths=args.paths,
        scrambles=args.scrambles,
        steps_per_year=args.steps_per_year,
        strike_steps_per_year=args.strike_steps_per_year,
        seed=args.seed,
        pde_settings=pde_settings,
        fourier_grid=fourier_grid,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / f"{args.scenario}.csv", index=False)
    (args.output_dir / f"{args.scenario}_diagnostics.json").write_text(
        json.dumps(_json_value(diagnostics), indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
