#!/usr/bin/env python3
"""Resolve the small-gamma call-price remainder on a useful scaling range."""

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
    bachelier_vega,
    call_prices_from_terminal,
    implied_bachelier_volatility_vector,
    simulate_projected_swap_rate,
)
from fhjm_state_dependence.studies.error_decomposition import _antithetic_normals
from fhjm_state_dependence.studies.ordinary_calibration import (
    HOLDOUT_MONEYNESS,
    SWAPS,
    TRAIN_MONEYNESS,
    _json_value,
    scenario,
)

GAMMAS = (1.0, 0.5, 0.25, 0.125)


def _standard_error(values: np.ndarray) -> np.ndarray:
    return np.std(values, axis=0, ddof=1) / np.sqrt(values.shape[0])


def run(
    name: str,
    *,
    paths: int,
    scrambles: int,
    steps_per_year: int,
    strike_steps_per_year: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    structural, truth = scenario(name)
    curve = Curve(0.025)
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
    rows: list[dict[str, object]] = []
    instrument_diagnostics: list[dict[str, object]] = []
    for instrument_index, instrument in enumerate(instruments):
        strikes = instrument.train_strikes
        time_grid = np.linspace(
            0.0,
            instrument.swap.expiry,
            round(instrument.swap.expiry * steps_per_year) + 1,
        )
        terminal_prices: list[np.ndarray] = []
        one_sided = {gamma: [] for gamma in GAMMAS}
        central = {gamma: [] for gamma in GAMMAS}
        for replicate in range(scrambles):
            normal_rate, normal_orthogonal = _antithetic_normals(
                paths,
                time_grid.size - 1,
                seed + 1009 * replicate + 7919 * instrument_index,
            )
            arguments = {
                "swap": instrument.swap,
                "curve": curve,
                "structural": structural,
                "schedule": truth,
                "time_grid": time_grid,
                "normal_rate": normal_rate,
                "normal_orthogonal": normal_orthogonal,
                "measure_mode": "frozen",
            }
            terminal_a = simulate_projected_swap_rate(
                **arguments,
                loading_mode="constant",
            ).terminal_swap_rate
            terminal_b = simulate_projected_swap_rate(
                **arguments,
                loading_mode="linear_xy",
            ).terminal_swap_rate
            delta = terminal_b - terminal_a
            price_a = call_prices_from_terminal(terminal_a, strikes)
            price_b = call_prices_from_terminal(terminal_b, strikes)
            derivative = np.mean(
                delta[:, None] * (terminal_a[:, None] > strikes[None, :]),
                axis=0,
            )
            terminal_prices.append(price_b)
            for gamma in GAMMAS:
                plus = call_prices_from_terminal(terminal_a + gamma * delta, strikes)
                minus = call_prices_from_terminal(terminal_a - gamma * delta, strikes)
                one_sided[gamma].append(plus - price_a - gamma * derivative)
                central[gamma].append((plus - minus) / (2.0 * gamma) - derivative)
        target_prices = np.mean(np.asarray(terminal_prices), axis=0)
        target_vols = implied_bachelier_volatility_vector(
            instrument.forward,
            strikes,
            instrument.swap.expiry,
            target_prices,
        )
        vegas = bachelier_vega(
            instrument.forward,
            strikes,
            instrument.swap.expiry,
            target_vols,
        )
        atm = int(np.argmin(np.abs(strikes - instrument.forward)))
        vegas = np.maximum(vegas, VEGA_FLOOR_FRACTION * vegas[atm])
        scaling_records: list[dict[str, object]] = []
        for gamma in GAMMAS:
            remainder_array = np.asarray(one_sided[gamma])
            central_array = np.asarray(central[gamma])
            remainder_mean_bp = np.mean(remainder_array, axis=0) / vegas / 1.0e-4
            remainder_se_bp = _standard_error(remainder_array) / vegas / 1.0e-4
            central_mean_bp = np.mean(central_array, axis=0) / vegas / 1.0e-4
            central_se_bp = _standard_error(central_array) / vegas / 1.0e-4
            rms_remainder = float(np.sqrt(np.mean(remainder_mean_bp**2)))
            rms_remainder_se = float(np.sqrt(np.mean(remainder_se_bp**2)))
            scaling_records.append(
                {
                    "gamma": gamma,
                    "one_sided_remainder_rms_bp": rms_remainder,
                    "one_sided_remainder_rms_se_bp": rms_remainder_se,
                    "one_sided_remainder_maximum_absolute_bp": float(
                        np.max(np.abs(remainder_mean_bp))
                    ),
                    "one_sided_remainder_maximum_se_bp": float(np.max(remainder_se_bp)),
                    "remainder_rms_divided_by_gamma_squared_bp": (
                        rms_remainder / gamma**2
                    ),
                    "central_derivative_error_rms_bp": float(
                        np.sqrt(np.mean(central_mean_bp**2))
                    ),
                    "central_derivative_error_rms_se_bp": float(
                        np.sqrt(np.mean(central_se_bp**2))
                    ),
                    "remainder_resolved_at_two_se": (
                        rms_remainder > 2.0 * rms_remainder_se
                    ),
                }
            )
            for strike_index, strike in enumerate(strikes):
                rows.append(
                    {
                        "scenario": name,
                        "instrument": instrument.swap.name,
                        "strike": strike,
                        "moneyness_sd": TRAIN_MONEYNESS[strike_index],
                        "gamma": gamma,
                        "one_sided_remainder_normal_vol_bp": remainder_mean_bp[
                            strike_index
                        ],
                        "one_sided_remainder_normal_vol_bp_se": remainder_se_bp[
                            strike_index
                        ],
                        "one_sided_remainder_over_gamma_squared_bp": (
                            remainder_mean_bp[strike_index] / gamma**2
                        ),
                        "central_derivative_error_normal_vol_bp": central_mean_bp[
                            strike_index
                        ],
                        "central_derivative_error_normal_vol_bp_se": central_se_bp[
                            strike_index
                        ],
                    }
                )
        resolved = [
            item for item in scaling_records if item["remainder_resolved_at_two_se"]
        ]
        slope = None
        if len(resolved) >= 3:
            slope = float(
                np.polyfit(
                    np.log([item["gamma"] for item in resolved]),
                    np.log([item["one_sided_remainder_rms_bp"] for item in resolved]),
                    1,
                )[0]
            )
        instrument_diagnostics.append(
            {
                "instrument": instrument.swap.name,
                "scaling": scaling_records,
                "resolved_gamma_count": len(resolved),
                "resolved_log_log_slope": slope,
                "quadratic_scaling_demonstrated": (
                    slope is not None and 1.5 <= slope <= 2.5
                ),
            }
        )
        print(f"{name}: completed gamma scaling for {instrument.swap.name}", flush=True)
    return pd.DataFrame(rows), {
        "phase": 5,
        "scenario": name,
        "paths_per_scramble": paths,
        "scrambles": scrambles,
        "steps_per_year": steps_per_year,
        "strike_steps_per_year": strike_steps_per_year,
        "gammas": GAMMAS,
        "instruments": instrument_diagnostics,
        "gate_passed": all(
            item["quadratic_scaling_demonstrated"] for item in instrument_diagnostics
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--paths", type=int, default=32768)
    parser.add_argument("--scrambles", type=int, default=8)
    parser.add_argument("--steps-per-year", type=int, default=128)
    parser.add_argument("--strike-steps-per-year", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260826)
    arguments = parser.parse_args()
    frame, diagnostics = run(
        arguments.scenario,
        paths=arguments.paths,
        scrambles=arguments.scrambles,
        steps_per_year=arguments.steps_per_year,
        strike_steps_per_year=arguments.strike_steps_per_year,
        seed=arguments.seed,
    )
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        arguments.output_dir / f"{arguments.scenario}_gamma_scaling.csv",
        index=False,
    )
    (arguments.output_dir / f"{arguments.scenario}_gamma_scaling.json").write_text(
        json.dumps(_json_value(diagnostics), indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
