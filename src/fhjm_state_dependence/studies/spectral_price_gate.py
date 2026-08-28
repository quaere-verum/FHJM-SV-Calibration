#!/usr/bin/env python3
"""Price-level degree, domain, time, and contour gate for the spectral oracle."""

from __future__ import annotations

import argparse
import json
import time
from itertools import pairwise
from pathlib import Path

import numpy as np

from fhjm_state_dependence.calibration.calibration import VEGA_FLOOR_FRACTION
from fhjm_state_dependence.calibration.scenarios import scenario
from fhjm_state_dependence.transform.fourier import FourierGrid, fourier_call_prices
from fhjm_state_dependence.transform.model import (
    Curve,
    Schedule,
    StructuralParameters,
    SwapSpec,
    initial_forward_and_annuity,
    prepare_coefficients,
)
from fhjm_state_dependence.transform.spectral_oracle import (
    SpectralSettings,
    estimate_log_vol_domain,
    solve_spectral_oracle,
)


def _complex_array(values: np.ndarray) -> list[list[float]]:
    return [[float(value.real), float(value.imag)] for value in values]


def _coefficients(name: str, swap: SwapSpec):
    experiment_structural, experiment_schedule = scenario(name)
    structural = StructuralParameters(
        experiment_structural.rate_mean_reversion,
        experiment_structural.kappa1,
        experiment_structural.kappa2,
        experiment_structural.theta,
        experiment_structural.initial_volatility,
    )
    schedule = Schedule(
        alpha=experiment_schedule.alpha,
        beta=experiment_schedule.beta,
        epsilon=experiment_schedule.epsilon,
        knot_times=experiment_schedule.knot_times,
    )
    coefficients = prepare_coefficients(
        swap=swap,
        curve=Curve(0.025),
        structural=structural,
        schedule=schedule,
        steps_per_year=96,
    )
    return structural, coefficients


def _price_set(
    *,
    forward: float,
    strikes: np.ndarray,
    phi: np.ndarray,
    weights: np.ndarray,
    baseline_mgf: np.ndarray,
    derivative_mgf: np.ndarray,
) -> dict[str, np.ndarray]:
    baseline = fourier_call_prices(
        forward=forward,
        strikes=strikes,
        mgf_values=baseline_mgf,
        phi=phi,
        weights=weights,
    )
    derivative = fourier_call_prices(
        forward=forward,
        strikes=strikes,
        mgf_values=derivative_mgf,
        phi=phi,
        weights=weights,
    )
    return {
        "baseline": baseline,
        "derivative": derivative,
        "corrected": baseline + derivative,
    }


def _normal_volatility_equivalent(
    price_difference: np.ndarray,
    *,
    forward: float,
    strikes: np.ndarray,
    expiry: float,
    standard_deviation: float,
) -> np.ndarray:
    d = (forward - strikes) / standard_deviation
    vegas = (
        np.sqrt(expiry)
        * np.exp(-0.5 * d * d)
        / np.sqrt(2.0 * np.pi)
    )
    atm_vega = np.sqrt(expiry) / np.sqrt(2.0 * np.pi)
    floored_vegas = np.maximum(vegas, VEGA_FLOOR_FRACTION * atm_vega)
    return price_difference / floored_vegas / 1.0e-4


def run(
    name: str,
    swap: SwapSpec,
    *,
    positive_nodes: int,
    time_steps_per_year: int,
    seed: int,
) -> dict[str, object]:
    structural, coefficients = _coefficients(name, swap)
    domain = estimate_log_vol_domain(
        coefficients,
        paths=8192,
        steps_per_year=96,
        quantile_probability=5.0e-4,
        safety_margin=0.75,
        seed=seed,
    )
    low = domain.log_sigma_minimum
    high = domain.log_sigma_maximum
    configurations = {
        "reference": SpectralSettings(
            low - 1.0,
            high + 1.0,
            81,
            time_steps_per_year,
            "xy",
        ),
        "degree_73": SpectralSettings(
            low - 1.0,
            high + 1.0,
            73,
            time_steps_per_year,
            "xy",
        ),
        "domain_plus_half": SpectralSettings(
            low - 0.5,
            high + 0.5,
            81,
            time_steps_per_year,
            "xy",
        ),
        "time_comparison": SpectralSettings(
            low - 1.0,
            high + 1.0,
            81,
            max(64, round(2.0 * time_steps_per_year / 3.0)),
            "xy",
        ),
    }
    grid = FourierGrid(
        damping=0.5,
        transformed_step=0.10,
        negative_nodes=35,
        positive_nodes=positive_nodes,
    )
    transformed_nodes, phi, weights = grid.nodes()
    transforms: dict[str, dict[str, np.ndarray]] = {}
    started = time.perf_counter()
    for configuration_name, settings in configurations.items():
        baseline: list[complex] = []
        derivative: list[complex] = []
        for node_index, argument in enumerate(phi):
            result = solve_spectral_oracle(
                coefficients,
                complex(argument),
                settings=settings,
            )
            baseline.append(result.baseline_mgf)
            derivative.append(result.derivative_mgf)
            print(
                f"{name} {swap.name} {configuration_name}: "
                f"node {node_index + 1}/{phi.size}, u={argument.imag:.6g}",
                flush=True,
            )
        transforms[configuration_name] = {
            "baseline": np.asarray(baseline),
            "derivative": np.asarray(derivative),
        }

    forward, _ = initial_forward_and_annuity(
        swap=swap,
        curve=Curve(0.025),
        structural=structural,
    )
    standard_deviation = float(
        np.sqrt(
            np.trapezoid(
                (coefficients.mean_sigma * coefficients.loading_0) ** 2,
                coefficients.times,
            )
        )
    )
    moneyness = np.asarray([-2.0, -1.0, 0.0, 1.0, 2.0])
    strikes = forward + moneyness * standard_deviation
    prices = {
        configuration_name: _price_set(
            forward=forward,
            strikes=strikes,
            phi=phi,
            weights=weights,
            baseline_mgf=values["baseline"],
            derivative_mgf=values["derivative"],
        )
        for configuration_name, values in transforms.items()
    }
    reference = prices["reference"]
    comparison_bp: dict[str, dict[str, float]] = {}
    for configuration_name in ("degree_73", "domain_plus_half", "time_comparison"):
        comparison_bp[configuration_name] = {}
        for component in ("baseline", "derivative", "corrected"):
            difference_bp = _normal_volatility_equivalent(
                prices[configuration_name][component] - reference[component],
                forward=forward,
                strikes=strikes,
                expiry=swap.expiry,
                standard_deviation=standard_deviation,
            )
            comparison_bp[configuration_name][component] = float(
                np.max(np.abs(difference_bp))
            )

    contour_sensitivity_bp: dict[str, float] = {}
    for retained_positive_nodes in range(max(2, positive_nodes - 3), positive_nodes):
        retained = 35 + retained_positive_nodes + 1
        truncated = _price_set(
            forward=forward,
            strikes=strikes,
            phi=phi[:retained],
            weights=weights[:retained],
            baseline_mgf=transforms["reference"]["baseline"][:retained],
            derivative_mgf=transforms["reference"]["derivative"][:retained],
        )
        difference_bp = _normal_volatility_equivalent(
            truncated["corrected"] - reference["corrected"],
            forward=forward,
            strikes=strikes,
            expiry=swap.expiry,
            standard_deviation=standard_deviation,
        )
        contour_sensitivity_bp[f"positive_{retained_positive_nodes}_to_{positive_nodes}"] = (
            float(np.max(np.abs(difference_bp)))
        )

    corrected = reference["corrected"]
    price_shape = {
        "minimum_call_price": float(np.min(corrected)),
        "maximum_call_increase": float(np.max(np.diff(corrected))),
        "minimum_call_convexity": float(np.min(np.diff(corrected, n=2))),
    }
    tolerance_bp = 0.01
    approximation_gate_values = [
        comparison_bp[name]["corrected"]
        for name in ("degree_73", "domain_plus_half", "time_comparison")
    ]
    contour_values = list(contour_sensitivity_bp.values())
    contour_refinements_decrease = all(
        finer <= coarser
        for coarser, finer in pairwise(contour_values)
    )
    final_contour_change_bp = contour_values[-1]
    internal_refinement_gate_passed = bool(
        max(approximation_gate_values) <= tolerance_bp
        and contour_refinements_decrease
        and final_contour_change_bp <= tolerance_bp
        and price_shape["minimum_call_price"] >= -1.0e-10
        and price_shape["maximum_call_increase"] <= 1.0e-10
        and price_shape["minimum_call_convexity"] >= -1.0e-10
    )
    return {
        "scenario": name,
        "swap": swap.__dict__,
        "forward": forward,
        "standard_deviation_proxy": standard_deviation,
        "moneyness": moneyness.tolist(),
        "strikes": strikes.tolist(),
        "domain_estimate": domain.__dict__,
        "configurations": {
            name: settings.__dict__ for name, settings in configurations.items()
        },
        "fourier_grid": {
            "settings": grid.__dict__,
            "transformed_nodes": transformed_nodes.tolist(),
            "phi": _complex_array(phi),
            "weights": weights.tolist(),
        },
        "transforms": {
            name: {
                "baseline_mgf": _complex_array(values["baseline"]),
                "derivative_mgf": _complex_array(values["derivative"]),
            }
            for name, values in transforms.items()
        },
        "prices": {
            name: {component: values.tolist() for component, values in result.items()}
            for name, result in prices.items()
        },
        "maximum_normal_volatility_equivalent_difference_bp": comparison_bp,
        "contour_sensitivity_bp": contour_sensitivity_bp,
        "contour_refinements_decrease": contour_refinements_decrease,
        "final_contour_change_bp": final_contour_change_bp,
        "price_shape": price_shape,
        "gate_tolerance_bp": tolerance_bp,
        "internal_refinement_gate_passed": internal_refinement_gate_passed,
        "gate_passed": False,
        "gate_status": "pending_transformed_step_refinement",
        "elapsed_seconds": time.perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario")
    parser.add_argument("--expiry", type=float, default=5.0)
    parser.add_argument("--tenor", type=float, default=10.0)
    parser.add_argument("--positive-nodes", type=int, default=22)
    parser.add_argument("--time-steps-per-year", type=int, default=192)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260826)
    arguments = parser.parse_args()
    swap = SwapSpec(
        f"{arguments.expiry:g}Yx{arguments.tenor:g}Y",
        arguments.expiry,
        arguments.tenor,
    )
    result = run(
        arguments.scenario,
        swap,
        positive_nodes=arguments.positive_nodes,
        time_steps_per_year=arguments.time_steps_per_year,
        seed=arguments.seed,
    )
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    output = arguments.output_dir / f"{arguments.scenario}_{swap.name}.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "gate_passed": result["gate_passed"],
                "gate_status": result["gate_status"],
                "maximum_normal_volatility_equivalent_difference_bp": result[
                    "maximum_normal_volatility_equivalent_difference_bp"
                ],
                "contour_sensitivity_bp": result["contour_sensitivity_bp"],
                "elapsed_seconds": result["elapsed_seconds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
