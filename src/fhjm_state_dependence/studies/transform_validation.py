#!/usr/bin/env python3
"""Run layered numerical validation of the first-order loading transform."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from fhjm_state_dependence.transform.fourier import FourierGrid, fourier_call_prices
from fhjm_state_dependence.transform.model import (
    Curve,
    Schedule,
    StructuralParameters,
    SwapSpec,
    initial_forward_and_annuity,
    prepare_coefficients,
)
from fhjm_state_dependence.transform.monte_carlo import (
    simulate_path_functionals,
    sobol_normals,
)
from fhjm_state_dependence.transform.pde_oracle import (
    PDEOracleSettings,
    solve_pde_oracle,
)
from fhjm_state_dependence.transform.transform import TransformSettings, solve_transform

RESULTS = Path("outputs/run/raw/transform")


def complex_record(value: complex) -> dict[str, float]:
    return {"real": float(value.real), "imag": float(value.imag), "absolute": float(abs(value))}


def scenario(name: str):
    if name == "baseline":
        return (
            StructuralParameters(0.06, 0.25, 0.40, 1.0, 1.0),
            Schedule(np.asarray([0.012]), np.asarray([-0.20]), np.asarray([0.30]), np.asarray([])),
        )
    if name == "stress":
        return (
            StructuralParameters(0.025, 0.10, 0.25, 1.0, 1.0),
            Schedule(np.asarray([0.018]), np.asarray([-0.30]), np.asarray([0.35]), np.asarray([])),
        )
    raise ValueError(name)


def run_transform_case(name: str, swap: SwapSpec, frequencies: list[float], mc_replicates: int) -> dict:
    structural, schedule = scenario(name)
    curve = Curve(0.025)
    coefficients = prepare_coefficients(
        swap=swap,
        curve=curve,
        structural=structural,
        schedule=schedule,
        steps_per_year=24,
    )
    arguments = np.asarray([-0.5 + 1j * frequency for frequency in frequencies])

    # Common-random-number pathwise derivative oracle.
    replicate_baseline = []
    replicate_derivative = []
    replicate_full = []
    path_sets = []
    for replicate in range(mc_replicates):
        z0, z1 = sobol_normals(
            path_count=8192,
            step_count=coefficients.times.size - 1,
            seed=20260825 + 1009 * int(swap.expiry) + 7919 * replicate + (0 if name == "baseline" else 101),
        )
        paths = simulate_path_functionals(
            coefficients,
            normal_rate=z0,
            normal_orthogonal=z1,
            correction_mode="x",
        )
        path_sets.append(paths)
        weights = np.exp(-paths.baseline_increment[:, None] * arguments[None, :])
        replicate_baseline.append(np.mean(weights, axis=0))
        replicate_derivative.append(
            np.mean(
                -arguments[None, :] * paths.first_order_increment[:, None] * weights,
                axis=0,
            )
        )
        replicate_full.append(
            np.mean(
                np.exp(
                    -(paths.baseline_increment + paths.first_order_increment)[:, None]
                    * arguments[None, :]
                ),
                axis=0,
            )
        )
    replicate_baseline = np.asarray(replicate_baseline)
    replicate_derivative = np.asarray(replicate_derivative)
    replicate_full = np.asarray(replicate_full)
    mc_baseline = np.mean(replicate_baseline, axis=0)
    mc_derivative = np.mean(replicate_derivative, axis=0)
    mc_log_derivative = mc_derivative / mc_baseline

    def complex_se(values: np.ndarray) -> np.ndarray:
        centered = values - np.mean(values, axis=0)
        variance = np.sum(np.abs(centered) ** 2, axis=0) / (values.shape[0] - 1)
        return np.sqrt(variance / values.shape[0])

    baseline_se = complex_se(replicate_baseline)
    derivative_se = complex_se(replicate_derivative)

    records = []
    degree_errors = {degree: [] for degree in (3, 4, 6, 8, 10)}
    for index, argument in enumerate(arguments):
        pde = solve_pde_oracle(
            coefficients,
            argument,
            settings=PDEOracleSettings(
                spatial_points=241 if swap.expiry >= 5 else 181,
                time_steps_per_year=48 if swap.expiry >= 5 else 32,
                correction_mode="x",
            ),
        )
        transforms = {}
        for degree, errors in degree_errors.items():
            transforms[degree] = solve_transform(
                coefficients,
                argument,
                settings=TransformSettings(
                    polynomial_degree=degree,
                    correction_mode="x",
                    maximum_step=0.04,
                    diagnostic_time_points=21,
                    collect_diagnostics=(degree == 6),
                ),
            )
            errors.append(
                abs(transforms[degree].first_order_log_correction - pde.log_derivative)
            )
        selected = transforms[6]
        mc_log_se = derivative_se[index] / max(abs(mc_baseline[index]), 1.0e-14)
        records.append(
            {
                "frequency": float(frequencies[index]),
                "phi": complex_record(argument),
                "pde_baseline_mgf": complex_record(pde.baseline_mgf),
                "e1_baseline_mgf": complex_record(np.exp(selected.baseline_log_mgf)),
                "mc_baseline_mgf": complex_record(mc_baseline[index]),
                "mc_baseline_se": float(baseline_se[index]),
                "pde_log_derivative": complex_record(pde.log_derivative),
                "e1_log_derivative": complex_record(selected.first_order_log_correction),
                "mc_log_derivative": complex_record(mc_log_derivative[index]),
                "mc_log_derivative_se_proxy": float(mc_log_se),
                "e1_vs_pde_absolute_error": float(abs(selected.first_order_log_correction - pde.log_derivative)),
                "e1_vs_mc_z_proxy": float(abs(selected.first_order_log_correction - mc_log_derivative[index]) / max(mc_log_se, 1.0e-16)),
                "baseline_e1_vs_pde_absolute_error": float(abs(np.exp(selected.baseline_log_mgf) - pde.baseline_mgf)),
                "polynomial_projection_value_ratio": float(selected.diagnostics.correction_discarded_value_ratio),
            }
        )

    result = {
        "scenario": name,
        "swap": swap.name,
        "structural": structural.__dict__,
        "schedule": {
            "alpha": schedule.alpha.tolist(),
            "beta": schedule.beta.tolist(),
            "epsilon": schedule.epsilon.tolist(),
        },
        "coefficient_grid_steps_per_year": 24,
        "mc_paths_per_replicate": 8192,
        "mc_replicates": mc_replicates,
        "records": records,
        "degree_errors": {
            str(degree): [float(value) for value in values]
            for degree, values in degree_errors.items()
        },
    }
    return result, coefficients, path_sets


def run_price_derivative_case(name: str, swap: SwapSpec, coefficients, path_sets) -> dict:
    structural, _ = scenario(name)
    curve = Curve(0.025)
    forward, _ = initial_forward_and_annuity(swap=swap, curve=curve, structural=structural)
    baseline_all = np.concatenate([paths.baseline_increment for paths in path_sets])
    first_order_all = np.concatenate([paths.first_order_increment for paths in path_sets])
    terminal_sd = float(np.std(baseline_all + first_order_all, ddof=1))
    moneyness = np.linspace(-2.0, 2.0, 9)
    strikes = forward + moneyness * terminal_sd

    derivative_replicates = np.asarray(
        [
            np.mean(
                paths.first_order_increment[:, None]
                * (
                    forward + paths.baseline_increment[:, None]
                    > strikes[None, :]
                ),
                axis=0,
            )
            for paths in path_sets
        ]
    )
    derivative_mc = np.mean(derivative_replicates, axis=0)
    derivative_se = np.std(derivative_replicates, axis=0, ddof=1) / np.sqrt(
        derivative_replicates.shape[0]
    )
    full_delta_mc = np.mean(
        np.maximum(
            forward + baseline_all[:, None] + first_order_all[:, None] - strikes[None, :],
            0.0,
        )
        - np.maximum(forward + baseline_all[:, None] - strikes[None, :], 0.0),
        axis=0,
    )

    grid = FourierGrid(
        transformed_step=0.10 if swap.expiry >= 5 else 0.075,
        negative_nodes=35 if swap.expiry >= 5 else 47,
        positive_nodes=24 if swap.expiry >= 5 else 32,
    )
    _, arguments, weights = grid.nodes()
    settings = TransformSettings(
        polynomial_degree=8,
        correction_mode="x",
        maximum_step=0.05 if swap.expiry >= 5 else 0.04,
        diagnostic_time_points=3,
        collect_diagnostics=False,
    )
    values = [solve_transform(coefficients, phi, settings=settings) for phi in arguments]
    derivative_mgf = np.asarray(
        [
            np.exp(value.baseline_log_mgf) * value.first_order_log_correction
            for value in values
        ]
    )
    derivative_transform = fourier_call_prices(
        forward=forward,
        strikes=strikes,
        mgf_values=derivative_mgf,
        phi=arguments,
        weights=weights,
    )
    errors = derivative_transform - derivative_mc
    return {
        "scenario": name,
        "swap": swap.name,
        "forward": forward,
        "terminal_standard_deviation": terminal_sd,
        "moneyness": moneyness.tolist(),
        "strikes": strikes.tolist(),
        "mc_price_derivative": derivative_mc.tolist(),
        "mc_price_derivative_se": derivative_se.tolist(),
        "transform_price_derivative": derivative_transform.tolist(),
        "full_gamma_one_price_difference": full_delta_mc.tolist(),
        "transform_minus_mc": errors.tolist(),
        "rmse": float(np.sqrt(np.mean(errors * errors))),
        "maximum_absolute_error": float(np.max(np.abs(errors))),
        "maximum_z_proxy": float(np.max(np.abs(errors) / np.maximum(derivative_se, 1.0e-16))),
        "second_order_remainder_rmse": float(
            np.sqrt(np.mean((full_delta_mc - derivative_mc) ** 2))
        ),
        "fourier_nodes": int(arguments.size),
    }


def main() -> None:
    global RESULTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    parser.add_argument(
        "--case",
        choices=("all", "baseline-3y7y", "baseline-10y10y", "stress-5y10y"),
        default="all",
        help="Run one validation case or the complete suite.",
    )
    parser.add_argument(
        "--skip-price",
        action="store_true",
        help="Skip the Fourier call-price derivative check.",
    )
    args = parser.parse_args()
    RESULTS = args.output_dir
    RESULTS.mkdir(parents=True, exist_ok=True)

    definitions = {
        "baseline-3y7y": ("baseline", SwapSpec("3Yx7Y", 3.0, 7.0), [0.0, 5.0, 15.0, 30.0, 60.0], 8, True),
        "baseline-10y10y": ("baseline", SwapSpec("10Yx10Y", 10.0, 10.0), [5.0, 15.0, 30.0, 60.0], 8, True),
        "stress-5y10y": ("stress", SwapSpec("5Yx10Y", 5.0, 10.0), [5.0, 15.0, 30.0, 60.0], 6, False),
    }
    selected_names = list(definitions) if args.case == "all" else [args.case]
    started = time.perf_counter()
    transform_results = []
    price_results = []

    for case_name in selected_names:
        name, swap, frequencies, replicates, price_check = definitions[case_name]
        print(f"Running {name} {swap.name}", flush=True)
        result, coefficients, paths = run_transform_case(name, swap, frequencies, replicates)
        payload = {"transform": result}
        transform_results.append(result)
        if price_check and not args.skip_price:
            price = run_price_derivative_case(name, swap, coefficients, paths)
            payload["price"] = price
            price_results.append(price)
        output = RESULTS / f"case_{name}_{swap.name}.json"
        output.write_text(json.dumps(payload, indent=2))
        print(f"Wrote {output.name}", flush=True)

    combined = {
        "transform_cases": transform_results,
        "price_derivative_cases": price_results,
        "elapsed_seconds": time.perf_counter() - started,
    }
    (RESULTS / "validation.json").write_text(json.dumps(combined, indent=2))
    print(
        json.dumps(
            {
                "elapsed_seconds": combined["elapsed_seconds"],
                "transform_cases": [f"{x['scenario']} {x['swap']}" for x in transform_results],
                "price_cases": [f"{x['scenario']} {x['swap']}" for x in price_results],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
