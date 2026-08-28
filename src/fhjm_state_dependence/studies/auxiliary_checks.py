#!/usr/bin/env python3
"""Run auxiliary validation checks used in NUMERICAL_VALIDATION.md."""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from fhjm_state_dependence.transform.model import (
    Curve,
    Schedule,
    StructuralParameters,
    SwapSpec,
    initial_forward_and_annuity,
    prepare_coefficients,
)
from fhjm_state_dependence.transform.monte_carlo import (
    estimate_mgf_replicates,
    simulate_path_functionals,
    sobol_normals,
)
from fhjm_state_dependence.transform.pde_oracle import (
    PDEOracleSettings,
    solve_pde_oracle,
)
from fhjm_state_dependence.transform.transform import TransformSettings, solve_transform

RESULTS = Path("outputs/run/raw/transform")


def baseline_coefficients(swap: SwapSpec, *, steps_per_year: int = 24):
    return prepare_coefficients(
        swap=swap,
        curve=Curve(0.025),
        structural=StructuralParameters(0.06, 0.25, 0.40, 1.0, 1.0),
        schedule=Schedule(
            np.asarray([0.012]),
            np.asarray([-0.20]),
            np.asarray([0.30]),
            np.asarray([]),
        ),
        steps_per_year=steps_per_year,
    )


def stress_coefficients(swap: SwapSpec, *, steps_per_year: int = 24):
    return prepare_coefficients(
        swap=swap,
        curve=Curve(0.025),
        structural=StructuralParameters(0.025, 0.10, 0.25, 1.0, 1.0),
        schedule=Schedule(
            np.asarray([0.018]),
            np.asarray([-0.30]),
            np.asarray([0.35]),
            np.asarray([]),
        ),
        steps_per_year=steps_per_year,
    )


def run_gamma_scaling() -> None:
    swap = SwapSpec("3Yx7Y", 3.0, 7.0)
    coefficients = baseline_coefficients(swap, steps_per_year=48)
    z0, z1 = sobol_normals(
        path_count=16384,
        step_count=coefficients.times.size - 1,
        seed=20260825,
    )
    paths = simulate_path_functionals(
        coefficients,
        normal_rate=z0,
        normal_orthogonal=z1,
        correction_mode="x",
    )
    phi = -0.5 + 15.0j
    baseline_weight = np.exp(-phi * paths.baseline_increment)
    mgf_0 = np.mean(baseline_weight)
    mgf_1 = np.mean(-phi * paths.first_order_increment * baseline_weight)
    forward, _ = initial_forward_and_annuity(
        swap=swap,
        curve=Curve(0.025),
        structural=StructuralParameters(0.06, 0.25, 0.40, 1.0, 1.0),
    )
    strike = forward
    call_0 = np.mean(np.maximum(forward + paths.baseline_increment - strike, 0.0))
    call_1 = np.mean(
        paths.first_order_increment
        * (forward + paths.baseline_increment > strike)
    )
    rows = []
    for gamma in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
        mgf_gamma = np.mean(
            np.exp(
                -phi
                * (
                    paths.baseline_increment
                    + gamma * paths.first_order_increment
                )
            )
        )
        call_gamma = np.mean(
            np.maximum(
                forward
                + paths.baseline_increment
                + gamma * paths.first_order_increment
                - strike,
                0.0,
            )
        )
        mgf_remainder = abs(mgf_gamma - mgf_0 - gamma * mgf_1)
        call_remainder = abs(call_gamma - call_0 - gamma * call_1)
        rows.append(
            {
                "gamma": gamma,
                "mgf_remainder_abs": float(mgf_remainder),
                "mgf_remainder_over_gamma2": float(mgf_remainder / gamma**2),
                "call_remainder_abs": float(call_remainder),
                "call_remainder_over_gamma2": float(call_remainder / gamma**2),
            }
        )
    payload = {"phi": [phi.real, phi.imag], "strike": strike, "rows": rows}
    (RESULTS / "gamma_scaling.json").write_text(json.dumps(payload, indent=2))


def run_y_loading_check() -> None:
    coefficients = baseline_coefficients(SwapSpec("3Yx7Y", 3.0, 7.0))
    phi = -0.5 + 15.0j
    rows = []
    for scale in (1.0, 20.0):
        scaled = replace(coefficients, loading_y=coefficients.loading_y * scale)
        transform = solve_transform(
            scaled,
            phi,
            settings=TransformSettings(
                polynomial_degree=6,
                correction_mode="xy",
                maximum_step=0.04,
                collect_diagnostics=False,
            ),
        )
        pde = solve_pde_oracle(
            scaled,
            phi,
            settings=PDEOracleSettings(
                spatial_points=181,
                time_steps_per_year=32,
                correction_mode="xy",
            ),
        )
        mc = estimate_mgf_replicates(
            scaled,
            np.asarray([phi]),
            paths_per_replicate=4096,
            replicates=6,
            seed=20260825,
            correction_mode="xy",
        )
        mc_log = mc.log_derivative_mean[0]
        mc_se = mc.derivative_standard_error[0] / abs(mc.baseline_mgf_mean[0])
        rows.append(
            {
                "loading_y_scale": scale,
                "e1_log": [
                    transform.first_order_log_correction.real,
                    transform.first_order_log_correction.imag,
                ],
                "pde_log": [pde.log_derivative.real, pde.log_derivative.imag],
                "mc_log": [mc_log.real, mc_log.imag],
                "e1_pde_abs": float(
                    abs(transform.first_order_log_correction - pde.log_derivative)
                ),
                "pde_mc_z": float(abs(pde.log_derivative - mc_log) / mc_se),
                "e1_mc_z": float(
                    abs(transform.first_order_log_correction - mc_log) / mc_se
                ),
                "mc_se_proxy": float(mc_se),
            }
        )
    (RESULTS / "y_loading_validation.json").write_text(json.dumps(rows, indent=2))


def run_pde_refinement() -> None:
    cases = (
        (
            "baseline",
            "10Yx10Y",
            baseline_coefficients(SwapSpec("10Yx10Y", 10.0, 10.0)),
            -0.5 + 60.0j,
        ),
        (
            "stress",
            "5Yx10Y",
            stress_coefficients(SwapSpec("5Yx10Y", 5.0, 10.0)),
            -0.5 + 15.0j,
        ),
    )
    configurations = (
        (-3.5, 1.7, 61, 24),
        (-3.5, 1.7, 121, 24),
        (-3.5, 1.7, 121, 48),
        (-3.5, 1.7, 241, 48),
        (-4.2, 2.0, 241, 48),
        (-4.2, 2.0, 321, 96),
    )
    output = []
    for scenario, swap, coefficients, phi in cases:
        rows = []
        reference = None
        for low, high, points, time_steps in configurations:
            started = time.perf_counter()
            result = solve_pde_oracle(
                coefficients,
                phi,
                settings=PDEOracleSettings(
                    log_sigma_minimum=low,
                    log_sigma_maximum=high,
                    spatial_points=points,
                    time_steps_per_year=time_steps,
                ),
            )
            rows.append(
                {
                    "domain": [low, high],
                    "spatial_points": points,
                    "time_steps_per_year": time_steps,
                    "baseline": [result.baseline_mgf.real, result.baseline_mgf.imag],
                    "log_derivative": [
                        result.log_derivative.real,
                        result.log_derivative.imag,
                    ],
                    "elapsed_seconds": time.perf_counter() - started,
                }
            )
            reference = result
        assert reference is not None
        for row in rows:
            derivative = complex(*row["log_derivative"])
            baseline = complex(*row["baseline"])
            row["log_derivative_abs_error_vs_reference"] = float(
                abs(derivative - reference.log_derivative)
            )
            row["baseline_abs_error_vs_reference"] = float(
                abs(baseline - reference.baseline_mgf)
            )
        output.append(
            {
                "scenario": scenario,
                "swap": swap,
                "phi": [phi.real, phi.imag],
                "reference": {
                    "log_derivative": [
                        reference.log_derivative.real,
                        reference.log_derivative.imag,
                    ],
                    "baseline": [
                        reference.baseline_mgf.real,
                        reference.baseline_mgf.imag,
                    ],
                },
                "rows": rows,
            }
        )
    (RESULTS / "pde_refinement.json").write_text(json.dumps(output, indent=2))


def run_mc_time_step_check() -> None:
    swap = SwapSpec("3Yx7Y", 3.0, 7.0)
    phi = np.asarray([-0.5 + 60.0j])
    rows = []
    for steps_per_year in (12, 24, 48, 96):
        coefficients = baseline_coefficients(swap, steps_per_year=steps_per_year)
        mc = estimate_mgf_replicates(
            coefficients,
            phi,
            paths_per_replicate=4096,
            replicates=6,
            seed=20260825,
            correction_mode="x",
        )
        pde = solve_pde_oracle(
            coefficients,
            phi[0],
            settings=PDEOracleSettings(
                spatial_points=241,
                time_steps_per_year=64,
                correction_mode="x",
            ),
        )
        mc_log = mc.log_derivative_mean[0]
        mc_se = mc.derivative_standard_error[0] / abs(mc.baseline_mgf_mean[0])
        rows.append(
            {
                "steps_per_year": steps_per_year,
                "mc_log": [mc_log.real, mc_log.imag],
                "pde_log": [pde.log_derivative.real, pde.log_derivative.imag],
                "mc_se_proxy": float(mc_se),
                "z_proxy": float(abs(mc_log - pde.log_derivative) / mc_se),
            }
        )
    (RESULTS / "mc_time_step_check.json").write_text(json.dumps(rows, indent=2))


def main() -> None:
    global RESULTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    parser.add_argument(
        "--check",
        choices=("all", "gamma", "y-loading", "pde", "mc-time-step"),
        default="all",
    )
    args = parser.parse_args()
    RESULTS = args.output_dir
    RESULTS.mkdir(parents=True, exist_ok=True)
    checks = {
        "gamma": run_gamma_scaling,
        "y-loading": run_y_loading_check,
        "pde": run_pde_refinement,
        "mc-time-step": run_mc_time_step_check,
    }
    selected = list(checks) if args.check == "all" else [args.check]
    for name in selected:
        print(f"Running {name}", flush=True)
        checks[name]()
    print("Auxiliary checks completed.")


if __name__ == "__main__":
    main()
