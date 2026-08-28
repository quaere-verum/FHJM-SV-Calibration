#!/usr/bin/env python3
"""Degree, domain, and time refinement for the log-volatility spectral oracle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fhjm_state_dependence.calibration.model import SwapSpec as ExperimentSwapSpec
from fhjm_state_dependence.calibration.scenarios import scenario
from fhjm_state_dependence.transform.model import (
    Curve,
    Schedule,
    StructuralParameters,
    SwapSpec,
    prepare_coefficients,
)
from fhjm_state_dependence.transform.pde_oracle import (
    PDEOracleSettings,
    solve_pde_oracle,
)
from fhjm_state_dependence.transform.spectral_oracle import (
    SpectralSettings,
    estimate_log_vol_domain,
    solve_spectral_oracle,
)
from fhjm_state_dependence.transform.transform import TransformSettings, solve_transform

FREQUENCIES = (0.0, 5.0, 15.0, 30.0, 60.0)


def _coefficients(name: str, swap: ExperimentSwapSpec):
    structural, schedule = scenario(name)
    return prepare_coefficients(
        swap=SwapSpec(swap.name, swap.expiry, swap.tenor, swap.fixed_interval),
        curve=Curve(0.025),
        structural=StructuralParameters(
            structural.rate_mean_reversion,
            structural.kappa1,
            structural.kappa2,
            structural.theta,
            structural.initial_volatility,
        ),
        schedule=Schedule(
            alpha=schedule.alpha,
            beta=schedule.beta,
            epsilon=schedule.epsilon,
            knot_times=schedule.knot_times,
        ),
        steps_per_year=96,
    )


def _complex(value: complex) -> list[float]:
    return [float(value.real), float(value.imag)]


def run(
    name: str,
    swap: ExperimentSwapSpec,
    *,
    frequencies: tuple[float, ...],
    time_steps_per_year: int,
    finite_difference_spatial_points: int,
    seed: int,
) -> dict[str, object]:
    coefficients = _coefficients(name, swap)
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
    comparison_time_steps = max(64, round(2.0 * time_steps_per_year / 3.0))
    configurations = {
        "degree_57": SpectralSettings(
            low - 1.0, high + 1.0, 57, time_steps_per_year, "xy"
        ),
        "degree_65": SpectralSettings(
            low - 1.0, high + 1.0, 65, time_steps_per_year, "xy"
        ),
        "degree_73": SpectralSettings(
            low - 1.0, high + 1.0, 73, time_steps_per_year, "xy"
        ),
        "reference": SpectralSettings(
            low - 1.0, high + 1.0, 81, time_steps_per_year, "xy"
        ),
        "domain_base": SpectralSettings(low, high, 81, time_steps_per_year, "xy"),
        "domain_plus_half": SpectralSettings(
            low - 0.5, high + 0.5, 81, time_steps_per_year, "xy"
        ),
        "time_comparison": SpectralSettings(
            low - 1.0, high + 1.0, 81, comparison_time_steps, "xy"
        ),
    }
    records: list[dict[str, object]] = []
    maximum_changes = {
        "degree_57_to_81_baseline": 0.0,
        "degree_57_to_81_derivative_mgf": 0.0,
        "degree_57_to_81_log_derivative": 0.0,
        "degree_65_to_81_baseline": 0.0,
        "degree_65_to_81_derivative_mgf": 0.0,
        "degree_65_to_81_log_derivative": 0.0,
        "degree_73_to_81_baseline": 0.0,
        "degree_73_to_81_derivative_mgf": 0.0,
        "degree_73_to_81_log_derivative": 0.0,
        "domain_half_to_one_baseline": 0.0,
        "domain_half_to_one_derivative_mgf": 0.0,
        "domain_half_to_one_log_derivative": 0.0,
        "time_comparison_to_reference_baseline": 0.0,
        "time_comparison_to_reference_derivative_mgf": 0.0,
        "time_comparison_to_reference_log_derivative": 0.0,
        "reference_vs_fd_baseline": 0.0,
        "reference_vs_fd_derivative_mgf": 0.0,
        "reference_vs_fd_log_derivative": 0.0,
        "e1_vs_reference_baseline": 0.0,
        "e1_vs_reference_derivative_mgf": 0.0,
        "e1_vs_reference_log_derivative": 0.0,
    }
    for frequency in frequencies:
        phi = -0.5 + 1j * frequency
        spectral = {
            configuration_name: solve_spectral_oracle(
                coefficients,
                phi,
                settings=settings,
            )
            for configuration_name, settings in configurations.items()
        }
        reference = spectral["reference"]
        finite_difference = solve_pde_oracle(
            coefficients,
            phi,
            settings=PDEOracleSettings(
                log_sigma_minimum=low - 1.0,
                log_sigma_maximum=high + 1.0,
                spatial_points=finite_difference_spatial_points,
                time_steps_per_year=time_steps_per_year,
                correction_mode="xy",
            ),
        )
        e1 = solve_transform(
            coefficients,
            phi,
            settings=TransformSettings(
                polynomial_degree=8,
                correction_mode="xy",
                maximum_step=1.0 / 96.0,
                collect_diagnostics=False,
            ),
        )
        comparisons = {
            "degree_57_to_81_baseline": abs(
                spectral["degree_57"].baseline_mgf - reference.baseline_mgf
            ),
            "degree_57_to_81_derivative_mgf": abs(
                spectral["degree_57"].derivative_mgf - reference.derivative_mgf
            ),
            "degree_57_to_81_log_derivative": abs(
                spectral["degree_57"].log_derivative - reference.log_derivative
            ),
            "degree_65_to_81_baseline": abs(
                spectral["degree_65"].baseline_mgf - reference.baseline_mgf
            ),
            "degree_65_to_81_derivative_mgf": abs(
                spectral["degree_65"].derivative_mgf - reference.derivative_mgf
            ),
            "degree_65_to_81_log_derivative": abs(
                spectral["degree_65"].log_derivative - reference.log_derivative
            ),
            "degree_73_to_81_baseline": abs(
                spectral["degree_73"].baseline_mgf - reference.baseline_mgf
            ),
            "degree_73_to_81_derivative_mgf": abs(
                spectral["degree_73"].derivative_mgf - reference.derivative_mgf
            ),
            "degree_73_to_81_log_derivative": abs(
                spectral["degree_73"].log_derivative - reference.log_derivative
            ),
            "domain_half_to_one_baseline": abs(
                spectral["domain_plus_half"].baseline_mgf - reference.baseline_mgf
            ),
            "domain_half_to_one_derivative_mgf": abs(
                spectral["domain_plus_half"].derivative_mgf - reference.derivative_mgf
            ),
            "domain_half_to_one_log_derivative": abs(
                spectral["domain_plus_half"].log_derivative - reference.log_derivative
            ),
            "time_comparison_to_reference_baseline": abs(
                spectral["time_comparison"].baseline_mgf - reference.baseline_mgf
            ),
            "time_comparison_to_reference_derivative_mgf": abs(
                spectral["time_comparison"].derivative_mgf - reference.derivative_mgf
            ),
            "time_comparison_to_reference_log_derivative": abs(
                spectral["time_comparison"].log_derivative - reference.log_derivative
            ),
            "reference_vs_fd_baseline": abs(
                reference.baseline_mgf - finite_difference.baseline_mgf
            ),
            "reference_vs_fd_derivative_mgf": abs(
                reference.derivative_mgf - finite_difference.derivative_mgf
            ),
            "reference_vs_fd_log_derivative": abs(
                reference.log_derivative - finite_difference.log_derivative
            ),
            "e1_vs_reference_baseline": abs(
                np.exp(e1.baseline_log_mgf) - reference.baseline_mgf
            ),
            "e1_vs_reference_derivative_mgf": abs(
                np.exp(e1.baseline_log_mgf)
                * e1.first_order_log_correction
                - reference.derivative_mgf
            ),
            "e1_vs_reference_log_derivative": abs(
                e1.first_order_log_correction - reference.log_derivative
            ),
        }
        for key, value in comparisons.items():
            maximum_changes[key] = max(maximum_changes[key], float(value))
        records.append(
            {
                "frequency": frequency,
                "phi": _complex(phi),
                "spectral": {
                    configuration_name: {
                        "baseline_mgf": _complex(result.baseline_mgf),
                        "derivative_mgf": _complex(result.derivative_mgf),
                        "log_derivative": _complex(result.log_derivative),
                    }
                    for configuration_name, result in spectral.items()
                },
                "finite_difference": {
                    "baseline_mgf": _complex(finite_difference.baseline_mgf),
                    "derivative_mgf": _complex(finite_difference.derivative_mgf),
                    "log_derivative": _complex(finite_difference.log_derivative),
                },
                "e1": {
                    "baseline_mgf": _complex(np.exp(e1.baseline_log_mgf)),
                    "derivative_mgf": _complex(
                        np.exp(e1.baseline_log_mgf)
                        * e1.first_order_log_correction
                    ),
                    "log_derivative": _complex(e1.first_order_log_correction),
                },
                "absolute_differences": comparisons,
            }
        )
        print(f"{name} {swap.name}: completed frequency {frequency:g}", flush=True)
    return {
        "scenario": name,
        "swap": swap.__dict__,
        "frequencies": list(frequencies),
        "domain_estimate": domain.__dict__,
        "configurations": {
            configuration_name: settings.__dict__
            for configuration_name, settings in configurations.items()
        },
        "finite_difference_reference": {
            "log_sigma_minimum": low - 1.0,
            "log_sigma_maximum": high + 1.0,
            "spatial_points": finite_difference_spatial_points,
            "time_steps_per_year": time_steps_per_year,
        },
        "maximum_absolute_differences": maximum_changes,
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario")
    parser.add_argument("--expiry", type=float, default=5.0)
    parser.add_argument("--tenor", type=float, default=10.0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frequencies", type=float, nargs="+", default=FREQUENCIES)
    parser.add_argument("--time-steps-per-year", type=int, default=192)
    parser.add_argument("--finite-difference-spatial-points", type=int, default=401)
    parser.add_argument("--seed", type=int, default=20260826)
    arguments = parser.parse_args()
    swap = ExperimentSwapSpec(
        f"{arguments.expiry:g}Yx{arguments.tenor:g}Y",
        arguments.expiry,
        arguments.tenor,
    )
    result = run(
        arguments.scenario,
        swap,
        frequencies=tuple(arguments.frequencies),
        time_steps_per_year=arguments.time_steps_per_year,
        finite_difference_spatial_points=arguments.finite_difference_spatial_points,
        seed=arguments.seed,
    )
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    output = arguments.output_dir / f"{arguments.scenario}_{swap.name}.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
