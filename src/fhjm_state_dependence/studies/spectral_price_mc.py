#!/usr/bin/env python3
"""Validate spectral prices against time-refined pathwise Monte Carlo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fhjm_state_dependence.calibration.scenarios import scenario
from fhjm_state_dependence.transform.model import (
    Curve,
    Schedule,
    StructuralParameters,
    SwapSpec,
    prepare_coefficients,
)
from fhjm_state_dependence.transform.monte_carlo import (
    simulate_path_functionals,
    sobol_normals,
)


def _coefficients(name: str, swap: SwapSpec, steps_per_year: int):
    experiment_structural, experiment_schedule = scenario(name)
    return prepare_coefficients(
        swap=swap,
        curve=Curve(0.025),
        structural=StructuralParameters(
            experiment_structural.rate_mean_reversion,
            experiment_structural.kappa1,
            experiment_structural.kappa2,
            experiment_structural.theta,
            experiment_structural.initial_volatility,
        ),
        schedule=Schedule(
            experiment_schedule.alpha,
            experiment_schedule.beta,
            experiment_schedule.epsilon,
            experiment_schedule.knot_times,
        ),
        steps_per_year=steps_per_year,
    )


def _antithetic_normals(
    *,
    paths: int,
    steps: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if paths % 2:
        raise ValueError("paths must be even")
    rate_half, orthogonal_half = sobol_normals(
        path_count=paths // 2,
        step_count=steps,
        seed=seed,
    )
    return (
        np.concatenate((rate_half, -rate_half)),
        np.concatenate((orthogonal_half, -orthogonal_half)),
    )


def _coarsen_normals(values: np.ndarray, ratio: int) -> np.ndarray:
    if values.shape[1] % ratio:
        raise ValueError("The fine normal grid must be divisible by the ratio")
    return values.reshape(values.shape[0], -1, ratio).sum(axis=2) / np.sqrt(ratio)


def _pathwise_prices(
    *,
    forward: float,
    strikes: np.ndarray,
    baseline_increment: np.ndarray,
    first_order_increment: np.ndarray,
) -> dict[str, np.ndarray]:
    baseline_terminal = forward + baseline_increment
    return {
        "baseline": np.mean(
            np.maximum(baseline_terminal[:, None] - strikes[None, :], 0.0),
            axis=0,
        ),
        "derivative": np.mean(
            first_order_increment[:, None]
            * (baseline_terminal[:, None] > strikes[None, :]),
            axis=0,
        ),
        "full_linear": np.mean(
            np.maximum(
                baseline_terminal[:, None]
                + first_order_increment[:, None]
                - strikes[None, :],
                0.0,
            ),
            axis=0,
        ),
    }


def _standard_error(values: np.ndarray) -> np.ndarray:
    return np.std(values, axis=0, ddof=1) / np.sqrt(values.shape[0])


def run(
    price_gate_file: Path,
    *,
    paths: int,
    scrambles: int,
    coarse_steps_per_year: int,
    fine_steps_per_year: int,
    seed: int,
) -> dict[str, object]:
    if fine_steps_per_year != 2 * coarse_steps_per_year:
        raise ValueError("The current Richardson audit requires a two-to-one grid")
    price_gate = json.loads(price_gate_file.read_text(encoding="utf-8"))
    swap_record = price_gate["swap"]
    swap = SwapSpec(
        swap_record["name"],
        swap_record["expiry"],
        swap_record["tenor"],
        swap_record["fixed_interval"],
    )
    coarse_coefficients = _coefficients(
        price_gate["scenario"],
        swap,
        coarse_steps_per_year,
    )
    fine_coefficients = _coefficients(
        price_gate["scenario"],
        swap,
        fine_steps_per_year,
    )
    forward = float(price_gate["forward"])
    strikes = np.asarray(price_gate["strikes"], dtype=float)
    fine_replicates: dict[str, list[np.ndarray]] = {
        name: [] for name in ("baseline", "derivative", "full_linear")
    }
    richardson_replicates: dict[str, list[np.ndarray]] = {
        name: [] for name in fine_replicates
    }
    for replicate in range(scrambles):
        fine_rate, fine_orthogonal = _antithetic_normals(
            paths=paths,
            steps=fine_coefficients.times.size - 1,
            seed=seed + 7919 * replicate,
        )
        fine_paths = simulate_path_functionals(
            fine_coefficients,
            normal_rate=fine_rate,
            normal_orthogonal=fine_orthogonal,
            correction_mode="xy",
        )
        coarse_paths = simulate_path_functionals(
            coarse_coefficients,
            normal_rate=_coarsen_normals(fine_rate, 2),
            normal_orthogonal=_coarsen_normals(fine_orthogonal, 2),
            correction_mode="xy",
        )
        fine_prices = _pathwise_prices(
            forward=forward,
            strikes=strikes,
            baseline_increment=fine_paths.baseline_increment,
            first_order_increment=fine_paths.first_order_increment,
        )
        coarse_prices = _pathwise_prices(
            forward=forward,
            strikes=strikes,
            baseline_increment=coarse_paths.baseline_increment,
            first_order_increment=coarse_paths.first_order_increment,
        )
        for component, component_replicates in fine_replicates.items():
            component_replicates.append(fine_prices[component])
            richardson_replicates[component].append(
                2.0 * fine_prices[component] - coarse_prices[component]
            )
        print(
            f"{price_gate['scenario']} {swap.name}: "
            f"completed MC scramble {replicate + 1}/{scrambles}",
            flush=True,
        )

    fine_arrays = {
        component: np.asarray(values) for component, values in fine_replicates.items()
    }
    richardson_arrays = {
        component: np.asarray(values)
        for component, values in richardson_replicates.items()
    }
    reference = {
        component: np.asarray(values, dtype=float)
        for component, values in price_gate["prices"]["reference"].items()
    }
    standard_deviation = float(price_gate["standard_deviation_proxy"])
    d = (forward - strikes) / standard_deviation
    vegas = (
        np.sqrt(swap.expiry)
        * np.exp(-0.5 * d * d)
        / np.sqrt(2.0 * np.pi)
    )
    vegas = np.maximum(
        vegas,
        0.2 * np.sqrt(swap.expiry) / np.sqrt(2.0 * np.pi),
    )
    comparisons: dict[str, object] = {}
    for component in ("baseline", "derivative"):
        mean = np.mean(richardson_arrays[component], axis=0)
        standard_error = _standard_error(richardson_arrays[component])
        difference = reference[component] - mean
        comparisons[component] = {
            "spectral_minus_richardson_mc_price": difference,
            "richardson_mc_price_standard_error": standard_error,
            "maximum_absolute_normal_volatility_equivalent_difference_bp": float(
                np.max(np.abs(difference / vegas / 1.0e-4))
            ),
            "maximum_absolute_z_score": float(
                np.max(np.abs(difference) / np.maximum(standard_error, 1.0e-16))
            ),
            "maximum_fine_to_richardson_normal_volatility_equivalent_bp": float(
                np.max(
                    np.abs(
                        (
                            np.mean(richardson_arrays[component], axis=0)
                            - np.mean(fine_arrays[component], axis=0)
                        )
                        / vegas
                        / 1.0e-4
                    )
                )
            ),
        }
    return {
        "scenario": price_gate["scenario"],
        "swap": swap.__dict__,
        "price_gate_file": str(price_gate_file),
        "paths_per_scramble": paths,
        "scrambles": scrambles,
        "coarse_steps_per_year": coarse_steps_per_year,
        "fine_steps_per_year": fine_steps_per_year,
        "forward": forward,
        "strikes": strikes,
        "spectral_reference_prices": reference,
        "fine_price_replicates": fine_arrays,
        "richardson_price_replicates": richardson_arrays,
        "comparisons": comparisons,
    }


def _json_value(value):
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, (complex, np.complexfloating)):
        return [float(value.real), float(value.imag)]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("price_gate_file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--paths", type=int, default=8192)
    parser.add_argument("--scrambles", type=int, default=8)
    parser.add_argument("--coarse-steps-per-year", type=int, default=96)
    parser.add_argument("--fine-steps-per-year", type=int, default=192)
    parser.add_argument("--seed", type=int, default=20260826)
    arguments = parser.parse_args()
    result = run(
        arguments.price_gate_file,
        paths=arguments.paths,
        scrambles=arguments.scrambles,
        coarse_steps_per_year=arguments.coarse_steps_per_year,
        fine_steps_per_year=arguments.fine_steps_per_year,
        seed=arguments.seed,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(_json_value(result), indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(_json_value(result["comparisons"]), indent=2))


if __name__ == "__main__":
    main()
