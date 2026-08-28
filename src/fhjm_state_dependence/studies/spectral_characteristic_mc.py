#!/usr/bin/env python3
"""Compare spectral characteristic nodes with bounded pathwise estimators."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fhjm_state_dependence.studies.spectral_price_mc import (
    _antithetic_normals,
    _coarsen_normals,
    _coefficients,
    _json_value,
)
from fhjm_state_dependence.transform.model import SwapSpec
from fhjm_state_dependence.transform.monte_carlo import simulate_path_functionals


def _complex_standard_error(values: np.ndarray) -> np.ndarray:
    centered = values - np.mean(values, axis=0)
    variance = np.sum(np.abs(centered) ** 2, axis=0) / (values.shape[0] - 1)
    return np.sqrt(variance / values.shape[0])


def _pathwise_transform(
    *,
    baseline_increment: np.ndarray,
    first_order_increment: np.ndarray,
    frequencies: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    characteristic = np.exp(
        1j * baseline_increment[:, None] * frequencies[None, :]
    )
    derivative = (
        1j
        * frequencies[None, :]
        * first_order_increment[:, None]
        * characteristic
    )
    return np.mean(characteristic, axis=0), np.mean(derivative, axis=0)


def run(
    characteristic_file: Path,
    *,
    requested_frequencies: tuple[float, ...],
    paths: int,
    scrambles: int,
    coarse_steps_per_year: int,
    fine_steps_per_year: int,
    seed: int,
) -> dict[str, object]:
    if fine_steps_per_year != 2 * coarse_steps_per_year:
        raise ValueError("The current Richardson audit requires a two-to-one grid")
    spectral = json.loads(characteristic_file.read_text(encoding="utf-8"))
    available = np.asarray(spectral["frequencies"], dtype=float)
    indices = np.asarray(
        [int(np.argmin(np.abs(available - value))) for value in requested_frequencies]
    )
    indices = np.unique(indices)
    frequencies = available[indices]
    reference_record = spectral["transforms"]["reference"]
    spectral_baseline = np.asarray(
        [complex(*reference_record["baseline_mgf"][index]) for index in indices]
    )
    spectral_derivative = np.asarray(
        [complex(*reference_record["derivative_mgf"][index]) for index in indices]
    )
    swap_values = spectral["swap"]
    swap = SwapSpec(
        swap_values["name"],
        swap_values["expiry"],
        swap_values["tenor"],
        swap_values["fixed_interval"],
    )
    coarse_coefficients = _coefficients(
        spectral["scenario"],
        swap,
        coarse_steps_per_year,
    )
    fine_coefficients = _coefficients(
        spectral["scenario"],
        swap,
        fine_steps_per_year,
    )
    fine_baseline: list[np.ndarray] = []
    fine_derivative: list[np.ndarray] = []
    richardson_baseline: list[np.ndarray] = []
    richardson_derivative: list[np.ndarray] = []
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
        fine_m0, fine_m1 = _pathwise_transform(
            baseline_increment=fine_paths.baseline_increment,
            first_order_increment=fine_paths.first_order_increment,
            frequencies=frequencies,
        )
        coarse_m0, coarse_m1 = _pathwise_transform(
            baseline_increment=coarse_paths.baseline_increment,
            first_order_increment=coarse_paths.first_order_increment,
            frequencies=frequencies,
        )
        fine_baseline.append(fine_m0)
        fine_derivative.append(fine_m1)
        richardson_baseline.append(2.0 * fine_m0 - coarse_m0)
        richardson_derivative.append(2.0 * fine_m1 - coarse_m1)
        print(
            f"{spectral['scenario']} {swap.name}: "
            f"completed characteristic scramble {replicate + 1}/{scrambles}",
            flush=True,
        )
    fine_arrays = {
        "baseline": np.asarray(fine_baseline),
        "derivative": np.asarray(fine_derivative),
    }
    richardson_arrays = {
        "baseline": np.asarray(richardson_baseline),
        "derivative": np.asarray(richardson_derivative),
    }
    comparisons: dict[str, object] = {}
    for component, reference in (
        ("baseline", spectral_baseline),
        ("derivative", spectral_derivative),
    ):
        mean = np.mean(richardson_arrays[component], axis=0)
        standard_error = _complex_standard_error(richardson_arrays[component])
        difference = reference - mean
        comparisons[component] = {
            "spectral_minus_richardson_mc": difference,
            "richardson_mc_standard_error": standard_error,
            "absolute_z_score": np.abs(difference)
            / np.maximum(standard_error, 1.0e-16),
            "fine_to_richardson_absolute_change": np.abs(
                np.mean(fine_arrays[component], axis=0) - mean
            ),
        }
    return {
        "scenario": spectral["scenario"],
        "swap": swap.__dict__,
        "characteristic_file": str(characteristic_file),
        "frequencies": frequencies,
        "spectral_baseline_mgf": spectral_baseline,
        "spectral_derivative_mgf": spectral_derivative,
        "paths_per_scramble": paths,
        "scrambles": scrambles,
        "coarse_steps_per_year": coarse_steps_per_year,
        "fine_steps_per_year": fine_steps_per_year,
        "fine_replicates": fine_arrays,
        "richardson_replicates": richardson_arrays,
        "comparisons": comparisons,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("characteristic_file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frequencies", type=float, nargs="+", default=(1, 5, 15, 60, 200))
    parser.add_argument("--paths", type=int, default=32768)
    parser.add_argument("--scrambles", type=int, default=8)
    parser.add_argument("--coarse-steps-per-year", type=int, default=96)
    parser.add_argument("--fine-steps-per-year", type=int, default=192)
    parser.add_argument("--seed", type=int, default=20260826)
    arguments = parser.parse_args()
    result = run(
        arguments.characteristic_file,
        requested_frequencies=tuple(arguments.frequencies),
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
