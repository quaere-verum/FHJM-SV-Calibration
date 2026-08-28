#!/usr/bin/env python3
"""Refine the spectral Fourier inversion mesh on fixed converged PDE settings."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from fhjm_state_dependence.studies.spectral_price_mc import _coefficients, _json_value
from fhjm_state_dependence.transform.fourier import (
    FourierGrid,
    characteristic_call_price_derivative,
    characteristic_call_prices,
    fourier_call_prices,
)
from fhjm_state_dependence.transform.model import SwapSpec
from fhjm_state_dependence.transform.spectral_oracle import (
    SpectralSettings,
    solve_spectral_oracle,
)


def _complex_array(values: np.ndarray) -> list[list[float]]:
    return [[float(value.real), float(value.imag)] for value in values]


def run(coarse_result_file: Path) -> dict[str, object]:
    coarse = json.loads(coarse_result_file.read_text(encoding="utf-8"))
    swap_values = coarse["swap"]
    swap = SwapSpec(
        swap_values["name"],
        swap_values["expiry"],
        swap_values["tenor"],
        swap_values["fixed_interval"],
    )
    coefficients = _coefficients(coarse["scenario"], swap, 96)
    settings = SpectralSettings(**coarse["configurations"]["reference"])
    grid = FourierGrid(
        damping=0.5,
        transformed_step=0.05,
        negative_nodes=70,
        positive_nodes=44,
    )
    transformed, damped_phi, weights = grid.nodes()
    frequencies = damped_phi.imag
    damped_baseline: list[complex] = []
    damped_derivative: list[complex] = []
    characteristic_baseline: list[complex] = []
    characteristic_derivative: list[complex] = []
    started = time.perf_counter()
    for index, (damped_argument, frequency) in enumerate(
        zip(damped_phi, frequencies, strict=True)
    ):
        damped = solve_spectral_oracle(
            coefficients,
            complex(damped_argument),
            settings=settings,
        )
        characteristic = solve_spectral_oracle(
            coefficients,
            -1j * float(frequency),
            settings=settings,
        )
        damped_baseline.append(damped.baseline_mgf)
        damped_derivative.append(damped.derivative_mgf)
        characteristic_baseline.append(characteristic.baseline_mgf)
        characteristic_derivative.append(characteristic.derivative_mgf)
        print(
            f"{coarse['scenario']} {swap.name}: refined quadrature "
            f"node {index + 1}/{frequencies.size}, u={frequency:.6g}",
            flush=True,
        )
    damped_baseline_array = np.asarray(damped_baseline)
    damped_derivative_array = np.asarray(damped_derivative)
    characteristic_baseline_array = np.asarray(characteristic_baseline)
    characteristic_derivative_array = np.asarray(characteristic_derivative)
    forward = float(coarse["forward"])
    strikes = np.asarray(coarse["strikes"], dtype=float)
    damped_prices = {
        "baseline": fourier_call_prices(
            forward=forward,
            strikes=strikes,
            mgf_values=damped_baseline_array,
            phi=damped_phi,
            weights=weights,
        ),
        "derivative": fourier_call_prices(
            forward=forward,
            strikes=strikes,
            mgf_values=damped_derivative_array,
            phi=damped_phi,
            weights=weights,
        ),
    }
    damped_prices["corrected"] = (
        damped_prices["baseline"] + damped_prices["derivative"]
    )
    characteristic_prices = {
        "baseline": characteristic_call_prices(
            forward=forward,
            strikes=strikes,
            characteristic_values=characteristic_baseline_array,
            frequencies=frequencies,
            weights=weights,
        ),
        "derivative": characteristic_call_price_derivative(
            forward=forward,
            strikes=strikes,
            derivative_mgf=characteristic_derivative_array,
            frequencies=frequencies,
            weights=weights,
        ),
    }
    characteristic_prices["corrected"] = (
        characteristic_prices["baseline"] + characteristic_prices["derivative"]
    )
    coarse_prices = {
        component: np.asarray(values, dtype=float)
        for component, values in coarse["prices"]["reference"].items()
    }
    return {
        "scenario": coarse["scenario"],
        "swap": swap.__dict__,
        "coarse_result_file": str(coarse_result_file),
        "spectral_settings": settings.__dict__,
        "fourier_grid": {
            "settings": grid.__dict__,
            "transformed_nodes": transformed,
            "frequencies": frequencies,
            "weights": weights,
        },
        "damped": {
            "baseline_mgf": _complex_array(damped_baseline_array),
            "derivative_mgf": _complex_array(damped_derivative_array),
            "prices": damped_prices,
        },
        "characteristic": {
            "baseline_mgf": _complex_array(characteristic_baseline_array),
            "derivative_mgf": _complex_array(characteristic_derivative_array),
            "prices": characteristic_prices,
        },
        "fine_damped_minus_coarse_damped": {
            component: damped_prices[component] - coarse_prices[component]
            for component in damped_prices
        },
        "fine_characteristic_minus_fine_damped": {
            component: characteristic_prices[component] - damped_prices[component]
            for component in damped_prices
        },
        "elapsed_seconds": time.perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coarse_result_file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    result = run(arguments.coarse_result_file)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(_json_value(result), indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            _json_value(
                {
                    "fine_damped_minus_coarse_damped": result[
                        "fine_damped_minus_coarse_damped"
                    ],
                    "fine_characteristic_minus_fine_damped": result[
                        "fine_characteristic_minus_fine_damped"
                    ],
                    "elapsed_seconds": result["elapsed_seconds"],
                }
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
