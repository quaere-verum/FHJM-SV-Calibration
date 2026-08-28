#!/usr/bin/env python3
"""Refine a validated damped spectral Fourier mesh from 0.05 to 0.025."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from fhjm_state_dependence.studies.spectral_price_mc import _coefficients, _json_value
from fhjm_state_dependence.transform.fourier import FourierGrid, fourier_call_prices
from fhjm_state_dependence.transform.model import SwapSpec
from fhjm_state_dependence.transform.spectral_oracle import (
    SpectralSettings,
    solve_spectral_oracle,
)


def _complex_array(values: np.ndarray) -> list[list[float]]:
    return [[float(value.real), float(value.imag)] for value in values]


def run(previous_refinement_file: Path) -> dict[str, object]:
    previous = json.loads(previous_refinement_file.read_text(encoding="utf-8"))
    coarse = json.loads(
        Path(previous["coarse_result_file"]).read_text(encoding="utf-8")
    )
    swap_values = previous["swap"]
    swap = SwapSpec(
        swap_values["name"],
        swap_values["expiry"],
        swap_values["tenor"],
        swap_values["fixed_interval"],
    )
    coefficients = _coefficients(previous["scenario"], swap, 96)
    settings = SpectralSettings(**previous["spectral_settings"])
    grid = FourierGrid(
        damping=0.5,
        transformed_step=0.025,
        negative_nodes=140,
        positive_nodes=88,
    )
    transformed, phi, weights = grid.nodes()
    baseline: list[complex] = []
    derivative: list[complex] = []
    started = time.perf_counter()
    for index, argument in enumerate(phi):
        result = solve_spectral_oracle(
            coefficients,
            complex(argument),
            settings=settings,
        )
        baseline.append(result.baseline_mgf)
        derivative.append(result.derivative_mgf)
        print(
            f"{previous['scenario']} {swap.name}: final damped quadrature "
            f"node {index + 1}/{phi.size}, u={argument.imag:.6g}",
            flush=True,
        )
    baseline_array = np.asarray(baseline)
    derivative_array = np.asarray(derivative)
    forward = float(coarse["forward"])
    strikes = np.asarray(coarse["strikes"], dtype=float)
    prices = {
        "baseline": fourier_call_prices(
            forward=forward,
            strikes=strikes,
            mgf_values=baseline_array,
            phi=phi,
            weights=weights,
        ),
        "derivative": fourier_call_prices(
            forward=forward,
            strikes=strikes,
            mgf_values=derivative_array,
            phi=phi,
            weights=weights,
        ),
    }
    prices["corrected"] = prices["baseline"] + prices["derivative"]
    previous_prices = {
        component: np.asarray(values, dtype=float)
        for component, values in previous["damped"]["prices"].items()
    }
    return {
        "scenario": previous["scenario"],
        "swap": swap.__dict__,
        "previous_refinement_file": str(previous_refinement_file),
        "spectral_settings": settings.__dict__,
        "fourier_grid": {
            "settings": grid.__dict__,
            "transformed_nodes": transformed,
            "phi": _complex_array(phi),
            "weights": weights,
        },
        "baseline_mgf": _complex_array(baseline_array),
        "derivative_mgf": _complex_array(derivative_array),
        "prices": prices,
        "step_0.025_minus_step_0.05": {
            component: prices[component] - previous_prices[component]
            for component in prices
        },
        "elapsed_seconds": time.perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous_refinement_file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    result = run(arguments.previous_refinement_file)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(_json_value(result), indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            _json_value(
                {
                    "step_0.025_minus_step_0.05": result[
                        "step_0.025_minus_step_0.05"
                    ],
                    "elapsed_seconds": result["elapsed_seconds"],
                }
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
