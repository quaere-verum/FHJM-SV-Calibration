#!/usr/bin/env python3
"""Interlace the final spectral Fourier mesh from 0.025 to 0.0125."""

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


def _complex(values: list[list[float]]) -> np.ndarray:
    return np.asarray([complex(*value) for value in values], dtype=np.complex128)


def _complex_array(values: np.ndarray) -> list[list[float]]:
    return [[float(value.real), float(value.imag)] for value in values]


def run(previous_file: Path) -> dict[str, object]:
    previous = json.loads(previous_file.read_text(encoding="utf-8"))
    refinement_005 = json.loads(
        Path(previous["previous_refinement_file"]).read_text(encoding="utf-8")
    )
    coarse = json.loads(
        Path(refinement_005["coarse_result_file"]).read_text(encoding="utf-8")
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
        transformed_step=0.0125,
        negative_nodes=280,
        positive_nodes=176,
    )
    transformed, phi, weights = grid.nodes()
    old_baseline = _complex(previous["baseline_mgf"])
    old_derivative = _complex(previous["derivative_mgf"])
    if phi[::2].shape != old_baseline.shape or not np.allclose(
        phi[::2],
        _complex(previous["fourier_grid"]["phi"]),
        atol=1.0e-13,
        rtol=1.0e-13,
    ):
        raise ValueError("The previous Fourier grid is not the expected nested mesh")
    baseline = np.empty(phi.size, dtype=np.complex128)
    derivative = np.empty(phi.size, dtype=np.complex128)
    baseline[::2] = old_baseline
    derivative[::2] = old_derivative
    started = time.perf_counter()
    new_indices = np.arange(1, phi.size, 2)
    for count, index in enumerate(new_indices, start=1):
        result = solve_spectral_oracle(
            coefficients,
            complex(phi[index]),
            settings=settings,
        )
        baseline[index] = result.baseline_mgf
        derivative[index] = result.derivative_mgf
        print(
            f"{previous['scenario']} {swap.name}: interlaced quadrature "
            f"node {count}/{new_indices.size}, u={phi[index].imag:.6g}",
            flush=True,
        )
    forward = float(coarse["forward"])
    strikes = np.asarray(coarse["strikes"], dtype=float)
    prices = {
        "baseline": fourier_call_prices(
            forward=forward,
            strikes=strikes,
            mgf_values=baseline,
            phi=phi,
            weights=weights,
        ),
        "derivative": fourier_call_prices(
            forward=forward,
            strikes=strikes,
            mgf_values=derivative,
            phi=phi,
            weights=weights,
        ),
    }
    prices["corrected"] = prices["baseline"] + prices["derivative"]
    previous_prices = {
        component: np.asarray(values, dtype=float)
        for component, values in previous["prices"].items()
    }
    return {
        "scenario": previous["scenario"],
        "swap": swap.__dict__,
        "previous_file": str(previous_file),
        "spectral_settings": settings.__dict__,
        "fourier_grid": {
            "settings": grid.__dict__,
            "transformed_nodes": transformed,
            "phi": _complex_array(phi),
            "weights": weights,
        },
        "baseline_mgf": _complex_array(baseline),
        "derivative_mgf": _complex_array(derivative),
        "prices": prices,
        "step_0.0125_minus_step_0.025": {
            component: prices[component] - previous_prices[component]
            for component in prices
        },
        "new_spectral_nodes": int(new_indices.size),
        "reused_spectral_nodes": int(old_baseline.size),
        "elapsed_seconds": time.perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous_file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    result = run(arguments.previous_file)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(_json_value(result), indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            _json_value(
                {
                    "step_0.0125_minus_step_0.025": result[
                        "step_0.0125_minus_step_0.025"
                    ],
                    "elapsed_seconds": result["elapsed_seconds"],
                }
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
