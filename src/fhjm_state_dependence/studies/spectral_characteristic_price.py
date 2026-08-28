#!/usr/bin/env python3
"""Invert spectral prices on the undamped characteristic-function contour."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fhjm_state_dependence.calibration.scenarios import scenario
from fhjm_state_dependence.transform.fourier import (
    characteristic_call_price_derivative,
    characteristic_call_prices,
)
from fhjm_state_dependence.transform.model import (
    Curve,
    Schedule,
    StructuralParameters,
    SwapSpec,
    prepare_coefficients,
)
from fhjm_state_dependence.transform.spectral_oracle import (
    SpectralSettings,
    solve_spectral_oracle,
)


def _coefficients(name: str, swap: SwapSpec):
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
        steps_per_year=96,
    )


def _complex_array(values: np.ndarray) -> list[list[float]]:
    return [[float(value.real), float(value.imag)] for value in values]


def _characteristic_prices(
    *,
    forward: float,
    strikes: np.ndarray,
    frequencies: np.ndarray,
    weights: np.ndarray,
    baseline_mgf: np.ndarray,
    derivative_mgf: np.ndarray,
    minimum_frequency: float,
) -> dict[str, np.ndarray]:
    baseline = characteristic_call_prices(
        forward=forward,
        strikes=strikes,
        characteristic_values=baseline_mgf,
        frequencies=frequencies,
        weights=weights,
        minimum_frequency=minimum_frequency,
    )
    derivative = characteristic_call_price_derivative(
        forward=forward,
        strikes=strikes,
        derivative_mgf=derivative_mgf,
        frequencies=frequencies,
        weights=weights,
        minimum_frequency=minimum_frequency,
    )
    return {
        "baseline": baseline,
        "derivative": derivative,
        "corrected": baseline + derivative,
    }


def run(
    price_gate_file: Path,
    *,
    configuration_names: tuple[str, ...],
) -> dict[str, object]:
    price_gate = json.loads(price_gate_file.read_text(encoding="utf-8"))
    swap_values = price_gate["swap"]
    swap = SwapSpec(
        swap_values["name"],
        swap_values["expiry"],
        swap_values["tenor"],
        swap_values["fixed_interval"],
    )
    coefficients = _coefficients(price_gate["scenario"], swap)
    frequencies = np.asarray(
        [value[1] for value in price_gate["fourier_grid"]["phi"]],
        dtype=float,
    )
    weights = np.asarray(price_gate["fourier_grid"]["weights"], dtype=float)
    transforms: dict[str, dict[str, np.ndarray]] = {}
    prices: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for configuration_name in configuration_names:
        settings = SpectralSettings(
            **price_gate["configurations"][configuration_name]
        )
        baseline: list[complex] = []
        derivative: list[complex] = []
        for index, frequency in enumerate(frequencies):
            result = solve_spectral_oracle(
                coefficients,
                -1j * float(frequency),
                settings=settings,
            )
            baseline.append(result.baseline_mgf)
            derivative.append(result.derivative_mgf)
            print(
                f"{price_gate['scenario']} {swap.name} {configuration_name}: "
                f"characteristic node {index + 1}/{frequencies.size}, "
                f"u={frequency:.6g}",
                flush=True,
            )
        baseline_array = np.asarray(baseline)
        derivative_array = np.asarray(derivative)
        transforms[configuration_name] = {
            "baseline": baseline_array,
            "derivative": derivative_array,
        }
        prices[configuration_name] = {
            f"minimum_frequency_{minimum:g}": _characteristic_prices(
                forward=float(price_gate["forward"]),
                strikes=np.asarray(price_gate["strikes"], dtype=float),
                frequencies=frequencies,
                weights=weights,
                baseline_mgf=baseline_array,
                derivative_mgf=derivative_array,
                minimum_frequency=minimum,
            )
            for minimum in (5.0e-4, 1.0e-3, 2.0e-3)
        }
    damped_reference = {
        component: np.asarray(values, dtype=float)
        for component, values in price_gate["prices"]["reference"].items()
    }
    selected = prices["reference"]["minimum_frequency_0.001"]
    return {
        "scenario": price_gate["scenario"],
        "swap": swap.__dict__,
        "price_gate_file": str(price_gate_file),
        "frequencies": frequencies,
        "weights": weights,
        "configurations": {
            name: price_gate["configurations"][name] for name in configuration_names
        },
        "transforms": {
            name: {
                "baseline_mgf": _complex_array(values["baseline"]),
                "derivative_mgf": _complex_array(values["derivative"]),
            }
            for name, values in transforms.items()
        },
        "prices": prices,
        "damped_reference_prices": damped_reference,
        "undamped_minus_damped_reference": {
            component: selected[component] - damped_reference[component]
            for component in selected
        },
    }


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def reprice_existing(path: Path) -> dict[str, object]:
    """Recompute inversion diagnostics without rerunning spectral transforms."""

    result = json.loads(path.read_text(encoding="utf-8"))
    price_gate = json.loads(
        Path(result["price_gate_file"]).read_text(encoding="utf-8")
    )
    frequencies = np.asarray(result["frequencies"], dtype=float)
    weights = np.asarray(result["weights"], dtype=float)
    prices: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for configuration_name, transform in result["transforms"].items():
        baseline = np.asarray(
            [complex(*value) for value in transform["baseline_mgf"]],
            dtype=np.complex128,
        )
        derivative = np.asarray(
            [complex(*value) for value in transform["derivative_mgf"]],
            dtype=np.complex128,
        )
        prices[configuration_name] = {
            f"minimum_frequency_{minimum:g}": _characteristic_prices(
                forward=float(price_gate["forward"]),
                strikes=np.asarray(price_gate["strikes"], dtype=float),
                frequencies=frequencies,
                weights=weights,
                baseline_mgf=baseline,
                derivative_mgf=derivative,
                minimum_frequency=minimum,
            )
            for minimum in (5.0e-4, 1.0e-3, 2.0e-3)
        }
    damped_reference = {
        component: np.asarray(values, dtype=float)
        for component, values in price_gate["prices"]["reference"].items()
    }
    selected = prices["reference"]["minimum_frequency_0.001"]
    result["prices"] = prices
    result["damped_reference_prices"] = damped_reference
    result["undamped_minus_damped_reference"] = {
        component: selected[component] - damped_reference[component]
        for component in selected
    }
    path.write_text(
        json.dumps(_json_value(result), indent=2) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("price_gate_file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse-existing", action="store_true")
    parser.add_argument(
        "--configurations",
        nargs="+",
        default=("reference",),
        choices=("reference", "degree_73", "domain_plus_half", "time_comparison"),
    )
    arguments = parser.parse_args()
    if arguments.reuse_existing:
        if not arguments.output.exists():
            raise FileNotFoundError(arguments.output)
        result = reprice_existing(arguments.output)
    else:
        result = run(
            arguments.price_gate_file,
            configuration_names=tuple(arguments.configurations),
        )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    if not arguments.reuse_existing:
        arguments.output.write_text(
            json.dumps(_json_value(result), indent=2) + "\n",
            encoding="utf-8",
        )
    print(
        json.dumps(
            _json_value(result["undamped_minus_damped_reference"]),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
