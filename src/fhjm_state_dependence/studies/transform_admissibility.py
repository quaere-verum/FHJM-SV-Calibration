#!/usr/bin/env python3
"""Run Gate-1 transform-domain and price-admissibility checks."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from fhjm_state_dependence._project import project_root
from fhjm_state_dependence.transform.admissibility import (
    audit_density_and_calls,
    invert_characteristic_density,
)
from fhjm_state_dependence.transform.model import (
    Curve,
    Schedule,
    StructuralParameters,
    SwapSpec,
    initial_forward_and_annuity,
    prepare_coefficients,
)
from fhjm_state_dependence.transform.transform import TransformSettings, solve_transform

ROOT = project_root()


def complex_record(value: complex) -> dict[str, float]:
    return {"real": float(value.real), "imag": float(value.imag), "absolute": float(abs(value))}


def reconstruction(result, name: str) -> complex:
    if name == "frozen":
        return complex(np.exp(result.baseline_log_mgf))
    if name == "additive":
        return complex(result.additive_mgf)
    if name == "exponentiated_resummation":
        return complex(result.exponential_mgf)
    raise ValueError(name)


def transform_domain_checks(coefficients, settings, name: str) -> dict[str, object]:
    zero = reconstruction(solve_transform(coefficients, 0.0j, settings=settings), name)
    phi = -0.5 + 13.0j
    upper = reconstruction(solve_transform(coefficients, phi, settings=settings), name)
    lower = reconstruction(solve_transform(coefficients, np.conj(phi), settings=settings), name)

    h = 0.025
    values = {
        multiplier: reconstruction(
            solve_transform(coefficients, complex(multiplier * h), settings=settings), name
        )
        for multiplier in (-2, -1, 1, 2)
    }
    derivative = (
        values[-2] - 8.0 * values[-1] + 8.0 * values[1] - values[2]
    ) / (12.0 * h)
    implied_increment_mean = -derivative
    return {
        "m_zero": complex_record(zero),
        "normalization_error": float(abs(zero - 1.0)),
        "conjugacy_error": float(abs(lower - np.conj(upper))),
        "implied_increment_mean": complex_record(implied_increment_mean),
        "martingale_first_moment_error": float(abs(implied_increment_mean)),
        "finite_difference_step": h,
    }


def write_csv(path: Path, header: list[str], rows: list[list[float]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "run" / "raw" / "transform" / "admissibility",
    )
    parser.add_argument("--frequency-maximum", type=float, default=800.0)
    parser.add_argument("--frequency-count", type=int, default=401)
    args = parser.parse_args()
    if args.frequency_maximum <= 0.0 or args.frequency_count < 41:
        raise ValueError("frequency grid must have a positive maximum and at least 41 nodes")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    swap = SwapSpec("3Yx7Y", 3.0, 7.0)
    curve = Curve(0.025)
    structural = StructuralParameters(0.06, 0.25, 0.40, 1.0, 1.0)
    schedule = Schedule(
        np.asarray([0.012]),
        np.asarray([-0.20]),
        np.asarray([0.30]),
        np.asarray([]),
    )
    coefficients = prepare_coefficients(
        swap=swap,
        curve=curve,
        structural=structural,
        schedule=schedule,
        steps_per_year=16,
    )
    forward, _ = initial_forward_and_annuity(
        swap=swap, curve=curve, structural=structural
    )
    settings = TransformSettings(
        polynomial_degree=8,
        correction_mode="x",
        relative_tolerance=2.0e-9,
        absolute_tolerance=2.0e-11,
        maximum_step=0.04,
        diagnostic_time_points=3,
        collect_diagnostics=False,
    )
    frequencies = np.linspace(0.0, args.frequency_maximum, args.frequency_count)
    started = time.perf_counter()
    transform_results = []
    for index, frequency in enumerate(frequencies):
        transform_results.append(
            solve_transform(coefficients, -1j * frequency, settings=settings)
        )
        if index and index % 50 == 0:
            print(f"characteristic nodes: {index}/{frequencies.size - 1}", flush=True)

    standard_deviation_proxy = float(
        np.sqrt(np.trapezoid((coefficients.mean_sigma * coefficients.loading_0) ** 2, coefficients.times))
    )
    increments = standard_deviation_proxy * np.linspace(-10.0, 10.0, 801)
    strikes = forward + standard_deviation_proxy * np.linspace(-9.5, 9.5, 381)
    names = ("frozen", "additive", "exponentiated_resummation")
    payload: dict[str, object] = {
        "convention": "M(phi)=E[exp(-phi*(S_T-S_0))]",
        "scenario": "ordinary 3Yx7Y",
        "forward": forward,
        "standard_deviation_proxy": standard_deviation_proxy,
        "frequency_maximum": args.frequency_maximum,
        "frequency_count": args.frequency_count,
        "frequency_step": float(frequencies[1] - frequencies[0]),
        "reconstructions": {},
    }

    density_columns: dict[str, np.ndarray] = {}
    call_columns: dict[str, np.ndarray] = {}
    for name in names:
        characteristic = np.asarray(
            [reconstruction(result, name) for result in transform_results],
            dtype=np.complex128,
        )
        density = invert_characteristic_density(
            increments=increments,
            frequencies=frequencies,
            characteristic_values=characteristic,
        )
        diagnostics, calls = audit_density_and_calls(
            forward=forward,
            strikes=strikes,
            increments=increments,
            density=density,
        )
        transform_checks = transform_domain_checks(coefficients, settings, name)
        record = {
            "label": (
                "literal first-order approximation"
                if name == "additive"
                else "higher-order resummation; not selected as the theory"
                if name == "exponentiated_resummation"
                else "frozen E1 baseline"
            ),
            "characteristic_tail_absolute": float(abs(characteristic[-1])),
            "transform_domain": transform_checks,
            "density_and_calls": diagnostics.to_dict(),
        }
        payload["reconstructions"][name] = record
        density_columns[name] = density
        call_columns[name] = calls

    gaussian_characteristic = np.exp(
        -0.5 * standard_deviation_proxy**2 * frequencies**2
    )
    gaussian_density = invert_characteristic_density(
        increments=increments,
        frequencies=frequencies,
        characteristic_values=gaussian_characteristic,
    )
    gaussian_diagnostics, gaussian_calls = audit_density_and_calls(
        forward=forward,
        strikes=strikes,
        increments=increments,
        density=gaussian_density,
    )
    payload["gaussian_quadrature_control"] = {
        "characteristic_tail_absolute": float(abs(gaussian_characteristic[-1])),
        "density_and_calls": gaussian_diagnostics.to_dict(),
    }
    density_columns["gaussian_control"] = gaussian_density
    call_columns["gaussian_control"] = gaussian_calls

    thresholds = {
        "normalization_error": 1.0e-11,
        "conjugacy_error": 2.0e-9,
        "martingale_first_moment_error": 2.0e-8,
        "density_mass_error": 2.0e-5,
        "negative_density_mass": 2.0e-6,
        "call_minimum": -2.0e-8,
        "maximum_call_increase": 2.0e-8,
        "minimum_call_convexity": -2.0e-4,
        "deep_limit_error": 2.0e-7,
    }
    failures: list[str] = []
    for name in names:
        record = payload["reconstructions"][name]
        domain = record["transform_domain"]
        shape = record["density_and_calls"]
        comparisons = {
            "normalization_error": domain["normalization_error"] <= thresholds["normalization_error"],
            "conjugacy_error": domain["conjugacy_error"] <= thresholds["conjugacy_error"],
            "martingale_first_moment_error": domain["martingale_first_moment_error"] <= thresholds["martingale_first_moment_error"],
            "density_mass_error": abs(shape["density_mass"] - 1.0) <= thresholds["density_mass_error"],
            "negative_density_mass": shape["negative_density_mass"] <= thresholds["negative_density_mass"],
            "call_minimum": shape["call_minimum"] >= thresholds["call_minimum"],
            "maximum_call_increase": shape["maximum_call_increase"] <= thresholds["maximum_call_increase"],
            "minimum_call_convexity": shape["minimum_call_convexity"] >= thresholds["minimum_call_convexity"],
            "deep_in_the_money_error": abs(shape["deep_in_the_money_error"]) <= thresholds["deep_limit_error"],
            "deep_out_of_the_money_value": abs(shape["deep_out_of_the_money_value"]) <= thresholds["deep_limit_error"],
        }
        record["threshold_checks"] = comparisons
        failures.extend(f"{name}: {key}" for key, passed in comparisons.items() if not passed)
    payload["thresholds"] = thresholds
    payload["gate_passed"] = not failures
    payload["failures"] = failures
    payload["elapsed_seconds"] = time.perf_counter() - started

    write_csv(
        output_dir / "admissibility_density.csv",
        ["increment", *density_columns],
        [
            [float(value), *(float(density_columns[name][index]) for name in density_columns)]
            for index, value in enumerate(increments)
        ],
    )
    write_csv(
        output_dir / "admissibility_calls.csv",
        ["strike", *call_columns],
        [
            [float(value), *(float(call_columns[name][index]) for name in call_columns)]
            for index, value in enumerate(strikes)
        ],
    )
    (output_dir / "admissibility.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(json.dumps({"gate_passed": not failures, "failures": failures, "elapsed_seconds": payload["elapsed_seconds"]}, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
