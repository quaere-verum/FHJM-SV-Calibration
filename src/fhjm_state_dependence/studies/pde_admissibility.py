#!/usr/bin/env python3
"""Audit one representative additive PDE reconstruction without clipping."""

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
from fhjm_state_dependence.transform.batched_pde import (
    BatchedPDESettings,
    solve_first_variation_pde_batch,
)
from fhjm_state_dependence.transform.model import (
    Curve,
    Schedule,
    StructuralParameters,
    SwapSpec,
    initial_forward_and_annuity,
    prepare_coefficients,
)

ROOT = project_root()


def _complex_record(value: complex) -> dict[str, float]:
    return {
        "real": float(value.real),
        "imaginary": float(value.imag),
        "absolute": float(abs(value)),
    }


def _write_csv(path: Path, header: list[str], rows: list[list[float]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def _reconstructions(result) -> dict[str, np.ndarray]:
    return {
        "frozen_pde": np.asarray(result.baseline_mgf, dtype=np.complex128),
        "additive_pde": np.asarray(
            result.baseline_mgf + result.derivative_mgf,
            dtype=np.complex128,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "run" / "raw" / "pde_admissibility",
    )
    parser.add_argument("--frequency-maximum", type=float, default=800.0)
    parser.add_argument("--frequency-count", type=int, default=401)
    args = parser.parse_args()
    if args.frequency_maximum <= 0.0 or args.frequency_count < 41:
        raise ValueError("frequency grid must have a positive maximum and at least 41 nodes")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    swap = SwapSpec("1Yx5Y", 1.0, 5.0)
    curve = Curve(0.025)
    structural = StructuralParameters(0.06, 0.25, 0.40, 1.0, 1.0)
    schedule = Schedule(
        alpha=np.asarray([0.012]),
        beta=np.asarray([-0.20]),
        epsilon=np.asarray([0.30]),
        knot_times=np.asarray([]),
    )
    coefficients = prepare_coefficients(
        swap=swap,
        curve=curve,
        structural=structural,
        schedule=schedule,
        steps_per_year=128,
    )
    settings = BatchedPDESettings(
        log_sigma_minimum=-4.5,
        log_sigma_maximum=2.3,
        spatial_points=401,
        time_steps_per_year=128,
        correction_mode="xy",
    )
    forward, _ = initial_forward_and_annuity(
        swap=swap,
        curve=curve,
        structural=structural,
    )
    frequencies = np.linspace(0.0, args.frequency_maximum, args.frequency_count)
    started = time.perf_counter()
    characteristic_result = solve_first_variation_pde_batch(
        coefficients,
        -1j * frequencies,
        settings=settings,
    )
    characteristic = _reconstructions(characteristic_result)

    h = 0.025
    domain_arguments = np.asarray(
        [0.0j, -0.5 + 13.0j, -0.5 - 13.0j, -2 * h, -h, h, 2 * h],
        dtype=np.complex128,
    )
    domain = _reconstructions(
        solve_first_variation_pde_batch(
            coefficients,
            domain_arguments,
            settings=settings,
        )
    )

    standard_deviation_proxy = float(
        np.sqrt(
            np.trapezoid(
                (coefficients.mean_sigma * coefficients.loading_0) ** 2,
                coefficients.times,
            )
        )
    )
    increments = standard_deviation_proxy * np.linspace(-10.0, 10.0, 801)
    strikes = forward + standard_deviation_proxy * np.linspace(-9.5, 9.5, 381)
    thresholds = json.loads(
        (ROOT / "config" / "nonflat_curve.json").read_text(
            encoding="utf-8"
        )
    )["admissibility_thresholds"]
    thresholds.pop("source", None)
    payload: dict[str, object] = {
        "convention": "M(phi)=E[exp(-phi*(S_T-S_0))]",
        "scope": "representative 1Yx5Y moderate PDE route; not a claim for every regime",
        "swap": {
            "name": swap.name,
            "expiry": swap.expiry,
            "tenor": swap.tenor,
        },
        "schedule": {
            "alpha": schedule.alpha.tolist(),
            "beta": schedule.beta.tolist(),
            "epsilon": schedule.epsilon.tolist(),
        },
        "pde_settings": {
            "log_sigma_minimum": settings.log_sigma_minimum,
            "log_sigma_maximum": settings.log_sigma_maximum,
            "spatial_points": settings.spatial_points,
            "time_steps_per_year": settings.time_steps_per_year,
            "correction_mode": settings.correction_mode,
        },
        "frequency_maximum": args.frequency_maximum,
        "frequency_count": args.frequency_count,
        "standard_deviation_proxy": standard_deviation_proxy,
        "reconstructions": {},
        "thresholds": thresholds,
    }
    density_columns: dict[str, np.ndarray] = {}
    call_columns: dict[str, np.ndarray] = {}
    failures: list[str] = []
    for name, values in characteristic.items():
        density = invert_characteristic_density(
            increments=increments,
            frequencies=frequencies,
            characteristic_values=values,
        )
        diagnostics, calls = audit_density_and_calls(
            forward=forward,
            strikes=strikes,
            increments=increments,
            density=density,
        )
        domain_values = domain[name]
        derivative = (
            domain_values[3]
            - 8.0 * domain_values[4]
            + 8.0 * domain_values[5]
            - domain_values[6]
        ) / (12.0 * h)
        checks = {
            "normalization_error": float(abs(domain_values[0] - 1.0)),
            "conjugacy_error": float(abs(domain_values[2] - np.conj(domain_values[1]))),
            "martingale_first_moment_error": float(abs(derivative)),
        }
        shape = diagnostics.to_dict()
        comparisons = {
            "normalization_error": checks["normalization_error"]
            <= thresholds["normalization_error"],
            "conjugacy_error": checks["conjugacy_error"]
            <= thresholds["conjugacy_error"],
            "martingale_first_moment_error": checks["martingale_first_moment_error"]
            <= thresholds["martingale_first_moment_error"],
            "density_mass_error": abs(shape["density_mass"] - 1.0)
            <= thresholds["density_mass_error"],
            "negative_density_mass": shape["negative_density_mass"]
            <= thresholds["negative_density_mass"],
            "call_minimum": shape["call_minimum"] >= thresholds["call_minimum"],
            "maximum_call_increase": shape["maximum_call_increase"]
            <= thresholds["maximum_call_increase"],
            "minimum_call_convexity": shape["minimum_call_convexity"]
            >= thresholds["minimum_call_convexity"],
            "deep_in_the_money_error": abs(shape["deep_in_the_money_error"])
            <= thresholds["deep_limit_error"],
            "deep_out_of_the_money_value": abs(shape["deep_out_of_the_money_value"])
            <= thresholds["deep_limit_error"],
        }
        failures.extend(
            f"{name}: {check}" for check, passed in comparisons.items() if not passed
        )
        payload["reconstructions"][name] = {
            "characteristic_tail_absolute": float(abs(values[-1])),
            "transform_domain": {
                "m_zero": _complex_record(domain_values[0]),
                "normalization_error": checks["normalization_error"],
                "conjugacy_error": checks["conjugacy_error"],
                "implied_increment_mean": _complex_record(-derivative),
                "martingale_first_moment_error": checks[
                    "martingale_first_moment_error"
                ],
                "finite_difference_step": h,
            },
            "density_and_calls": shape,
            "threshold_checks": comparisons,
        }
        density_columns[name] = density
        call_columns[name] = calls

    payload["gate_passed"] = not failures
    payload["failures"] = failures
    payload["elapsed_seconds"] = time.perf_counter() - started
    _write_csv(
        output_dir / "density.csv",
        ["increment", *density_columns],
        [
            [
                float(increment),
                *(float(density_columns[name][index]) for name in density_columns),
            ]
            for index, increment in enumerate(increments)
        ],
    )
    _write_csv(
        output_dir / "calls.csv",
        ["strike", *call_columns],
        [
            [
                float(strike),
                *(float(call_columns[name][index]) for name in call_columns),
            ]
            for index, strike in enumerate(strikes)
        ],
    )
    (output_dir / "audit.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "gate_passed": payload["gate_passed"],
                "failures": failures,
                "elapsed_seconds": payload["elapsed_seconds"],
            },
            indent=2,
        )
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
