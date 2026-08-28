#!/usr/bin/env python3
"""Combine the independent Phase-6 convergence and Monte Carlo checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _maximum_bp(values: np.ndarray, vegas: np.ndarray) -> float:
    return float(np.max(np.abs(values / vegas / 1.0e-4)))


def summarize(
    *,
    coarse_file: Path,
    refined_file: Path,
    final_file: Path,
    characteristic_mc_file: Path,
    price_mc_file: Path,
) -> dict[str, object]:
    coarse = json.loads(coarse_file.read_text(encoding="utf-8"))
    refined = json.loads(refined_file.read_text(encoding="utf-8"))
    final = json.loads(final_file.read_text(encoding="utf-8"))
    characteristic_mc = json.loads(
        characteristic_mc_file.read_text(encoding="utf-8")
    )
    price_mc = json.loads(price_mc_file.read_text(encoding="utf-8"))
    forward = float(coarse["forward"])
    strikes = np.asarray(coarse["strikes"], dtype=float)
    expiry = float(coarse["swap"]["expiry"])
    standard_deviation = float(coarse["standard_deviation_proxy"])
    d = (forward - strikes) / standard_deviation
    vegas = np.sqrt(expiry) * np.exp(-0.5 * d * d) / np.sqrt(2.0 * np.pi)
    vegas = np.maximum(
        vegas,
        0.2 * np.sqrt(expiry) / np.sqrt(2.0 * np.pi),
    )

    fixed_mesh = coarse[
        "maximum_normal_volatility_equivalent_difference_bp"
    ]
    degree_bp = float(fixed_mesh["degree_73"]["corrected"])
    domain_bp = float(fixed_mesh["domain_plus_half"]["corrected"])
    time_bp = float(fixed_mesh["time_comparison"]["corrected"])
    contour_bp = float(coarse["final_contour_change_bp"])
    mesh_change_key = (
        "step_0.0125_minus_step_0.025"
        if "step_0.0125_minus_step_0.025" in final
        else "step_0.025_minus_step_0.05"
    )
    mesh_bp = _maximum_bp(np.asarray(final[mesh_change_key]["corrected"]), vegas)
    damped_characteristic_bp = _maximum_bp(
        np.asarray(
            refined["fine_characteristic_minus_fine_damped"]["corrected"]
        ),
        vegas,
    )

    final_prices = {
        component: np.asarray(values, dtype=float)
        for component, values in final["prices"].items()
    }
    price_mc_diagnostics: dict[str, object] = {}
    for component in ("baseline", "derivative"):
        replicates = np.asarray(
            price_mc["richardson_price_replicates"][component],
            dtype=float,
        )
        mean = np.mean(replicates, axis=0)
        standard_error = np.std(replicates, axis=0, ddof=1) / np.sqrt(
            replicates.shape[0]
        )
        difference = final_prices[component] - mean
        price_mc_diagnostics[component] = {
            "maximum_absolute_normal_volatility_equivalent_difference_bp": (
                _maximum_bp(difference, vegas)
            ),
            "maximum_absolute_z_score": float(
                np.max(np.abs(difference) / np.maximum(standard_error, 1.0e-16))
            ),
        }
    characteristic_baseline_z = float(
        np.max(characteristic_mc["comparisons"]["baseline"]["absolute_z_score"])
    )
    characteristic_derivative_z = float(
        np.max(characteristic_mc["comparisons"]["derivative"]["absolute_z_score"])
    )
    corrected = final_prices["corrected"]
    price_shape = {
        "minimum_call_price": float(np.min(corrected)),
        "maximum_call_increase": float(np.max(np.diff(corrected))),
        "minimum_call_convexity": float(np.min(np.diff(corrected, n=2))),
    }
    thresholds = {
        "deterministic_refinement_bp": 0.01,
        "monte_carlo_z_score": 3.0,
        "call_shape_tolerance": 1.0e-10,
    }
    checks = {
        "degree": degree_bp <= thresholds["deterministic_refinement_bp"],
        "domain": domain_bp <= thresholds["deterministic_refinement_bp"],
        "time": time_bp <= thresholds["deterministic_refinement_bp"],
        "contour_extent": contour_bp <= thresholds["deterministic_refinement_bp"],
        "quadrature_mesh": mesh_bp <= thresholds["deterministic_refinement_bp"],
        "damped_vs_characteristic": (
            damped_characteristic_bp <= thresholds["deterministic_refinement_bp"]
        ),
        "characteristic_baseline_mc": (
            characteristic_baseline_z <= thresholds["monte_carlo_z_score"]
        ),
        "characteristic_derivative_mc": (
            characteristic_derivative_z <= thresholds["monte_carlo_z_score"]
        ),
        "payoff_baseline_mc": (
            price_mc_diagnostics["baseline"]["maximum_absolute_z_score"]
            <= thresholds["monte_carlo_z_score"]
        ),
        "payoff_derivative_mc": (
            price_mc_diagnostics["derivative"]["maximum_absolute_z_score"]
            <= thresholds["monte_carlo_z_score"]
        ),
        "call_nonnegative": (
            price_shape["minimum_call_price"]
            >= -thresholds["call_shape_tolerance"]
        ),
        "call_monotone": (
            price_shape["maximum_call_increase"]
            <= thresholds["call_shape_tolerance"]
        ),
        "call_convex": (
            price_shape["minimum_call_convexity"]
            >= -thresholds["call_shape_tolerance"]
        ),
    }
    return {
        "gate": 6,
        "scenario": coarse["scenario"],
        "swap": coarse["swap"],
        "maximum_normal_volatility_equivalent_refinement_bp": {
            "degree_73_to_81": degree_bp,
            "domain_margin_half_to_one": domain_bp,
            "time": time_bp,
            "contour_extent": contour_bp,
            "final_transformed_step": mesh_bp,
            "damped_to_characteristic": damped_characteristic_bp,
        },
        "characteristic_mc_maximum_z_score": {
            "baseline": characteristic_baseline_z,
            "derivative": characteristic_derivative_z,
        },
        "payoff_mc": price_mc_diagnostics,
        "price_shape": price_shape,
        "thresholds": thresholds,
        "checks": checks,
        "gate_passed": all(checks.values()),
        "evidence": {
            "coarse": str(coarse_file),
            "quadrature_0.05": str(refined_file),
            "quadrature_final": str(final_file),
            "characteristic_mc": str(characteristic_mc_file),
            "payoff_mc": str(price_mc_file),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coarse", type=Path, required=True)
    parser.add_argument("--refined", type=Path, required=True)
    parser.add_argument("--final", type=Path, required=True)
    parser.add_argument("--characteristic-mc", type=Path, required=True)
    parser.add_argument("--price-mc", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    result = summarize(
        coarse_file=arguments.coarse,
        refined_file=arguments.refined,
        final_file=arguments.final,
        characteristic_mc_file=arguments.characteristic_mc,
        price_mc_file=arguments.price_mc,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
