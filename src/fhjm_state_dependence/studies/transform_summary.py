#!/usr/bin/env python3
"""Build compact validation tables and figures from saved case JSON files."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path("outputs/run/raw/transform")


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def main() -> None:
    global RESULTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    arguments = parser.parse_args()
    RESULTS = arguments.results_dir
    RESULTS.mkdir(parents=True, exist_ok=True)
    cases = [
        load("case_baseline_3Yx7Y.json"),
        load("case_baseline_10Yx10Y.json"),
        load("case_stress_5Yx10Y.json"),
    ]

    rows: list[dict[str, object]] = []
    for payload in cases:
        case = payload["transform"]
        for record in case["records"]:
            correction_scale = record["pde_log_derivative"]["absolute"]
            baseline_scale = record["pde_baseline_mgf"]["absolute"]
            rows.append(
                {
                    "scenario": case["scenario"],
                    "swap": case["swap"],
                    "frequency": record["frequency"],
                    "pde_log_derivative_abs": correction_scale,
                    "e1_correction_vs_pde_abs": record["e1_vs_pde_absolute_error"],
                    "e1_correction_vs_pde_relative": record["e1_vs_pde_absolute_error"] / max(correction_scale, 1.0e-16),
                    "e1_baseline_vs_pde_abs": record["baseline_e1_vs_pde_absolute_error"],
                    "e1_baseline_vs_pde_relative": record["baseline_e1_vs_pde_absolute_error"] / max(baseline_scale, 1.0e-16),
                    "e1_vs_mc_z_proxy": record["e1_vs_mc_z_proxy"],
                    "projection_tail_value_ratio": record["polynomial_projection_value_ratio"],
                }
            )
    with (RESULTS / "transform_validation.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    price_rows: list[dict[str, object]] = []
    for payload in cases:
        if "price" not in payload:
            continue
        case = payload["price"]
        price_rows.append(
            {
                "scenario": case["scenario"],
                "swap": case["swap"],
                "price_derivative_rmse": case["rmse"],
                "price_derivative_max_abs": case["maximum_absolute_error"],
                "maximum_mc_z_proxy": case["maximum_z_proxy"],
                "gamma_one_second_order_rmse": case["second_order_remainder_rmse"],
                "fourier_nodes": case["fourier_nodes"],
            }
        )
    with (RESULTS / "price_derivative_validation.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(price_rows[0]))
        writer.writeheader()
        writer.writerows(price_rows)

    # Relative transform error.  One line per validation case.
    plt.figure(figsize=(7.5, 4.8))
    for payload in cases:
        case = payload["transform"]
        frequency = np.asarray([r["frequency"] for r in case["records"]])
        relative = np.asarray([
            r["e1_vs_pde_absolute_error"] / max(r["pde_log_derivative"]["absolute"], 1.0e-16)
            for r in case["records"]
        ])
        plt.semilogy(frequency, relative, marker="o", label=f"{case['scenario']} {case['swap']}")
    plt.xlabel("Fourier frequency")
    plt.ylabel("Relative error in first-order log-transform correction")
    plt.title("E1 polynomial correction versus exact 1D PDE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "transform_relative_error.png", dpi=170)
    plt.close()

    # Separate price-derivative chart for each expiry/tenor.
    for payload in cases:
        if "price" not in payload:
            continue
        case = payload["price"]
        m = np.asarray(case["moneyness"])
        mc = np.asarray(case["mc_price_derivative"]) * 1.0e6
        se = np.asarray(case["mc_price_derivative_se"]) * 1.0e6
        transform = np.asarray(case["transform_price_derivative"]) * 1.0e6
        plt.figure(figsize=(7.5, 4.8))
        plt.errorbar(m, mc, yerr=2.0 * se, marker="o", label="MC pathwise derivative ±2 SE")
        plt.plot(m, transform, marker="x", label="first-order transform")
        plt.xlabel("Strike moneyness (terminal standard deviations)")
        plt.ylabel("Normalized call-price derivative × 10⁶")
        plt.title(f"State-loading price derivative: {case['swap']}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(RESULTS / f"price_derivative_{case['swap']}.png", dpi=170)
        plt.close()

    # Degree sensitivity for the stress case.
    stress = cases[-1]["transform"]
    frequencies = np.asarray([r["frequency"] for r in stress["records"]])
    plt.figure(figsize=(7.5, 4.8))
    for degree, errors in stress["degree_errors"].items():
        plt.semilogy(frequencies, np.asarray(errors), marker="o", label=f"degree {degree}")
    plt.xlabel("Fourier frequency")
    plt.ylabel("Absolute correction error versus PDE")
    plt.title("Non-monotone monomial projection under stress")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "stress_degree_sensitivity.png", dpi=170)
    plt.close()

    # Gamma^2 scaling of the exact pathwise transform remainder.
    gamma = load("gamma_scaling.json")
    x = np.asarray([r["gamma"] for r in gamma["rows"]])
    y = np.asarray([r["mgf_remainder_abs"] for r in gamma["rows"]])
    plt.figure(figsize=(7.5, 4.8))
    plt.loglog(x, y, marker="o", label="observed remainder")
    reference = y[-1] * (x / x[-1]) ** 2
    plt.loglog(x, reference, linestyle="--", label="quadratic reference")
    plt.xlabel("Loading homotopy γ")
    plt.ylabel("|M(γ) − M(0) − γ M′(0)|")
    plt.title("First-order truncation has quadratic remainder")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "gamma_quadratic_scaling.png", dpi=170)
    plt.close()

    summary = {
        "transform_rows": len(rows),
        "price_cases": price_rows,
        "symbolic_check": load("symbolic_check.json"),
        "y_loading_validation": load("y_loading_validation.json"),
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
