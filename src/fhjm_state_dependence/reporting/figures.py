"""Generate the eight vector figures from a normalized result tree."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from fhjm_state_dependence._project import project_root

os.environ.setdefault(
    "MPLCONFIGDIR", str(project_root() / "build" / "matplotlib")
)
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib as mpl
import numpy as np
import pandas as pd

from fhjm_state_dependence.calibration.model import Curve

mpl.use("Agg")
import matplotlib.pyplot as plt

mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42

FIGURE_NAMES = (
    "gamma_quadratic_scaling.pdf",
    "nonflat_curve.pdf",
    "phase7_singular_spectra.pdf",
    "price_derivative_10Yx10Y.pdf",
    "stress_degree_sensitivity.pdf",
    "transform_relative_error.pdf",
    "v2_holdout_rmse.pdf",
    "validity_boundary.pdf",
)

SCENARIO_LABELS = {
    "paper_moderate": "Moderate",
    "negative_skew": "Negative skew",
    "multi_bucket": "Two buckets",
}


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _finish(fig: plt.Figure, path: Path, *, tight_bbox: bool = False) -> None:
    fig.tight_layout()
    metadata = {"CreationDate": None, "ModDate": None}
    kwargs = {"bbox_inches": "tight"} if tight_bbox else {}
    fig.savefig(path, metadata=metadata, **kwargs)
    plt.close(fig)


def _ordinary_holdout(results: Path, output: Path) -> None:
    scenarios = list(SCENARIO_LABELS)
    frozen: list[float] = []
    corrected: list[float] = []
    for scenario in scenarios:
        payload = _json(results / "calibration" / "ordinary" / f"{scenario}.json")
        frozen.append(payload["models"]["frozen"]["held_out"]["normal_vol_rmse_bp"])
        corrected.append(
            payload["models"]["corrected"]["held_out"]["normal_vol_rmse_bp"]
        )
    x = np.arange(len(scenarios))
    width = 0.36
    fig, ax = plt.subplots(figsize=(6.8, 3.7))
    ax.bar(x - width / 2, frozen, width, label="Frozen E1", color="#9aa0a6")
    ax.bar(x + width / 2, corrected, width, label="Corrected E1", color="#3269a8")
    ax.set_xticks(x, [SCENARIO_LABELS[item] for item in scenarios])
    ax.set_ylabel("Held-out RMSE (normal-vol bp)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    _finish(fig, output / "v2_holdout_rmse.pdf")


def _singular_spectra(results: Path, output: Path) -> None:
    summary = _json(results / "uncertainty" / "calibration_uncertainty.json")
    fig, axes = plt.subplots(
        1, len(summary["scenarios"]), figsize=(7.4, 3.2), squeeze=False
    )
    for ax, (scenario, scenario_result) in zip(
        axes[0], summary["scenarios"].items(), strict=True
    ):
        family = scenario_result["families"]["qmc"]
        values = np.asarray([])
        for model_name, marker in (("frozen", "o"), ("corrected", "s")):
            values = np.asarray(
                family["models"][model_name]["singular_values"]["mean"]
            )
            ax.semilogy(
                np.arange(1, len(values) + 1),
                values / values[0],
                marker=marker,
                label=model_name.capitalize(),
            )
        ax.set_title(SCENARIO_LABELS[scenario])
        ax.set_xlabel("Singular-value index")
        ax.set_xticks(np.arange(1, len(values) + 1))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Singular value / largest singular value")
    axes[0][-1].legend(frameon=False, loc="best")
    _finish(fig, output / "phase7_singular_spectra.pdf")


def _transform_figures(results: Path, output: Path) -> None:
    transform = results / "transform"
    cases = [
        _json(transform / "case_baseline_3Yx7Y.json"),
        _json(transform / "case_baseline_10Yx10Y.json"),
        _json(transform / "case_stress_5Yx10Y.json"),
    ]
    fig, ax = plt.subplots(figsize=(7.7, 4.8))
    for case in cases:
        records = case["transform"]["records"]
        frequencies = np.asarray([record["frequency"] for record in records])
        relative_errors = np.asarray(
            [
                record["e1_vs_pde_absolute_error"]
                / max(record["pde_log_derivative"]["absolute"], 1.0e-30)
                for record in records
            ]
        )
        label = f"{case['transform']['scenario']} {case['transform']['swap']}"
        ax.semilogy(frequencies, relative_errors, marker="o", label=label)
    ax.set_xlabel("Fourier frequency")
    ax.set_ylabel("Relative error in first-order log-transform correction")
    ax.set_title("E1 polynomial correction versus exact 1D PDE")
    ax.legend()
    _finish(fig, output / "transform_relative_error.pdf", tight_bbox=True)

    price = cases[1]["price"]
    moneyness = np.asarray(price["moneyness"])
    monte_carlo = 1.0e6 * np.asarray(price["mc_price_derivative"])
    standard_error = 1.0e6 * np.asarray(price["mc_price_derivative_se"])
    correction = 1.0e6 * np.asarray(price["transform_price_derivative"])
    fig, ax = plt.subplots(figsize=(7.7, 4.8))
    ax.errorbar(
        moneyness,
        monte_carlo,
        yerr=2.0 * standard_error,
        marker="o",
        label=r"MC pathwise derivative $\pm 2$ SE",
    )
    ax.plot(moneyness, correction, marker="x", label="First-order transform")
    ax.set_xlabel("Strike moneyness (terminal standard deviations)")
    ax.set_ylabel(r"Normalized call-price derivative $\times 10^6$")
    ax.set_title("State-loading price derivative: 10Yx10Y")
    ax.legend()
    _finish(fig, output / "price_derivative_10Yx10Y.pdf", tight_bbox=True)

    stress = cases[2]["transform"]
    frequencies = np.asarray([record["frequency"] for record in stress["records"]])
    fig, ax = plt.subplots(figsize=(7.7, 4.8))
    for degree in ("3", "4", "6", "8", "10"):
        ax.semilogy(
            frequencies,
            np.asarray(stress["degree_errors"][degree]),
            marker="o",
            label=f"degree {degree}",
        )
    ax.set_xlabel("Fourier frequency")
    ax.set_ylabel("Absolute correction error versus PDE")
    ax.set_title("Non-monotone monomial projection under stress")
    ax.legend()
    _finish(fig, output / "stress_degree_sensitivity.pdf", tight_bbox=True)

    rows = _json(transform / "gamma_scaling.json")["rows"]
    gamma = np.asarray([row["gamma"] for row in rows])
    remainder = np.asarray([row["mgf_remainder_abs"] for row in rows])
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.loglog(gamma, remainder, marker="o", label="Observed remainder")
    ax.loglog(
        gamma,
        remainder[0] * gamma**2,
        linestyle="--",
        label="Quadratic reference",
    )
    ax.set_xlabel(r"Auxiliary loading scale $\gamma$")
    ax.set_ylabel(r"$|M(\gamma)-M(0)-\gamma M'(0)|$")
    ax.set_title("First-order truncation has quadratic remainder")
    ax.legend()
    _finish(fig, output / "gamma_quadratic_scaling.pdf", tight_bbox=True)


def _nonflat_curve(config_root: Path, output: Path) -> None:
    config = _json(config_root / "nonflat_curve.json")["curve"]
    curve = Curve(
        node_times=tuple(config["maturity_years"]),
        node_zero_rates=tuple(config["zero_rate"]),
    )
    maturities = np.linspace(0.0, 30.0, 601)
    zeros = curve.zero_rate(maturities)
    discounts = curve.discount(maturities)
    forwards = curve.instantaneous_forward(maturities)
    if not (
        np.all(discounts > 0.0)
        and np.all(np.diff(discounts) <= 0.0)
        and np.all(np.isfinite(zeros))
        and np.all(np.isfinite(forwards))
        and np.min(forwards) > 0.0
        and np.max(forwards) < 0.10
    ):
        raise RuntimeError("The prespecified non-flat curve failed its checks")
    fig, axes = plt.subplots(3, 1, figsize=(6.4, 6.6), sharex=True)
    axes[0].plot(maturities, discounts, color="#2b5c8a")
    axes[0].set_ylabel("Discount factor")
    axes[1].plot(maturities, 100.0 * zeros, color="#3a7d44")
    axes[1].set_ylabel(r"Zero rate (\%)")
    axes[2].plot(maturities, 100.0 * forwards, color="#9a4d24")
    axes[2].set_ylabel(r"Forward rate (\%)")
    axes[2].set_xlabel("Maturity (years)")
    for axis in axes:
        axis.grid(alpha=0.25)
    _finish(fig, output / "nonflat_curve.pdf")


def _validity_boundary(results: Path, config_root: Path, output: Path) -> None:
    claims = pd.read_csv(results / "boundary" / "results.csv")
    calibrations = pd.read_csv(results / "boundary" / "calibration.csv")
    config = _json(config_root / "boundary_study.json")
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 8.0), sharex=True)
    for column, label in (
        ("nonlinear_loading_Taylor_remainder_rms_ratio", "Loading Taylor"),
        ("annuity_drift_remainder_rms_ratio", "Frozen drift"),
        ("gamma_one_first_order_remainder_rms_ratio", "First-order truncation"),
        ("active_analytical_residual_rms_ratio", "Representation error"),
    ):
        axes[0].plot(claims["u"], claims[column], marker="o", label=label)
    axes[0].axhline(0.05, color="black", linestyle="--", linewidth=0.8)
    axes[0].axhline(0.10, color="black", linestyle=":", linewidth=0.8)
    axes[0].set_ylabel("Ratio to loading effect")
    axes[0].legend(ncol=2, fontsize=8)
    threshold = config["fixed_acceptance_thresholds"][
        "maximum_quote_level_active_analytical_residual_bp"
    ]
    axes[1].plot(
        claims["u"],
        claims["active_analytical_residual_maximum_absolute_bp"],
        marker="o",
        color="#9a4d24",
    )
    axes[1].errorbar(
        claims["u"],
        claims["active_analytical_residual_maximum_absolute_bp"],
        yerr=claims["active_analytical_residual_maximum_se_bp"],
        fmt="none",
        color="#9a4d24",
        capsize=2,
        linewidth=0.8,
    )
    axes[1].axhline(threshold, color="black", linestyle="--", linewidth=0.8)
    axes[1].set_ylabel("Max residual (bp)")
    axes[2].plot(
        calibrations["u"],
        calibrations["frozen_heldout_rmse_bp"],
        marker="o",
        label="Frozen",
    )
    axes[2].plot(
        calibrations["u"],
        calibrations["corrected_heldout_rmse_bp"],
        marker="o",
        label="Corrected",
    )
    axes[2].legend()
    axes[2].set_ylabel("Held-out RMSE (bp)")
    axes[2].set_xlabel("Interpolation coordinate $u$")
    for axis in axes:
        axis.grid(alpha=0.25)
    _finish(fig, output / "validity_boundary.pdf")


def generate_figures(results_root: Path, config_root: Path, output: Path) -> None:
    """Generate the complete deterministic figure set."""
    output.mkdir(parents=True, exist_ok=True)
    _ordinary_holdout(results_root, output)
    _singular_spectra(results_root, output)
    _transform_figures(results_root, output)
    _nonflat_curve(config_root, output)
    _validity_boundary(results_root, config_root, output)
    actual = tuple(sorted(path.name for path in output.glob("*.pdf")))
    if actual != tuple(sorted(FIGURE_NAMES)):
        raise RuntimeError(f"Unexpected figure set: {actual}")


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    options = parser.parse_args(arguments)
    generate_figures(
        options.results_dir.resolve(),
        options.config_dir.resolve(),
        options.output_dir.resolve(),
    )


if __name__ == "__main__":
    main()
