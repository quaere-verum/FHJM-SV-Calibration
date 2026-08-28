#!/usr/bin/env python3
"""Summarize an accepted Phase 4/5 decomposition and its time correction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fhjm_state_dependence.studies.pde_pricer_validation import _json_value

COMPONENTS = (
    "B_minus_A",
    "C_minus_B",
    "D_minus_C",
    "F_minus_E",
    "G_minus_G0",
    "G_minus_F_aligned",
    "B_minus_F",
    "B_minus_G",
    "C_minus_Q",
    "gamma_one_remainder",
)


def _maximum_absolute(frame: pd.DataFrame, column: str) -> float:
    return float(np.max(np.abs(frame[column].to_numpy(dtype=float))))


def _normal_volatility_se_bp(frame: pd.DataFrame, component: str) -> np.ndarray:
    bp_column = f"{component}_normal_vol_bp_se"
    if bp_column in frame:
        return frame[bp_column].to_numpy(dtype=float)
    if component in {"B_minus_F", "B_minus_G"}:
        return _normal_volatility_se_bp(frame, "B_minus_A")
    price_column = f"{component}_price"
    price_se_column = f"{component}_price_se"
    if price_column not in frame or price_se_column not in frame:
        raise KeyError(f"No per-quote uncertainty is available for {component}")
    price = frame[price_column].to_numpy(dtype=float)
    bp = frame[f"{component}_normal_vol_bp"].to_numpy(dtype=float)
    scale = np.divide(bp, price, out=np.full_like(bp, np.nan), where=price != 0.0)
    if np.any(~np.isfinite(scale)):
        raise ValueError(f"Cannot infer the price-to-bp scale for {component}")
    return frame[price_se_column].to_numpy(dtype=float) * np.abs(scale)


def _time_corrected_residuals(
    decomposition: pd.DataFrame,
    convergence: pd.DataFrame,
) -> tuple[pd.DataFrame, int, int]:
    levels = sorted(convergence["level_steps_per_year"].astype(int).unique())
    if len(levels) < 2:
        raise ValueError("At least two convergence levels are required")
    previous, finest = levels[-2:]
    correction = convergence.loc[
        (convergence["component"] == "B_minus_A")
        & (convergence["level_steps_per_year"].astype(int) == previous),
        [
            "scenario",
            "instrument",
            "moneyness_sd",
            "paired_minus_finest_normal_vol_bp",
            "paired_minus_finest_normal_vol_se_bp",
        ],
    ].copy()
    correction["richardson_correction_normal_vol_bp"] = -correction.pop(
        "paired_minus_finest_normal_vol_bp"
    ).astype(float)
    correction = correction.rename(
        columns={
            "paired_minus_finest_normal_vol_se_bp": (
                "richardson_correction_normal_vol_bp_se"
            )
        }
    )
    selected = decomposition[
        [
            "scenario",
            "instrument",
            "moneyness_sd",
            "B_minus_A_normal_vol_bp",
            "F_minus_E_normal_vol_bp",
            "G_minus_G0_normal_vol_bp",
        ]
    ].copy()
    selected["B_minus_A_normal_vol_bp_se"] = _normal_volatility_se_bp(
        decomposition,
        "B_minus_A",
    )
    merged = selected.merge(
        correction,
        on=["scenario", "instrument", "moneyness_sd"],
        how="inner",
        validate="one_to_one",
    )
    merged["richardson_B_minus_A_normal_vol_bp"] = (
        merged["B_minus_A_normal_vol_bp"]
        + merged["richardson_correction_normal_vol_bp"]
    )
    merged["richardson_B_minus_F_normal_vol_bp"] = (
        merged["richardson_B_minus_A_normal_vol_bp"]
        - merged["F_minus_E_normal_vol_bp"]
    )
    merged["richardson_B_minus_G_normal_vol_bp"] = (
        merged["richardson_B_minus_A_normal_vol_bp"]
        - merged["G_minus_G0_normal_vol_bp"]
    )
    return merged, previous, finest


def _worst_record(frame: pd.DataFrame, column: str) -> dict[str, object]:
    row = frame.iloc[int(np.argmax(np.abs(frame[column].to_numpy(dtype=float))))]
    return {
        "instrument": row["instrument"],
        "moneyness_sd": float(row["moneyness_sd"]),
        "value_bp": float(row[column]),
        "B_minus_A_monte_carlo_se_bp": float(
            row["B_minus_A_normal_vol_bp_se"]
        ),
        "richardson_correction_bp": float(
            row["richardson_correction_normal_vol_bp"]
        ),
        "richardson_correction_se_bp": float(
            row["richardson_correction_normal_vol_bp_se"]
        ),
    }


def run(
    decomposition_file: Path,
    diagnostics_file: Path,
    convergence_file: Path,
) -> dict[str, object]:
    frame = pd.read_csv(decomposition_file)
    convergence = pd.read_csv(convergence_file)
    diagnostics = json.loads(diagnostics_file.read_text(encoding="utf-8"))
    scenarios = set(frame["scenario"])
    if len(scenarios) != 1 or scenarios != {diagnostics["scenario"]}:
        raise ValueError("Decomposition and diagnostic scenarios do not match")
    corrected, previous, finest = _time_corrected_residuals(frame, convergence)
    maxima = {
        component: _maximum_absolute(frame, f"{component}_normal_vol_bp")
        for component in COMPONENTS
    }
    uncertainties: dict[str, float | None] = {}
    for component in COMPONENTS:
        try:
            uncertainties[component] = float(
                np.max(_normal_volatility_se_bp(frame, component))
            )
        except KeyError:
            uncertainties[component] = None
    economic = maxima["B_minus_A"]
    return {
        "phase": [4, 5],
        "scenario": diagnostics["scenario"],
        "simulation": {
            "paths_per_scramble": diagnostics["paths_per_scramble"],
            "scrambles": diagnostics["scrambles"],
            "steps_per_year": diagnostics["steps_per_year"],
        },
        "maximum_absolute_normal_volatility_bp": maxima,
        "maximum_monte_carlo_se_bp": uncertainties,
        "richardson_time_audit": {
            "previous_steps_per_year": previous,
            "fine_steps_per_year": finest,
            "maximum_absolute_correction_bp": _maximum_absolute(
                corrected,
                "richardson_correction_normal_vol_bp",
            ),
            "maximum_absolute_B_minus_F_bp": _maximum_absolute(
                corrected,
                "richardson_B_minus_F_normal_vol_bp",
            ),
            "maximum_absolute_B_minus_G_bp": _maximum_absolute(
                corrected,
                "richardson_B_minus_G_normal_vol_bp",
            ),
            "worst_B_minus_F": _worst_record(
                corrected,
                "richardson_B_minus_F_normal_vol_bp",
            ),
            "worst_B_minus_G": _worst_record(
                corrected,
                "richardson_B_minus_G_normal_vol_bp",
            ),
        },
        "ratios_to_maximum_economic_loading_effect": {
            "nonlinear_loading_Taylor_remainder": maxima["C_minus_B"] / economic,
            "annuity_drift_remainder": maxima["D_minus_C"] / economic,
            "gamma_one_first_order_remainder": (
                maxima["gamma_one_remainder"] / economic
            ),
        },
        "gamma_diagnostics": diagnostics["gamma"],
        "loading_diagnostics": diagnostics["loading"],
        "interpretation": (
            "The state-linear loading effect dominates. The nonlinear-loading, "
            "annuity-drift, gamma-one, and aligned transform residuals are all "
            "small but are retained rather than rounded away."
        ),
        "evidence": {
            "decomposition": str(decomposition_file),
            "diagnostics": str(diagnostics_file),
            "time_convergence": str(convergence_file),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decomposition_file", type=Path)
    parser.add_argument("diagnostics_file", type=Path)
    parser.add_argument("convergence_file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    result = run(
        arguments.decomposition_file,
        arguments.diagnostics_file,
        arguments.convergence_file,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(_json_value(result), indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(_json_value(result), indent=2))


if __name__ == "__main__":
    main()
