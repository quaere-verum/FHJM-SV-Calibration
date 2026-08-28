#!/usr/bin/env python3
"""Build the quote-level error decomposition and mechanical credible-region table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fhjm_state_dependence.studies.decomposition_summary import (
    _normal_volatility_se_bp,
    _time_corrected_residuals,
)


def _rms(values: pd.Series | np.ndarray) -> float:
    array = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(array**2)))


def _add_absolute_prices(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["A_frozen_loading_frozen_drift_MC_price"] = (
        result["E_frozen_E1_price"] + result["A_minus_E_price"]
    )
    result["B_linear_loading_frozen_drift_MC_price"] = (
        result["A_frozen_loading_frozen_drift_MC_price"]
        + result["B_minus_A_price"]
    )
    result["C_nonlinear_loading_frozen_drift_MC_price"] = (
        result["B_linear_loading_frozen_drift_MC_price"]
        + result["C_minus_B_price"]
    )
    result["D_nonlinear_loading_exact_drift_MC_price"] = (
        result["C_nonlinear_loading_frozen_drift_MC_price"]
        + result["D_minus_C_price"]
    )
    result["Q_quadratic_loading_frozen_drift_MC_price"] = (
        result["C_nonlinear_loading_frozen_drift_MC_price"]
        - result["C_minus_Q_price"]
    )
    return result


def _resolved(value: float, standard_error: float) -> bool:
    return np.isfinite(standard_error) and abs(value) > 2.0 * standard_error


def _component_rms_se(decomposition: pd.DataFrame, component: str) -> float:
    try:
        return _rms(_normal_volatility_se_bp(decomposition, component))
    except KeyError:
        return float("nan")


def _scenario_tables(
    entry: dict[str, object],
    thresholds: dict[str, float],
) -> tuple[pd.DataFrame, dict[str, object]]:
    decomposition = pd.read_csv(entry["decomposition"])
    convergence = pd.read_csv(entry["convergence"])
    scenario = entry["scenario"]
    if set(decomposition["scenario"]) != {scenario}:
        raise ValueError(f"Scenario mismatch in decomposition for {scenario}")
    corrected, previous, finest = _time_corrected_residuals(
        decomposition,
        convergence,
    )
    corrected = corrected[
        [
            "scenario",
            "instrument",
            "moneyness_sd",
            "richardson_correction_normal_vol_bp",
            "richardson_correction_normal_vol_bp_se",
            "richardson_B_minus_A_normal_vol_bp",
            "richardson_B_minus_F_normal_vol_bp",
            "richardson_B_minus_G_normal_vol_bp",
        ]
    ]
    quote_table = _add_absolute_prices(decomposition).merge(
        corrected,
        on=["scenario", "instrument", "moneyness_sd"],
        how="inner",
        validate="one_to_one",
    )
    route = entry["active_route"]
    residual_column = {
        "E1": "richardson_B_minus_F_normal_vol_bp",
        "PDE": "richardson_B_minus_G_normal_vol_bp",
    }.get(route)
    if residual_column is None:
        raise ValueError(f"Unknown active route for {scenario}: {route}")
    quote_table["active_route"] = route
    quote_table["active_analytical_residual_normal_vol_bp"] = quote_table[
        residual_column
    ]
    quote_table["active_analytical_residual_normal_vol_bp_se"] = np.sqrt(
        _normal_volatility_se_bp(decomposition, "B_minus_A") ** 2
        + quote_table["richardson_correction_normal_vol_bp_se"].to_numpy(
            dtype=float
        )
        ** 2
    )
    quote_table["active_analytical_residual_resolved_at_two_se"] = np.abs(
        quote_table["active_analytical_residual_normal_vol_bp"]
    ) > 2.0 * quote_table["active_analytical_residual_normal_vol_bp_se"]

    loading_rms = _rms(quote_table["B_minus_A_normal_vol_bp"])
    loading_se_rms = _rms(_normal_volatility_se_bp(decomposition, "B_minus_A"))
    component_columns = {
        "nonlinear_loading_Taylor_remainder": "C_minus_B_normal_vol_bp",
        "annuity_drift_remainder": "D_minus_C_normal_vol_bp",
        "gamma_one_first_order_remainder": (
            "gamma_one_remainder_normal_vol_bp"
        ),
        "active_analytical_residual": (
            "active_analytical_residual_normal_vol_bp"
        ),
    }
    component_se = {
        "nonlinear_loading_Taylor_remainder": _component_rms_se(
            decomposition, "C_minus_B"
        ),
        "annuity_drift_remainder": _component_rms_se(
            decomposition, "D_minus_C"
        ),
        "gamma_one_first_order_remainder": _component_rms_se(
            decomposition, "gamma_one_remainder"
        ),
        "active_analytical_residual": _rms(
            quote_table["active_analytical_residual_normal_vol_bp_se"]
        ),
    }
    rms_values = {
        name: _rms(quote_table[column]) for name, column in component_columns.items()
    }
    ratios = {name: value / loading_rms for name, value in rms_values.items()}
    checks = {
        "numerical_gate": bool(entry["numerical_gate_passed"]),
        "admissibility_gate": bool(entry["admissibility_gate_passed"]),
        "economic_loading_resolved": _resolved(loading_rms, loading_se_rms),
        "nonlinear_loading_ratio": ratios[
            "nonlinear_loading_Taylor_remainder"
        ]
        <= thresholds["nonlinear_loading_rms_ratio"],
        "annuity_drift_ratio": ratios["annuity_drift_remainder"]
        <= thresholds["annuity_drift_rms_ratio"],
        "gamma_one_ratio": ratios["gamma_one_first_order_remainder"]
        <= thresholds["gamma_one_rms_ratio"],
        "active_residual_ratio": ratios["active_analytical_residual"]
        <= thresholds["active_residual_rms_ratio"],
        "active_residual_absolute": float(
            np.max(
                np.abs(
                    quote_table[
                        "active_analytical_residual_normal_vol_bp"
                    ].to_numpy(dtype=float)
                )
            )
        )
        <= thresholds["active_residual_maximum_bp"],
    }
    quadratic_ratio = _rms(quote_table["C_minus_Q_normal_vol_bp"]) / rms_values[
        "nonlinear_loading_Taylor_remainder"
    ]
    checks["quadratic_loading_diagnostic"] = (
        quadratic_ratio <= thresholds["quadratic_to_linear_remainder_rms_ratio"]
    )
    active_values = quote_table[
        "active_analytical_residual_normal_vol_bp"
    ].to_numpy(dtype=float)
    active_standard_errors = quote_table[
        "active_analytical_residual_normal_vol_bp_se"
    ].to_numpy(dtype=float)
    worst_active_index = int(np.argmax(np.abs(active_values)))
    active_absolute_resolved = _resolved(
        active_values[worst_active_index],
        active_standard_errors[worst_active_index],
    )
    failed_primary = [
        key
        for key, value in checks.items()
        if key != "quadratic_loading_diagnostic" and not value
    ]
    unresolved_failures = [
        name
        for name, ratio in ratios.items()
        if ratio
        > thresholds[
            {
                "nonlinear_loading_Taylor_remainder": (
                    "nonlinear_loading_rms_ratio"
                ),
                "annuity_drift_remainder": "annuity_drift_rms_ratio",
                "gamma_one_first_order_remainder": "gamma_one_rms_ratio",
                "active_analytical_residual": "active_residual_rms_ratio",
            }[name]
        ]
        and not _resolved(rms_values[name], component_se[name])
    ]
    if not checks["active_residual_absolute"] and not active_absolute_resolved:
        unresolved_failures.append("active_analytical_residual_absolute")
    if not failed_primary:
        classification = "E1 credible" if route == "E1" else "fallback credible"
    elif not checks["numerical_gate"] or not checks["admissibility_gate"]:
        classification = "outside the credible region"
    elif unresolved_failures or not checks["economic_loading_resolved"]:
        classification = "transition/unresolved"
    else:
        classification = "outside the credible region"
    dominant = max(rms_values, key=rms_values.get)
    claim = {
        "scenario": scenario,
        "active_route": route,
        "classification": classification,
        "dominant_approximation_error": dominant,
        "economic_loading_effect_rms_bp": loading_rms,
        "economic_loading_effect_rms_se_bp": loading_se_rms,
        **{f"{name}_rms_bp": value for name, value in rms_values.items()},
        **{f"{name}_rms_ratio": value for name, value in ratios.items()},
        "active_analytical_residual_maximum_absolute_bp": float(
            np.max(
                np.abs(
                    quote_table[
                        "active_analytical_residual_normal_vol_bp"
                    ].to_numpy(dtype=float)
                )
            )
        ),
        "quadratic_to_linear_remainder_rms_ratio": quadratic_ratio,
        "active_residual_worst_quote_resolved_at_two_se": (
            active_absolute_resolved
        ),
        "previous_steps_per_year": previous,
        "finest_steps_per_year": finest,
        **{f"check_{name}": value for name, value in checks.items()},
        "failed_primary_checks": ";".join(failed_primary),
        "numerical_gate_evidence": entry["numerical_gate_evidence"],
    }
    return quote_table, claim


def run(manifest_file: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    thresholds = manifest["thresholds"]
    quote_tables = []
    claims = []
    seen: set[str] = set()
    for entry in manifest["scenarios"]:
        if entry["scenario"] in seen:
            raise ValueError(f"Duplicate scenario {entry['scenario']}")
        seen.add(entry["scenario"])
        quote_table, claim = _scenario_tables(entry, thresholds)
        quote_tables.append(quote_table)
        claims.append(claim)
    return pd.concat(quote_tables, ignore_index=True), pd.DataFrame(claims)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--decomposition-output", type=Path, required=True)
    parser.add_argument("--claim-output", type=Path, required=True)
    arguments = parser.parse_args()
    decomposition, claims = run(arguments.manifest)
    arguments.decomposition_output.parent.mkdir(parents=True, exist_ok=True)
    arguments.claim_output.parent.mkdir(parents=True, exist_ok=True)
    decomposition.to_csv(arguments.decomposition_output, index=False)
    claims.to_csv(arguments.claim_output, index=False)
    print(claims.to_string(index=False))


if __name__ == "__main__":
    main()
