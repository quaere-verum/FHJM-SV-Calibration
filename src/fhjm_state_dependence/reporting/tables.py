#!/usr/bin/env python3
"""Derive numerical summaries and render deterministic LaTeX table fragments."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fhjm_state_dependence._project import project_root

ROOT = project_root()
RESULTS = ROOT / "outputs" / "run" / "reporting"
GENERATED = ROOT / "outputs" / "report" / "tables"

SCENARIO_LABELS = {
    "paper_moderate": "Moderate",
    "negative_skew": "Negative skew",
    "multi_bucket": "Two buckets",
    "state_dependence_stress": "State-dependence stress",
    "broad_logvol_stress": "Broad-volatility stress",
}

@dataclass(frozen=True)
class Macro:
    name: str
    value: float | int
    formatter: Callable[[float | int], str]
    source: str

    @property
    def display(self) -> str:
        return self.formatter(self.value)


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _ordinary_path(scenario: str) -> Path:
    return RESULTS / "calibration" / "ordinary" / f"{scenario}.json"


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _f(digits: int) -> Callable[[float | int], str]:
    return lambda value: f"{float(value):.{digits}f}"


def _integer(value: float) -> str:
    return str(int(value))


def _scientific(digits: int) -> Callable[[float | int], str]:
    def render(value: float) -> str:
        coefficient, exponent = f"{float(value):.{digits}e}".split("e")
        return rf"{coefficient}\times 10^{{{int(exponent)}}}"

    return render


def _assert_close(
    checks: list[dict[str, Any]], name: str, left: float, right: float
) -> None:
    tolerance = 5.0e-13 * max(1.0, abs(left), abs(right))
    passed = abs(left - right) <= tolerance
    checks.append(
        {
            "name": name,
            "passed": passed,
            "left": left,
            "right": right,
            "absolute_tolerance": tolerance,
        }
    )


def _ordinary_claims(checks: list[dict[str, Any]]) -> dict[str, Any]:
    claims: dict[str, Any] = {}
    for scenario in ("paper_moderate", "negative_skew", "multi_bucket"):
        path = _ordinary_path(scenario)
        payload = _json(path)
        record: dict[str, Any] = {
            "source": _display_path(path),
            "truth": payload["truth"],
            "quote_oracle": {
                "maximum_train_normal_vol_se_bp": payload["quote_oracle"][
                    "maximum_train_normal_vol_se_bp"
                ],
                "maximum_holdout_normal_vol_se_bp": payload["quote_oracle"][
                    "maximum_holdout_normal_vol_se_bp"
                ],
                "maximum_quote_se_bp": payload["validity"]["maximum_quote_se_bp"],
            },
            "models": {},
        }
        for model_name in ("frozen", "corrected"):
            model = payload["models"][model_name]
            best = model["best"]
            parameters = best["parameters"]
            recomputed_nu = [
                math.hypot(beta, epsilon)
                for beta, epsilon in zip(
                    parameters["beta"], parameters["epsilon"], strict=True
                )
            ]
            recomputed_rho = [
                beta / nu
                for beta, nu in zip(parameters["beta"], recomputed_nu, strict=True)
            ]
            for bucket, (reported, derived) in enumerate(
                zip(parameters["nu"], recomputed_nu, strict=True), start=1
            ):
                _assert_close(
                    checks,
                    f"{scenario}.{model_name}.bucket_{bucket}.nu",
                    reported,
                    derived,
                )
            for bucket, (reported, derived) in enumerate(
                zip(parameters["rho"], recomputed_rho, strict=True), start=1
            ):
                _assert_close(
                    checks,
                    f"{scenario}.{model_name}.bucket_{bucket}.rho",
                    reported,
                    derived,
                )
            record["models"][model_name] = {
                "parameters": {
                    **parameters,
                    "nu_recomputed": recomputed_nu,
                    "rho_recomputed": recomputed_rho,
                },
                "parameter_bias": best["parameter_bias"],
                "fit_rmse_bp": model["in_sample"]["normal_vol_rmse_bp"],
                "heldout_rmse_bp": model["held_out"]["normal_vol_rmse_bp"],
                "condition": best["condition"],
                "objective_evaluations": best["evaluations"],
                "success": best["success"],
                "active_bounds": best["active_bounds"],
            }
        frozen = record["models"]["frozen"]
        corrected = record["models"]["corrected"]
        record["fit_improvement_factor"] = (
            frozen["fit_rmse_bp"] / corrected["fit_rmse_bp"]
        )
        record["heldout_improvement_factor"] = (
            frozen["heldout_rmse_bp"] / corrected["heldout_rmse_bp"]
        )
        claims[scenario] = record
    return claims


def _credible_claims() -> tuple[dict[str, Any], dict[str, float]]:
    manifest = _json(RESULTS / "decomposition/gate_manifest.json")
    rows = _csv(RESULTS / "decomposition/credible_region_claims.csv")
    claims = {
        row["scenario"]: {
            key: (
                float(value)
                if key
                in {
                    "economic_loading_effect_rms_bp",
                    "economic_loading_effect_rms_se_bp",
                    "nonlinear_loading_Taylor_remainder_rms_bp",
                    "annuity_drift_remainder_rms_bp",
                    "gamma_one_first_order_remainder_rms_bp",
                    "active_analytical_residual_rms_bp",
                    "nonlinear_loading_Taylor_remainder_rms_ratio",
                    "annuity_drift_remainder_rms_ratio",
                    "gamma_one_first_order_remainder_rms_ratio",
                    "active_analytical_residual_rms_ratio",
                    "active_analytical_residual_maximum_absolute_bp",
                    "quadratic_to_linear_remainder_rms_ratio",
                }
                else (
                    "passes prespecified criteria"
                    if key == "classification"
                    and "credible" in value
                    and "outside" not in value
                    else (
                        "fails absolute residual criterion"
                        if key == "classification" and "outside" in value
                        else value
                    )
                )
            )
            for key, value in row.items()
        }
        for row in rows
    }
    return claims, manifest["thresholds"]


def _spectral_claims() -> dict[str, Any]:
    point = _json(RESULTS / "uncertainty/point_spectra.json")["scenarios"]
    uncertainty = _json(RESULTS / "uncertainty/calibration_uncertainty.json")
    retained_uncertainty = {
        "phase": uncertainty["phase"],
        "scope": uncertainty["scope"],
        "scenarios": uncertainty["scenarios"],
        "gate_passed_for_included_scenarios": uncertainty[
            "gate_passed_for_included_scenarios"
        ],
    }
    return {"point": point, "replicates": retained_uncertainty}


def _transform_claims() -> dict[str, Any]:
    validation = _csv(RESULTS / "transform/transform_validation.csv")
    price_cases: dict[str, Any] = {}
    for swap in ("3Yx7Y", "10Yx10Y"):
        payload = _json(RESULTS / f"transform/case_baseline_{swap}.json")
        price = payload["price"]
        atm_index = min(
            range(len(price["moneyness"])),
            key=lambda index: abs(price["moneyness"][index]),
        )
        expiry = float(swap.split("Yx", maxsplit=1)[0])
        atm_vega = math.sqrt(expiry) / math.sqrt(2.0 * math.pi)
        atm_equivalent = abs(price["transform_minus_mc"][atm_index]) / atm_vega / 1.0e-4
        price_cases[swap] = {
            "source": _display_path(
                RESULTS / f"transform/case_baseline_{swap}.json"
            ),
            "price_derivative_rmse": price["rmse"],
            "price_derivative_max_abs": price["maximum_absolute_error"],
            "atm_normal_vol_equivalent_bp": atm_equivalent,
            "gamma_one_second_order_rmse": price["second_order_remainder_rmse"],
        }
    return {"transform_validation": validation, "price_cases": price_cases}


def _gamma_claims() -> dict[str, Any]:
    payload = _json(RESULTS / "decomposition/gamma_scaling.json")
    all_slopes: list[float] = []
    by_scenario: dict[str, Any] = {}
    for scenario, record in payload["scenarios"].items():
        slopes = [item["resolved_log_log_slope"] for item in record["instruments"]]
        all_slopes.extend(slopes)
        by_scenario[scenario] = {
            "minimum_slope": min(slopes),
            "maximum_slope": max(slopes),
            "resolved_instruments": sum(
                item["quadratic_scaling_demonstrated"] for item in record["instruments"]
            ),
            "instrument_count": len(slopes),
        }
    return {
        "scenarios": by_scenario,
        "global_minimum_slope": min(all_slopes),
        "global_maximum_slope": max(all_slopes),
    }


def _stress_claims() -> dict[str, Any]:
    state = _json(RESULTS / "calibration/stress/state_dependence_pde.json")
    broad = _json(RESULTS / "calibration/stress/broad_volatility_pde.json")
    broad_e1 = _json(
        RESULTS / "calibration/stress/broad_volatility_e1.json"
    )
    spectral = _json(RESULTS / "calibration/stress/spectral_gate.json")
    return {
        "state_dependence_stress": state,
        "broad_volatility_stress": broad,
        "broad_e1": {
            "frozen_fit_rmse_bp": broad_e1["models"]["frozen"]["in_sample"][
                "normal_vol_rmse_bp"
            ],
            "corrected_fit_rmse_bp": broad_e1["models"]["corrected"]["in_sample"][
                "normal_vol_rmse_bp"
            ],
            "frozen_heldout_rmse_bp": broad_e1["models"]["frozen"]["held_out"][
                "normal_vol_rmse_bp"
            ],
            "corrected_heldout_rmse_bp": broad_e1["models"]["corrected"]["held_out"][
                "normal_vol_rmse_bp"
            ],
            "degree_time_stability_max_bp": broad_e1["validity"][
                "degree_time_stability_max_bp"
            ],
        },
        "spectral_gate": spectral,
    }


def _submission_claims(checks: list[dict[str, Any]]) -> dict[str, Any]:
    boundary = _json(RESULTS / "boundary/summary.json")
    nonflat_payload = _json(RESULTS / "nonflat/results.json")
    nonflat = {record["mode"]: record for record in nonflat_payload["records"]}
    for mode, record in nonflat.items():
        recomputed_nu = math.hypot(record["beta"][0], record["epsilon"][0])
        recomputed_rho = record["beta"][0] / recomputed_nu
        _assert_close(
            checks,
            f"nonflat.{mode}.nu",
            record["nu"][0],
            recomputed_nu,
        )
        _assert_close(
            checks,
            f"nonflat.{mode}.rho",
            record["rho"][0],
            recomputed_rho,
        )
    factor = nonflat["frozen"]["heldout_rmse_bp"] / nonflat["corrected"][
        "heldout_rmse_bp"
    ]
    _assert_close(
        checks,
        "nonflat.heldout_improvement_factor",
        nonflat["corrected"]["heldout_improvement_factor"],
        factor,
    )
    _assert_close(
        checks,
        "boundary.quote_threshold",
        boundary["crossing_threshold_bp"],
        0.05,
    )
    return {
        "validity_boundary": boundary,
        "nonflat_curve": {
            "scope": nonflat_payload["scope"],
            "models": nonflat,
            "heldout_improvement_factor_recomputed": factor,
        },
    }


def _macros(claims: dict[str, Any]) -> list[Macro]:
    ordinary = claims["ordinary_calibrations"]
    credible = claims["validity_classification"]
    spectra = claims["singular_spectra"]["point"]
    replicates = claims["singular_spectra"]["replicates"]
    stress = claims["stress"]
    gamma = claims["gamma_scaling"]
    boundary = claims["submission_extensions"]["validity_boundary"]
    nonflat = claims["submission_extensions"]["nonflat_curve"]
    threshold = claims["thresholds"]["active_residual_maximum_bp"]
    values: list[Macro] = [
        Macro(
            "QuoteResidualThresholdBp", threshold, _f(2), "phase4_gate_manifest.json"
        ),
        Macro(
            "ModerateTrueRho",
            ordinary["paper_moderate"]["truth"]["rho"][0],
            _f(3),
            "ordinary moderate truth",
        ),
        Macro(
            "ModerateFrozenRho",
            ordinary["paper_moderate"]["models"]["frozen"]["parameters"][
                "rho_recomputed"
            ][0],
            _f(3),
            "ordinary moderate frozen fit",
        ),
        Macro(
            "ModerateCorrectedRho",
            ordinary["paper_moderate"]["models"]["corrected"]["parameters"][
                "rho_recomputed"
            ][0],
            _f(3),
            "ordinary moderate corrected fit",
        ),
        Macro(
            "ModerateFrozenHeldoutBp",
            ordinary["paper_moderate"]["models"]["frozen"]["heldout_rmse_bp"],
            _f(4),
            "ordinary moderate frozen heldout",
        ),
        Macro(
            "ModerateCorrectedHeldoutBp",
            ordinary["paper_moderate"]["models"]["corrected"]["heldout_rmse_bp"],
            _f(4),
            "ordinary moderate corrected heldout",
        ),
        Macro(
            "ModerateHoldoutImprovementFactor",
            ordinary["paper_moderate"]["heldout_improvement_factor"],
            _f(1),
            "ordinary moderate heldout ratio",
        ),
        Macro(
            "NegativeFrozenHeldoutBp",
            ordinary["negative_skew"]["models"]["frozen"]["heldout_rmse_bp"],
            _f(4),
            "ordinary negative-skew frozen heldout",
        ),
        Macro(
            "NegativeCorrectedHeldoutBp",
            ordinary["negative_skew"]["models"]["corrected"]["heldout_rmse_bp"],
            _f(4),
            "ordinary negative-skew corrected heldout",
        ),
        Macro(
            "NegativeHoldoutImprovementFactor",
            ordinary["negative_skew"]["heldout_improvement_factor"],
            _f(1),
            "ordinary negative-skew heldout ratio",
        ),
        Macro(
            "TwoBucketFrozenHeldoutBp",
            ordinary["multi_bucket"]["models"]["frozen"]["heldout_rmse_bp"],
            _f(4),
            "ordinary two-bucket frozen heldout",
        ),
        Macro(
            "TwoBucketCorrectedHeldoutBp",
            ordinary["multi_bucket"]["models"]["corrected"]["heldout_rmse_bp"],
            _f(4),
            "ordinary two-bucket corrected heldout",
        ),
        Macro(
            "TwoBucketHoldoutImprovementFactor",
            ordinary["multi_bucket"]["heldout_improvement_factor"],
            _f(1),
            "ordinary two-bucket heldout ratio",
        ),
        Macro(
            "ModerateMaximumQuoteSeBp",
            ordinary["paper_moderate"]["quote_oracle"]["maximum_quote_se_bp"],
            _f(4),
            "ordinary moderate oracle",
        ),
        Macro(
            "NegativeMaximumQuoteSeBp",
            ordinary["negative_skew"]["quote_oracle"]["maximum_quote_se_bp"],
            _f(4),
            "ordinary negative-skew oracle",
        ),
        Macro(
            "TwoBucketMaximumQuoteSeBp",
            ordinary["multi_bucket"]["quote_oracle"]["maximum_quote_se_bp"],
            _f(4),
            "ordinary two-bucket oracle",
        ),
        Macro(
            "ModerateWeakestLiftPercent",
            100.0
            * (
                spectra["paper_moderate"]["comparison"][
                    "corrected_to_frozen_singular_value_ratios"
                ][-1]
                - 1.0
            ),
            _f(1),
            "phase7 point spectra",
        ),
        Macro(
            "ModerateWeakestVectorCosine",
            spectra["paper_moderate"]["comparison"]["absolute_weakest_vector_cosine"],
            _f(6),
            "phase7 point spectra",
        ),
        Macro(
            "TwoBucketWeakestLiftPercent",
            100.0
            * (
                spectra["multi_bucket"]["comparison"][
                    "corrected_to_frozen_singular_value_ratios"
                ][-1]
                - 1.0
            ),
            _f(1),
            "phase7 point spectra",
        ),
        Macro(
            "TwoBucketWeakestVectorCosine",
            spectra["multi_bucket"]["comparison"]["absolute_weakest_vector_cosine"],
            _f(4),
            "phase7 point spectra",
        ),
        Macro(
            "QmcReplicateCount",
            replicates["scenarios"]["paper_moderate"]["families"]["qmc"][
                "replicate_count"
            ],
            _integer,
            "phase7 uncertainty",
        ),
        Macro(
            "MarketReplicateCount",
            replicates["scenarios"]["paper_moderate"]["families"]["market"][
                "replicate_count"
            ],
            _integer,
            "phase7 uncertainty",
        ),
        Macro(
            "MarketQuoteNoiseBp",
            replicates["scenarios"]["paper_moderate"]["families"]["market"][
                "quote_generation"
            ]["requested_marginal_standard_deviation_bp"],
            _f(2),
            "phase7 uncertainty",
        ),
        Macro(
            "StateStressResidualBp",
            credible["state_dependence_stress"][
                "active_analytical_residual_maximum_absolute_bp"
            ],
            _f(4),
            "credible-region claims",
        ),
        Macro(
            "BroadStressResidualBp",
            credible["broad_logvol_stress"][
                "active_analytical_residual_maximum_absolute_bp"
            ],
            _f(4),
            "credible-region claims",
        ),
        Macro(
            "StateStressPdeFitBp",
            stress["state_dependence_stress"]["reference_grid_error"]["in_sample"][
                "normal_vol_rmse_bp"
            ],
            _f(4),
            "state-stress PDE calibration",
        ),
        Macro(
            "StateStressPdeHeldoutBp",
            stress["state_dependence_stress"]["reference_grid_error"]["held_out"][
                "normal_vol_rmse_bp"
            ],
            _f(4),
            "state-stress PDE calibration",
        ),
        Macro(
            "BroadStressPdeFitBp",
            stress["broad_volatility_stress"]["reference_grid_error"]["in_sample"][
                "normal_vol_rmse_bp"
            ],
            _f(4),
            "broad-stress PDE calibration",
        ),
        Macro(
            "BroadStressPdeHeldoutBp",
            stress["broad_volatility_stress"]["reference_grid_error"]["held_out"][
                "normal_vol_rmse_bp"
            ],
            _f(4),
            "broad-stress PDE calibration",
        ),
        Macro(
            "BroadEoneFrozenHeldoutBp",
            stress["broad_e1"]["frozen_heldout_rmse_bp"],
            _f(4),
            "broad-stress E1 calibration",
        ),
        Macro(
            "BroadEoneCorrectedHeldoutBp",
            stress["broad_e1"]["corrected_heldout_rmse_bp"],
            _f(4),
            "broad-stress E1 calibration",
        ),
        Macro(
            "BroadEoneRefinementBp",
            stress["broad_e1"]["degree_time_stability_max_bp"],
            _f(2),
            "broad-stress E1 gate",
        ),
        Macro(
            "BroadSpectralFinalQuadratureBp",
            stress["spectral_gate"][
                "maximum_normal_volatility_equivalent_refinement_bp"
            ]["final_transformed_step"],
            _f(6),
            "phase6 spectral gate",
        ),
        Macro(
            "GammaSlopeMinimum",
            gamma["global_minimum_slope"],
            _f(3),
            "phase5 gamma scaling",
        ),
        Macro(
            "GammaSlopeMaximum",
            gamma["global_maximum_slope"],
            _f(3),
            "phase5 gamma scaling",
        ),
        Macro(
            "BoundaryLowerU",
            boundary["accepted_crossing_bracket"][0],
            _f(2),
            "validity boundary summary",
        ),
        Macro(
            "BoundaryUpperU",
            boundary["accepted_crossing_bracket"][1],
            _f(2),
            "validity boundary summary",
        ),
        Macro(
            "BoundaryLowerResidualBp",
            boundary["accepted_crossing_endpoint_values_bp"][0],
            _f(4),
            "validity boundary summary",
        ),
        Macro(
            "BoundaryUpperResidualBp",
            boundary["accepted_crossing_endpoint_values_bp"][1],
            _f(4),
            "validity boundary summary",
        ),
        Macro(
            "BoundaryLowerResidualSeBp",
            boundary["accepted_crossing_endpoint_standard_errors_bp"][0],
            _f(4),
            "validity boundary summary",
        ),
        Macro(
            "BoundaryUpperResidualSeBp",
            boundary["accepted_crossing_endpoint_standard_errors_bp"][1],
            _f(4),
            "validity boundary summary",
        ),
        Macro(
            "BoundaryEoneLastU",
            boundary["route_switch_brackets"][0][0],
            _f(1),
            "validity boundary summary",
        ),
        Macro(
            "BoundaryPdeFirstU",
            boundary["route_switch_brackets"][0][1],
            _f(1),
            "validity boundary summary",
        ),
        Macro(
            "NonflatFrozenFitBp",
            nonflat["models"]["frozen"]["fit_rmse_bp"],
            _f(4),
            "non-flat moderate calibration",
        ),
        Macro(
            "NonflatCorrectedFitBp",
            nonflat["models"]["corrected"]["fit_rmse_bp"],
            _f(4),
            "non-flat moderate calibration",
        ),
        Macro(
            "NonflatFrozenHeldoutBp",
            nonflat["models"]["frozen"]["heldout_rmse_bp"],
            _f(4),
            "non-flat moderate calibration",
        ),
        Macro(
            "NonflatCorrectedHeldoutBp",
            nonflat["models"]["corrected"]["heldout_rmse_bp"],
            _f(4),
            "non-flat moderate calibration",
        ),
        Macro(
            "NonflatHoldoutImprovementFactor",
            nonflat["heldout_improvement_factor_recomputed"],
            _f(1),
            "non-flat moderate calibration",
        ),
        Macro(
            "NonflatTrueRho",
            nonflat["models"]["corrected"]["true_rho"][0],
            _f(3),
            "non-flat moderate truth",
        ),
        Macro(
            "NonflatFrozenRho",
            nonflat["models"]["frozen"]["rho"][0],
            _f(3),
            "non-flat moderate calibration",
        ),
        Macro(
            "NonflatCorrectedRho",
            nonflat["models"]["corrected"]["rho"][0],
            _f(3),
            "non-flat moderate calibration",
        ),
        Macro(
            "NonflatMaximumResidualBp",
            nonflat["models"]["corrected"]["maximum_quote_residual_bp"],
            _f(4),
            "non-flat moderate validity gate",
        ),
        Macro(
            "NonflatMaximumResidualSeBp",
            nonflat["models"]["corrected"]["maximum_quote_residual_se_bp"],
            _f(4),
            "non-flat moderate validity gate",
        ),
        Macro(
            "NonflatMaximumQuoteSeBp",
            nonflat["models"]["corrected"]["maximum_quote_oracle_se_bp"],
            _f(4),
            "non-flat moderate quote oracle",
        ),
    ]
    for swap, prefix in (("3Yx7Y", "ThreeBySeven"), ("10Yx10Y", "TenByTen")):
        price = claims["transform"]["price_cases"][swap]
        values.extend(
            [
                Macro(
                    f"{prefix}DerivativeRmse",
                    price["price_derivative_rmse"],
                    _scientific(2),
                    f"{swap} price derivative",
                ),
                Macro(
                    f"{prefix}DerivativeMaximum",
                    price["price_derivative_max_abs"],
                    _scientific(2),
                    f"{swap} price derivative",
                ),
                Macro(
                    f"{prefix}AtmEquivalentBp",
                    price["atm_normal_vol_equivalent_bp"],
                    _f(4),
                    f"{swap} price derivative",
                ),
                Macro(
                    f"{prefix}GammaOneRmse",
                    price["gamma_one_second_order_rmse"],
                    _scientific(2),
                    f"{swap} price derivative",
                ),
            ]
        )
    return values


def _render_macros(macros: list[Macro]) -> str:
    lines = [
        "% Generated by fhjm_state_dependence.reporting.tables; do not edit by hand.",
        "% Every value is derived from the promoted v2 JSON/CSV evidence.",
    ]
    lines.extend(
        rf"\newcommand{{\{macro.name}}}{{{macro.display}}}" for macro in macros
    )
    return "\n".join(lines) + "\n"


def _render_ordinary_table(ordinary: dict[str, Any]) -> str:
    lines = [
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Regime & Pricer & Fit RMSE & Holdout RMSE & Max. $|\beta|$ bias & Condition \\",
        r"\midrule",
    ]
    for scenario in ("paper_moderate", "negative_skew", "multi_bucket"):
        for model_name in ("frozen", "corrected"):
            model = ordinary[scenario]["models"][model_name]
            lines.append(
                f"{SCENARIO_LABELS[scenario]} & "
                f"{'Frozen E1' if model_name == 'frozen' else 'Corrected E1'} & "
                f"{model['fit_rmse_bp']:.4f} & {model['heldout_rmse_bp']:.4f} & "
                f"{max(abs(x) for x in model['parameter_bias']['beta']):.5f} & "
                f"{model['condition']:.1f} \\\\"
            )
        if scenario != "multi_bucket":
            lines.append(r"\addlinespace")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def _render_beta_table(ordinary: dict[str, Any]) -> str:
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Regime & Bucket & Truth & Frozen E1 & Corrected E1 \\",
        r"\midrule",
    ]
    for scenario in ("paper_moderate", "negative_skew", "multi_bucket"):
        record = ordinary[scenario]
        for bucket, truth in enumerate(record["truth"]["beta"], start=1):
            lines.append(
                f"{SCENARIO_LABELS[scenario]} & {bucket} & {truth:.4f} & "
                f"{record['models']['frozen']['parameters']['beta'][bucket - 1]:.4f} & "
                f"{record['models']['corrected']['parameters']['beta'][bucket - 1]:.4f} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def _render_parameter_table(ordinary: dict[str, Any]) -> str:
    lines = [
        r"\begin{tabular}{llrrrrrrrr}",
        r"\toprule",
        r"Regime & Pricer & $\alpha$ & $\beta$ & $\epsilon$ & $\nu$ & $\rho$ & Fit & Holdout \\",
        r"\midrule",
    ]
    for scenario in ("paper_moderate", "negative_skew"):
        truth = ordinary[scenario]["truth"]
        lines.append(
            f"{SCENARIO_LABELS[scenario]} & Truth & {truth['alpha'][0]:.6f} & "
            f"{truth['beta'][0]:.6f} & {truth['epsilon'][0]:.6f} & "
            f"{truth['nu'][0]:.6f} & {truth['rho'][0]:.6f} & -- & -- \\\\"
        )
        for model_name in ("frozen", "corrected"):
            model = ordinary[scenario]["models"][model_name]
            parameters = model["parameters"]
            lines.append(
                f"{SCENARIO_LABELS[scenario]} & "
                f"{'Frozen E1' if model_name == 'frozen' else 'Corrected E1'} & "
                f"{parameters['alpha'][0]:.6f} & {parameters['beta'][0]:.6f} & "
                f"{parameters['epsilon'][0]:.6f} & {parameters['nu_recomputed'][0]:.6f} & "
                f"{parameters['rho_recomputed'][0]:.6f} & {model['fit_rmse_bp']:.4f} & "
                f"{model['heldout_rmse_bp']:.4f} \\\\"
            )
        if scenario == "paper_moderate":
            lines.append(r"\addlinespace")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def _render_credible_table(credible: dict[str, Any]) -> str:
    lines = [
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Regime & Representation & $\|C-B\|/L$ & $\|D-C\|/L$ & $\|R_1\|/L$ & $\|R_a\|/L$ & $\max|R_a|$ \\",
        r"\midrule",
    ]
    for scenario in (
        "paper_moderate",
        "negative_skew",
        "multi_bucket",
        "state_dependence_stress",
        "broad_logvol_stress",
    ):
        row = credible[scenario]
        lines.append(
            f"{SCENARIO_LABELS[scenario]} & {row['active_route']} & "
            f"{100 * row['nonlinear_loading_Taylor_remainder_rms_ratio']:.2f}\\% & "
            f"{100 * row['annuity_drift_remainder_rms_ratio']:.2f}\\% & "
            f"{100 * row['gamma_one_first_order_remainder_rms_ratio']:.2f}\\% & "
            f"{100 * row['active_analytical_residual_rms_ratio']:.2f}\\% & "
            f"{row['active_analytical_residual_maximum_absolute_bp']:.4f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def _render_gamma_table(gamma: dict[str, Any]) -> str:
    lines = [
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Regime & Minimum slope & Maximum slope & Resolved instruments \\",
        r"\midrule",
    ]
    for scenario, record in gamma["scenarios"].items():
        lines.append(
            f"{SCENARIO_LABELS[scenario]} & {record['minimum_slope']:.3f} & "
            f"{record['maximum_slope']:.3f} & {record['resolved_instruments']}/"
            f"{record['instrument_count']} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def _render_uncertainty_table(spectral: dict[str, Any]) -> str:
    summary = spectral["replicates"]
    lines = [
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Regime & Family & Frozen $\beta$ bias & Corrected $\beta$ bias & Frozen holdout & Corrected holdout & $s_{\min}^{c}/s_{\min}^{f}$ \\",
        r"\midrule",
    ]
    for scenario, record in summary["scenarios"].items():
        for family_name in ("qmc", "market"):
            family = record["families"][family_name]
            frozen = family["models"]["frozen"]
            corrected = family["models"]["corrected"]
            ratio = family["paired_comparison"][
                "corrected_to_frozen_weakest_singular_value_ratio"
            ]["median"]
            lines.append(
                f"{SCENARIO_LABELS[scenario]} & "
                f"{'QMC' if family_name == 'qmc' else 'Quote noise'} & "
                f"{max(abs(x) for x in frozen['parameters']['beta']['bias']):.5f} & "
                f"{max(abs(x) for x in corrected['parameters']['beta']['bias']):.5f} & "
                f"{frozen['heldout_rmse_bp']['mean']:.4f} & "
                f"{corrected['heldout_rmse_bp']['mean']:.4f} & {ratio:.3f} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def _render_regime_table(ordinary: dict[str, Any]) -> str:
    rows: list[tuple[str, dict[str, Any]]] = []
    for scenario in ("paper_moderate", "negative_skew", "multi_bucket"):
        payload = _json(_ordinary_path(scenario))
        rows.append((scenario, payload))
    state_path = RESULTS / "calibration/stress/state_dependence_e1.json"
    rows.insert(2, ("state_dependence_stress", _json(state_path)))
    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Regime & $\lambda$ & $\kappa_1$ & $\kappa_2$ & $\alpha$ & $\beta$ & $\epsilon$ \\",
        r"\midrule",
    ]
    for scenario, payload in rows:
        structural = payload["structural"]
        truth = payload["truth"]
        render = lambda values, digits: (
            f"{values[0]:.{digits}f}"
            if len(values) == 1
            else "(" + ", ".join(f"{x:.{digits}f}" for x in values) + ")"
        )
        lines.append(
            f"{SCENARIO_LABELS[scenario]} & {structural['rate_mean_reversion']:.3f} & "
            f"{structural['kappa1']:.2f} & {structural['kappa2']:.2f} & "
            f"{render(truth['alpha'], 4)} & {render(truth['beta'], 3)} & "
            f"{render(truth['epsilon'], 3)} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def _render_transform_table(transform: dict[str, Any]) -> str:
    rows = [
        row
        for row in transform["transform_validation"]
        if row["scenario"] == "baseline"
    ]
    lines = [
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Swaption & Frequency & Absolute error & Relative correction error \\",
        r"\midrule",
    ]
    previous = None
    for row in rows:
        if previous is not None and row["swap"] != previous:
            lines.append(r"\addlinespace")
        frequency = float(row["frequency"])
        lines.append(
            rf"$\mathrm{{{row['swap']}}}$ & {frequency:g} & "
            rf"${float(row['e1_correction_vs_pde_abs']):.2e}$ & "
            rf"{100 * float(row['e1_correction_vs_pde_relative']):.3f}\% \\\\"
        )
        previous = row["swap"]
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def _render_price_table(transform: dict[str, Any]) -> str:
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Swaption & Derivative RMSE & Maximum error & ATM vol equivalent & $\gamma=1$ remainder RMSE \\",
        r"\midrule",
    ]
    for swap in ("3Yx7Y", "10Yx10Y"):
        row = transform["price_cases"][swap]
        lines.append(
            rf"$\mathrm{{{swap}}}$ & ${row['price_derivative_rmse']:.2e}$ & "
            rf"${row['price_derivative_max_abs']:.2e}$ & "
            rf"{row['atm_normal_vol_equivalent_bp']:.4f} bp & "
            rf"${row['gamma_one_second_order_rmse']:.2e}$ \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def _render_nonflat_table(nonflat: dict[str, Any]) -> str:
    frozen = nonflat["models"]["frozen"]
    corrected = nonflat["models"]["corrected"]
    truth = corrected
    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Case & $\beta$ & $\epsilon$ & $\nu$ & $\rho$ & Fit RMSE & Holdout RMSE \\",
        r"\midrule",
        (
            f"Truth & {truth['true_beta'][0]:.6f} & "
            f"{truth['true_epsilon'][0]:.6f} & {truth['true_nu'][0]:.6f} & "
            f"{truth['true_rho'][0]:.6f} & -- & -- \\\\"
        ),
        (
            f"Frozen E1 & {frozen['beta'][0]:.6f} & "
            f"{frozen['epsilon'][0]:.6f} & {frozen['nu'][0]:.6f} & "
            f"{frozen['rho'][0]:.6f} & {frozen['fit_rmse_bp']:.4f} & "
            f"{frozen['heldout_rmse_bp']:.4f} \\\\"
        ),
        (
            f"Corrected E1 & {corrected['beta'][0]:.6f} & "
            f"{corrected['epsilon'][0]:.6f} & {corrected['nu'][0]:.6f} & "
            f"{corrected['rho'][0]:.6f} & {corrected['fit_rmse_bp']:.4f} & "
            f"{corrected['heldout_rmse_bp']:.4f} \\\\"
        ),
        r"\bottomrule",
        r"\end{tabular}",
    ]
    return "\n".join(lines) + "\n"


def _generated_files(claims: dict[str, Any], macros: list[Macro]) -> dict[Path, str]:
    return {
        GENERATED / "results_macros.tex": _render_macros(macros),
        GENERATED / "ordinary_calibration_table.tex": _render_ordinary_table(
            claims["ordinary_calibrations"]
        ),
        GENERATED / "beta_recovery_table.tex": _render_beta_table(
            claims["ordinary_calibrations"]
        ),
        GENERATED / "one_bucket_parameter_table.tex": _render_parameter_table(
            claims["ordinary_calibrations"]
        ),
        GENERATED / "credible_region_table.tex": _render_credible_table(
            claims["validity_classification"]
        ),
        GENERATED / "gamma_scaling_table.tex": _render_gamma_table(
            claims["gamma_scaling"]
        ),
        GENERATED / "uncertainty_table.tex": _render_uncertainty_table(
            claims["singular_spectra"]
        ),
        GENERATED / "calibration_regimes_table.tex": _render_regime_table(
            claims["ordinary_calibrations"]
        ),
        GENERATED / "transform_errors_table.tex": _render_transform_table(
            claims["transform"]
        ),
        GENERATED / "price_derivative_table.tex": _render_price_table(
            claims["transform"]
        ),
        GENERATED / "nonflat_moderate_table.tex": _render_nonflat_table(
            claims["submission_extensions"]["nonflat_curve"]
        ),
    }


def _audit_markdown(report: dict[str, Any], macros: list[Macro]) -> str:
    unresolved = report["unresolved_inconsistencies"]
    lines = [
        "# Numerical claim audit",
        "",
        "## Outcome",
        "",
        f"- Derived scalar headline values: {len(macros)}",
        f"- Automated checks: {len(report['checks'])}",
        f"- Unresolved inconsistencies: {len(unresolved)}",
        "- Display-rounding rule: generated decimal values use the stated number of",
        "  decimal places; generated files must agree exactly with the deterministic",
        "  renderer, while underlying nu/rho identities use a relative tolerance of",
        "  at most 5e-13.",
        "",
        "## Moderate-regime correlation",
        "",
        f"The source is `{report['moderate_correlation_resolution']['source']}`.",
        "The frozen calibration implies",
        f"rho = {report['moderate_correlation_resolution']['frozen_rho']:.9f}.",
        "The true and corrected correlations are",
        f"{report['moderate_correlation_resolution']['true_rho']:.9f} and",
        f"{report['moderate_correlation_resolution']['corrected_rho']:.9f}.",
        "## Traceability",
        "",
        "Every scalar summary is emitted into `results_macros.tex`; all table",
        "fragments are generated by this module. The JSON report records the full",
        "derived ordinary calibration, parameter-bias, nu/rho, uncertainty, spectral,",
        "decomposition, stress, transform, validity-path, and non-flat-curve values",
        "together with their sources.",
    ]
    if unresolved:
        lines.extend(["", "## Unresolved", ""])
        lines.extend(f"- {item}" for item in unresolved)
    return "\n".join(lines) + "\n"


def generate_tables(
    *, results_dir: Path, output_dir: Path, audit_dir: Path | None = None
) -> dict[str, Any]:
    """Generate table fragments and return their numerical summary."""
    global RESULTS, GENERATED
    RESULTS = results_dir.resolve()
    GENERATED = output_dir.resolve()
    checks: list[dict[str, Any]] = []
    ordinary = _ordinary_claims(checks)
    credible, thresholds = _credible_claims()
    submission_extensions = _submission_claims(checks)
    claims = {
        "ordinary_calibrations": ordinary,
        "validity_classification": credible,
        "thresholds": thresholds,
        "singular_spectra": _spectral_claims(),
        "stress": _stress_claims(),
        "gamma_scaling": _gamma_claims(),
        "transform": _transform_claims(),
        "submission_extensions": submission_extensions,
    }
    moderate = ordinary["paper_moderate"]
    resolution = {
        "source": moderate["source"],
        "true_rho": moderate["truth"]["rho"][0],
        "frozen_rho": moderate["models"]["frozen"]["parameters"][
            "rho_recomputed"
        ][0],
        "corrected_rho": moderate["models"]["corrected"]["parameters"][
            "rho_recomputed"
        ][0],
        "classification": "nonlinear-oracle calibration",
    }
    macros = _macros(claims)
    expected_files = _generated_files(claims, macros)

    GENERATED.mkdir(parents=True, exist_ok=True)
    for path, content in expected_files.items():
        path.write_text(content, encoding="utf-8")

    for path, expected in expected_files.items():
        actual = path.read_text(encoding="utf-8") if path.is_file() else None
        checks.append(
            {
                "name": f"generated_file.{path.name}",
                "passed": actual == expected,
            }
        )
    unresolved = [check["name"] for check in checks if not check["passed"]]
    report = {
        "schema_version": 1,
        "zero_unresolved_inconsistencies": not unresolved,
        "unresolved_inconsistencies": unresolved,
        "moderate_correlation_resolution": resolution,
        "headline_macros": {
            macro.name: {
                "value": macro.value,
                "display": macro.display,
                "source": macro.source,
            }
            for macro in macros
        },
        "derived_claims": claims,
        "checks": checks,
    }
    report_json = json.dumps(report, indent=2, sort_keys=True) + "\n"
    report_md = _audit_markdown(report, macros)
    if audit_dir:
        audit_dir = audit_dir.resolve()
        audit_dir.mkdir(parents=True, exist_ok=True)
        (audit_dir / "numerical_summary.json").write_text(
            report_json, encoding="utf-8"
        )
        (audit_dir / "numerical_summary.md").write_text(
            report_md, encoding="utf-8"
        )
    if unresolved:
        raise SystemExit(
            "Numerical claim audit failed:\n- " + "\n- ".join(sorted(set(unresolved)))
        )
    return report


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path)
    args = parser.parse_args(arguments)
    report = generate_tables(
        results_dir=args.results_dir,
        output_dir=args.output_dir,
        audit_dir=args.audit_dir,
    )
    print(
        "Numerical summaries passed: "
        f"{len(report['checks'])} checks, {len(report['headline_macros'])} macros"
    )


if __name__ == "__main__":
    main()
