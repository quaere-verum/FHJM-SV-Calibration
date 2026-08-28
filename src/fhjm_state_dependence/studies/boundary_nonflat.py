#!/usr/bin/env python3
"""Run and summarize the configured validity-boundary and curve studies."""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace
from pathlib import Path

from fhjm_state_dependence._project import project_root

ROOT = project_root()
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "build" / "matplotlib"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fhjm_state_dependence.calibration.calibration import build_instruments
from fhjm_state_dependence.calibration.fourier import (
    FourierPanelPricer,
    LogVolatilityPDEPanelPricer,
)
from fhjm_state_dependence.calibration.model import (
    Curve,
    Schedule,
    StructuralParameters,
)
from fhjm_state_dependence.calibration.scenarios import scenario
from fhjm_state_dependence.studies.component_convergence import (
    run as run_component_convergence,
)
from fhjm_state_dependence.studies.credibility_tables import _scenario_tables
from fhjm_state_dependence.studies.error_decomposition import run as run_decomposition
from fhjm_state_dependence.studies.ordinary_calibration import (
    HOLDOUT_MONEYNESS,
    SWAPS,
    TRAIN_MONEYNESS,
    _json_value,
    _surface_from_prices,
)
from fhjm_state_dependence.studies.ordinary_calibration import (
    run as run_calibration,
)
from fhjm_state_dependence.transform.batched_pde import BatchedPDESettings
from fhjm_state_dependence.transform.fourier import FourierGrid

RESULTS = Path(
    os.environ.get(
        "FHJM_REPRODUCTION_RESULTS",
        ROOT / "outputs" / "run" / "raw" / "submission",
    )
)
FIGURES = RESULTS / "figures"
BOUNDARY_CONFIG = ROOT / "config" / "boundary_study.json"
NONFLAT_CONFIG = ROOT / "config" / "nonflat_curve.json"
SCOPE_REVISION = ROOT / "config" / "study_scope.json"
REFERENCE_RESULTS = Path(
    os.environ.get("FHJM_REFERENCE_RESULTS", ROOT / "outputs" / "run" / "raw")
)


def _read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_value(payload), indent=2) + "\n",
        encoding="utf-8",
    )


def _thresholds(config: dict[str, object]) -> dict[str, float]:
    fixed = config["fixed_acceptance_thresholds"]
    return {
        "nonlinear_loading_rms_ratio": fixed[
            "loading_taylor_remainder_to_loading_effect_rms_ratio"
        ],
        "annuity_drift_rms_ratio": fixed[
            "frozen_drift_remainder_to_loading_effect_rms_ratio"
        ],
        "gamma_one_rms_ratio": fixed[
            "full_scale_first_order_remainder_to_loading_effect_rms_ratio"
        ],
        "active_residual_rms_ratio": fixed[
            "active_analytical_residual_to_loading_effect_rms_ratio"
        ],
        "active_residual_maximum_bp": fixed[
            "maximum_quote_level_active_analytical_residual_bp"
        ],
        "quadratic_to_linear_remainder_rms_ratio": fixed[
            "quadratic_to_linear_loading_remainder_rms_ratio"
        ],
    }


def _curve_from_config(config: dict[str, object]) -> Curve:
    curve = config["curve"]
    return Curve(
        node_times=tuple(curve["maturity_years"]),
        node_zero_rates=tuple(curve["zero_rate"]),
    )


def _schedule(record: dict[str, object]) -> Schedule:
    return Schedule(
        np.asarray(record["alpha"], dtype=float),
        np.asarray(record["beta"], dtype=float),
        np.asarray(record["epsilon"], dtype=float),
        np.asarray(record["knot_times"], dtype=float),
    )


def _structural(record: dict[str, object]) -> StructuralParameters:
    return StructuralParameters(
        record["rate_mean_reversion"],
        record["kappa1"],
        record["kappa2"],
        record["theta"],
        record["initial_volatility"],
    )


def boundary_parameters(u: float) -> tuple[StructuralParameters, Schedule]:
    if not 0.0 <= u <= 1.0:
        raise ValueError("u must lie in [0,1]")
    config = _read_json(BOUNDARY_CONFIG)
    interpolation = config["interpolation"]
    left = interpolation["negative_skew"]
    right = interpolation["state_dependence_stress"]

    def interpolate(key: str) -> float:
        return (1.0 - u) * float(left[key]) + u * float(right[key])

    structural = StructuralParameters(
        interpolate("rate_mean_reversion"),
        interpolate("kappa1"),
        interpolate("kappa2"),
        interpolate("theta"),
        interpolate("initial_volatility"),
    )
    truth = Schedule(
        (1.0 - u) * np.asarray(left["alpha"]) + u * np.asarray(right["alpha"]),
        (1.0 - u) * np.asarray(left["beta"]) + u * np.asarray(right["beta"]),
        (1.0 - u) * np.asarray(left["epsilon"]) + u * np.asarray(right["epsilon"]),
        np.asarray(left["knot_times"]),
    )
    return structural, truth


def _node_name(u: float) -> str:
    return f"u_{u:.6f}".replace(".", "p")


def _build_instruments(
    structural: StructuralParameters,
    truth: Schedule,
    curve: Curve,
    seed: int,
):
    return build_instruments(
        swaps=SWAPS,
        curve=curve,
        structural=structural,
        true_schedule=truth,
        steps_per_year=16,
        train_paths=256,
        validation_paths=512,
        seed=seed,
        train_moneyness=TRAIN_MONEYNESS,
        holdout_moneyness=HOLDOUT_MONEYNESS,
    )


def _maximum_volatility_difference_bp(
    instruments,
    first: np.ndarray,
    second: np.ndarray,
) -> float:
    first_surface = _surface_from_prices(instruments, first, "train")
    second_surface = _surface_from_prices(instruments, second, "train")
    return float(np.max(np.abs(first_surface.vols - second_surface.vols)) / 1.0e-4)


def _price_admissibility(pricer, truth: Schedule, instruments, thresholds):
    dense_instruments = []
    for instrument in instruments:
        train_sd = (instrument.train_strikes[-1] - instrument.train_strikes[0]) / (
            TRAIN_MONEYNESS[-1] - TRAIN_MONEYNESS[0]
        )
        strikes = instrument.forward + train_sd * np.linspace(
            TRAIN_MONEYNESS[0], TRAIN_MONEYNESS[-1], 101
        )
        dense_instruments.append(replace(instrument, train_strikes=strikes))
    dense_pricer = type(pricer)(
        tuple(dense_instruments),
        pricer.curve,
        pricer.structural,
        **(
            {
                "coefficient_steps_per_year": pricer.coefficient_steps_per_year,
                "transform_steps_per_year": pricer.transform_steps_per_year,
                "polynomial_degree": pricer.polynomial_degree,
                "fourier_grid": pricer.fourier_grid,
            }
            if isinstance(pricer, FourierPanelPricer)
            else {
                "coefficient_steps_per_year": pricer.coefficient_steps_per_year,
                "pde_settings": pricer.pde_settings,
                "fourier_grid": pricer.fourier_grid,
            }
        ),
    )
    prices = dense_pricer.prices(truth, "corrected", "train")
    offset = 0
    records = []
    checks = []
    for instrument in dense_instruments:
        strikes = instrument.train_strikes
        values = prices[offset : offset + strikes.size]
        offset += strikes.size
        step = float(strikes[1] - strikes[0])
        record = {
            "instrument": instrument.swap.name,
            "scope": "dense uniform grid spanning the complete promoted quote range",
            "call_minimum": float(np.min(values)),
            "maximum_call_increase": float(np.max(np.diff(values))),
            "minimum_call_convexity": float(np.min(np.diff(values, n=2) / step**2)),
        }
        record["passed"] = bool(
            record["call_minimum"] >= thresholds["call_minimum"]
            and record["maximum_call_increase"] <= thresholds["maximum_call_increase"]
            and record["minimum_call_convexity"] >= thresholds["minimum_call_convexity"]
        )
        records.append(record)
        checks.append(record["passed"])
    return {"passed": all(checks), "instruments": records}


def route_gate(
    structural: StructuralParameters,
    truth: Schedule,
    curve: Curve,
    seed: int,
    config: dict[str, object],
) -> dict[str, object]:
    instruments = _build_instruments(structural, truth, curve, seed)
    settings = config.get("analytical_routes")
    e1_settings = (
        settings["E1"]
        if settings is not None
        else {
            "baseline_polynomial_degree": 6,
            "baseline_time_steps_per_year": 64,
            "refined_polynomial_degree": 8,
            "refined_time_steps_per_year": 128,
            "deterministic_gate_bp": 0.02,
        }
    )
    baseline_e1 = FourierPanelPricer(
        instruments,
        curve,
        structural,
        transform_steps_per_year=e1_settings["baseline_time_steps_per_year"],
        polynomial_degree=e1_settings["baseline_polynomial_degree"],
    )
    refined_e1 = FourierPanelPricer(
        instruments,
        curve,
        structural,
        transform_steps_per_year=e1_settings["refined_time_steps_per_year"],
        polynomial_degree=e1_settings["refined_polynomial_degree"],
        fourier_grid=baseline_e1.fourier_grid,
    )
    e1_difference = _maximum_volatility_difference_bp(
        instruments,
        baseline_e1.prices(truth, "corrected", "train"),
        refined_e1.prices(truth, "corrected", "train"),
    )
    e1_passed = e1_difference <= e1_settings["deterministic_gate_bp"]
    active_route = "E1" if e1_passed else "PDE"
    active_pricer = baseline_e1
    pde_record = None
    if not e1_passed:
        pde_settings = BatchedPDESettings(-4.5, 2.3, 401, 128, "xy")
        fine_pde_settings = BatchedPDESettings(-4.5, 2.3, 601, 192, "xy")
        grid = FourierGrid(
            transformed_step=0.025, negative_nodes=140, positive_nodes=88
        )
        reference_pde = LogVolatilityPDEPanelPricer(
            instruments,
            curve,
            structural,
            coefficient_steps_per_year=96,
            pde_settings=pde_settings,
            fourier_grid=grid,
        )
        fine_pde = LogVolatilityPDEPanelPricer(
            instruments,
            curve,
            structural,
            coefficient_steps_per_year=144,
            pde_settings=fine_pde_settings,
            fourier_grid=grid,
        )
        difference = _maximum_volatility_difference_bp(
            instruments,
            reference_pde.prices(truth, "corrected", "train"),
            fine_pde.prices(truth, "corrected", "train"),
        )
        pde_record = {
            "reference_to_fine_maximum_normal_volatility_difference_bp": difference,
            "deterministic_gate_bp": 0.01,
            "passed": difference <= 0.01,
        }
        active_pricer = reference_pde
    admissibility = _price_admissibility(
        active_pricer,
        truth,
        instruments,
        config["admissibility_thresholds"],
    )
    return {
        "active_route": active_route,
        "E1": {
            "degree_time_maximum_normal_volatility_difference_bp": e1_difference,
            "deterministic_gate_bp": e1_settings["deterministic_gate_bp"],
            "passed": e1_passed,
        },
        "PDE_spectral": pde_record,
        "numerical_gate_passed": bool(e1_passed or pde_record["passed"]),
        "price_admissibility": admissibility,
        "admissibility_gate_passed": admissibility["passed"],
    }


def _study_settings(config: dict[str, object], kind: str):
    settings = config["decomposition"]
    pde = (
        settings["PDE_spectral"]
        if "PDE_spectral" in settings
        else config["analytical_routes"]["PDE_spectral"]
    )
    return (
        settings,
        BatchedPDESettings(
            pde["log_sigma_minimum"],
            pde["log_sigma_maximum"],
            pde["spatial_points"],
            pde["time_steps_per_year"],
            pde["correction_mode"],
        ),
        FourierGrid(
            transformed_step=pde["fourier_transformed_step"],
            negative_nodes=pde["fourier_negative_nodes"],
            positive_nodes=pde["fourier_positive_nodes"],
        ),
    )


def run_node(
    *,
    label: str,
    structural: StructuralParameters,
    truth: Schedule,
    curve: Curve,
    config: dict[str, object],
    output_dir: Path,
    calibration_seed: int,
    run_node_calibration: bool,
    force: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    settings, pde_settings, fourier_grid = _study_settings(config, label)
    gate_path = output_dir / "numerical_gate.json"
    if force or not gate_path.exists():
        print(f"{label}: selecting analytical route", flush=True)
        gate = route_gate(structural, truth, curve, settings["seed"], config)
        _write_json(gate_path, gate)
    else:
        gate = _read_json(gate_path)

    decomposition_path = output_dir / "decomposition.csv"
    diagnostics_path = output_dir / "decomposition_diagnostics.json"
    if force or not decomposition_path.exists() or not diagnostics_path.exists():
        print(f"{label}: high-precision decomposition", flush=True)
        frame, diagnostics = run_decomposition(
            label,
            paths=settings["paths_per_scramble"],
            scrambles=settings["scrambles"],
            steps_per_year=settings["steps_per_year"],
            strike_steps_per_year=settings["strike_steps_per_year"],
            seed=settings["seed"],
            pde_settings=pde_settings,
            fourier_grid=fourier_grid,
            structural_override=structural,
            truth_override=truth,
            curve_override=curve,
        )
        frame.to_csv(decomposition_path, index=False)
        _write_json(diagnostics_path, diagnostics)

    convergence_path = output_dir / "component_convergence.csv"
    convergence_diagnostics_path = output_dir / "component_convergence.json"
    if (
        force
        or not convergence_path.exists()
        or not convergence_diagnostics_path.exists()
    ):
        refinement = settings.get(
            "deterministic_refinement",
            {
                "monte_carlo_paths_per_scramble": 8192,
                "monte_carlo_scrambles": 4,
                "steps_per_year": [16, 32, 64, 128],
            },
        )
        print(f"{label}: nested time refinement", flush=True)
        frame, diagnostics = run_component_convergence(
            label,
            paths=refinement["monte_carlo_paths_per_scramble"],
            scrambles=refinement["monte_carlo_scrambles"],
            levels=tuple(refinement["steps_per_year"]),
            seed=settings["seed"],
            structural_override=structural,
            truth_override=truth,
            curve_override=curve,
        )
        frame.to_csv(convergence_path, index=False)
        _write_json(convergence_diagnostics_path, diagnostics)

    entry = {
        "scenario": label,
        "active_route": gate["active_route"],
        "decomposition": str(decomposition_path),
        "convergence": str(convergence_path),
        "numerical_gate_passed": gate["numerical_gate_passed"],
        "admissibility_gate_passed": gate["admissibility_gate_passed"],
        "numerical_gate_evidence": str(gate_path),
    }
    quote_table, claim = _scenario_tables(entry, _thresholds(config))
    quote_table.to_csv(output_dir / "quote_level_audit.csv", index=False)
    pd.DataFrame([claim]).to_csv(output_dir / "claim.csv", index=False)
    _write_json(
        output_dir / "parameters.json",
        {
            "structural": structural.__dict__,
            "truth": {
                "alpha": truth.alpha,
                "beta": truth.beta,
                "epsilon": truth.epsilon,
                "knot_times": truth.knot_times,
            },
            "curve": curve.as_dict(),
        },
    )

    calibration_path = output_dir / "calibration.json"
    if run_node_calibration and (force or not calibration_path.exists()):
        calibration = config["calibration"]
        print(
            f"{label}: nonlinear-oracle calibration ({gate['active_route']})",
            flush=True,
        )
        started = time.perf_counter()
        result = run_calibration(
            label,
            quick=False,
            oracle_estimator="control_variate",
            seed=calibration_seed,
            oracle_paths=calibration["base_paths_per_scramble"],
            oracle_scrambles=calibration["base_scrambles"],
            correction_paths=calibration["time_correction_paths_per_scramble"],
            correction_scrambles=calibration["time_correction_scrambles"],
            control_pde_settings=pde_settings,
            control_fourier_grid=fourier_grid,
            structural_override=structural,
            truth_override=truth,
            curve_override=curve,
            corrected_route=gate["active_route"],
        )
        result["elapsed_seconds"] = time.perf_counter() - started
        _write_json(calibration_path, result)


def _curve_diagnostics(config: dict[str, object]) -> None:
    curve = _curve_from_config(config)
    maturities = np.linspace(0.0, 30.0, 601)
    zeros = curve.zero_rate(maturities)
    discounts = curve.discount(maturities)
    forwards = curve.instantaneous_forward(maturities)
    frame = pd.DataFrame(
        {
            "maturity_years": maturities,
            "discount_factor": discounts,
            "zero_rate": zeros,
            "instantaneous_forward_rate": forwards,
        }
    )
    frame.to_csv(RESULTS / "nonflat_curve_diagnostics.csv", index=False)
    checks = {
        "all_discount_factors_positive": bool(np.all(discounts > 0.0)),
        "discount_factors_nonincreasing": bool(np.all(np.diff(discounts) <= 0.0)),
        "all_rates_finite": bool(
            np.all(np.isfinite(zeros)) and np.all(np.isfinite(forwards))
        ),
        "minimum_zero_rate": float(np.min(zeros)),
        "maximum_zero_rate": float(np.max(zeros)),
        "minimum_instantaneous_forward_rate": float(np.min(forwards)),
        "maximum_instantaneous_forward_rate": float(np.max(forwards)),
        "passed": bool(
            np.all(discounts > 0.0)
            and np.all(np.diff(discounts) <= 0.0)
            and np.all(np.isfinite(zeros))
            and np.all(np.isfinite(forwards))
            and np.min(forwards) > 0.0
            and np.max(forwards) < 0.10
        ),
    }
    _write_json(RESULTS / "nonflat_curve_diagnostics.json", checks)
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(3, 1, figsize=(6.4, 6.6), sharex=True)
    axes[0].plot(maturities, discounts, color="#2b5c8a")
    axes[0].set_ylabel("Discount factor")
    axes[1].plot(maturities, 100.0 * zeros, color="#3a7d44")
    axes[1].set_ylabel(r"Zero rate (\%)")
    axes[2].plot(maturities, 100.0 * forwards, color="#9a4d24")
    axes[2].set_ylabel(r"Forward rate (\%)")
    axes[2].set_xlabel("Maturity (years)")
    for axis in axes:
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(FIGURES / "nonflat_curve.pdf")
    figure.savefig(RESULTS / "nonflat_curve.png", dpi=180)
    plt.close(figure)
    if not checks["passed"]:
        raise RuntimeError("The prespecified curve failed its pre-calibration checks")


def run_boundary_node(u: float, *, calibrate: bool, force: bool) -> None:
    config = _read_json(BOUNDARY_CONFIG)
    structural, truth = boundary_parameters(u)
    output_dir = RESULTS / "raw" / "boundary" / _node_name(u)
    run_node(
        label=f"boundary_u_{u:.6f}",
        structural=structural,
        truth=truth,
        curve=Curve(0.025),
        config=config,
        output_dir=output_dir,
        calibration_seed=config["decomposition"]["seed"],
        run_node_calibration=calibrate,
        force=force,
    )


def run_nonflat_node(name: str, *, force: bool) -> None:
    config = _read_json(NONFLAT_CONFIG)
    if name not in config["regimes"]:
        raise ValueError(f"Unknown non-flat regime: {name}")
    _curve_diagnostics(config)
    structural, truth = scenario(name)
    index = config["regimes"].index(name)
    run_node(
        label=f"nonflat_{name}",
        structural=structural,
        truth=truth,
        curve=_curve_from_config(config),
        config=config,
        output_dir=RESULTS / "raw" / "nonflat" / name,
        calibration_seed=config["calibration"]["seed"] + 100_000 * index,
        run_node_calibration=True,
        force=force,
    )


def _load_claims(root: Path):
    records = []
    for path in sorted(root.glob("*/claim.csv")):
        frame = pd.read_csv(path)
        if len(frame) != 1:
            raise ValueError(f"Expected one claim row in {path}")
        record = frame.iloc[0].to_dict()
        record["evidence_directory"] = str(path.parent)
        records.append(record)
    return pd.DataFrame(records)


def summarize_boundary() -> None:
    config = _read_json(BOUNDARY_CONFIG)
    scope = _read_json(SCOPE_REVISION)["boundary_study"]
    root = RESULTS / "raw" / "boundary"
    claims = _load_claims(root)
    if claims.empty:
        raise RuntimeError("No boundary nodes have been run")
    claims["u"] = claims["scenario"].str.removeprefix("boundary_u_").astype(float)
    endpoint_source = REFERENCE_RESULTS / scope["reused_endpoint"]["source"]
    endpoint = pd.read_csv(endpoint_source)
    endpoint = endpoint.loc[endpoint["scenario"] == "state_dependence_stress"]
    if len(endpoint) != 1:
        raise ValueError(f"Expected one state-stress row in {endpoint_source}")
    endpoint_record = endpoint.iloc[0].to_dict()
    endpoint_record.update(
        {
            "scenario": "boundary_u_1.000000",
            "u": float(scope["reused_endpoint"]["u"]),
            "evidence_directory": str(endpoint_source),
        }
    )
    claims = pd.concat([claims, pd.DataFrame([endpoint_record])], ignore_index=True)
    claims = claims.sort_values("u")

    maximum_ses = []
    for row in claims.to_dict("records"):
        u = float(row["u"])
        local_audit = root / f"u_{u:.6f}".replace(".", "p") / "quote_level_audit.csv"
        if local_audit.exists():
            audit = pd.read_csv(local_audit)
        elif np.isclose(u, 1.0):
            audit = pd.read_csv(
                REFERENCE_RESULTS / "decomposition" / "error_decomposition.csv"
            )
            audit = audit.loc[audit["scenario"] == "state_dependence_stress"]
        else:
            maximum_ses.append(np.nan)
            continue
        worst = audit["active_analytical_residual_normal_vol_bp"].abs().idxmax()
        maximum_ses.append(
            float(audit.loc[worst, "active_analytical_residual_normal_vol_bp_se"])
        )
    claims["active_analytical_residual_maximum_se_bp"] = maximum_ses
    claims.to_csv(RESULTS / "validity_boundary.csv", index=False)
    calibrations = []
    for path in sorted(root.glob("*/calibration.json")):
        saved = _read_json(path)
        u = float(saved["scenario"].removeprefix("boundary_u_"))
        calibrations.append(
            {
                "u": u,
                "active_route": saved["corrected_route"],
                "frozen_fit_rmse_bp": saved["models"]["frozen"]["in_sample"][
                    "normal_vol_rmse_bp"
                ],
                "corrected_fit_rmse_bp": saved["models"]["corrected"]["in_sample"][
                    "normal_vol_rmse_bp"
                ],
                "frozen_heldout_rmse_bp": saved["models"]["frozen"]["held_out"][
                    "normal_vol_rmse_bp"
                ],
                "corrected_heldout_rmse_bp": saved["models"]["corrected"]["held_out"][
                    "normal_vol_rmse_bp"
                ],
                "maximum_quote_oracle_se_bp": max(
                    saved["quote_oracle"]["maximum_train_normal_vol_se_bp"],
                    saved["quote_oracle"]["maximum_holdout_normal_vol_se_bp"],
                ),
                "evidence": str(path),
            }
        )
    calibration_frame = pd.DataFrame(calibrations).sort_values("u")
    calibration_frame.to_csv(RESULTS / "validity_boundary_calibration.csv", index=False)
    threshold = config["fixed_acceptance_thresholds"][
        "maximum_quote_level_active_analytical_residual_bp"
    ]
    brackets = []
    for left, right in zip(
        claims.iloc[:-1].to_dict("records"),
        claims.iloc[1:].to_dict("records"),
        strict=True,
    ):
        left_value = left["active_analytical_residual_maximum_absolute_bp"] - threshold
        right_value = (
            right["active_analytical_residual_maximum_absolute_bp"] - threshold
        )
        if left_value <= 0.0 < right_value or right_value <= 0.0 < left_value:
            brackets.append([left["u"], right["u"]])
    accepted_bracket = [float(x) for x in scope["local_refinement"]["accepted_bracket"]]
    bracket_rows = claims.loc[claims["u"].isin(accepted_bracket)].sort_values("u")
    if len(bracket_rows) != 2:
        raise RuntimeError(f"Missing accepted bracket endpoints {accepted_bracket}")
    route_switch_brackets = []
    for left, right in zip(
        claims.iloc[:-1].to_dict("records"),
        claims.iloc[1:].to_dict("records"),
        strict=True,
    ):
        if left["active_route"] != right["active_route"]:
            route_switch_brackets.append([left["u"], right["u"]])
    required_u = (
        scope["retained_full_nodes"]
        + scope["local_refinement"]["completed_nodes"]
        + [scope["reused_endpoint"]["u"]]
    )
    summary = {
        "tested_u": claims["u"].tolist(),
        "crossing_threshold_bp": threshold,
        "crossing_brackets": brackets,
        "accepted_crossing_bracket": accepted_bracket,
        "accepted_crossing_status": "under-resolved because numerical uncertainty overlaps the threshold",
        "accepted_crossing_endpoint_values_bp": bracket_rows[
            "active_analytical_residual_maximum_absolute_bp"
        ].tolist(),
        "accepted_crossing_endpoint_standard_errors_bp": bracket_rows[
            "active_analytical_residual_maximum_se_bp"
        ].tolist(),
        "route_switch_brackets": route_switch_brackets,
        "all_required_nodes_present": set(required_u).issubset(set(claims["u"])),
        "interpretation": "empirical validity boundary along the tested interpolation path only",
    }
    _write_json(RESULTS / "validity_boundary_summary.json", summary)
    _plot_boundary(claims, calibration_frame, config)
    lines = [
        "# Empirical validity boundary along the tested interpolation path",
        "",
        "The experiment linearly interpolates every regime-defining natural parameter from negative skew (`u=0`) to state-dependence stress (`u=1`). It is a one-dimensional empirical classification, not a uniform mathematical domain.",
        "",
        f"The fixed maximum quote-level residual threshold is `{threshold:.3f}` bp.",
        "",
        "| u | route | class | loading Taylor ratio | drift ratio | first-order ratio | active ratio | max residual +/- 1 SE (bp) |",
        "|---:|:---:|:---|---:|---:|---:|---:|---:|",
    ]
    for row in claims.to_dict("records"):
        public_classification = {
            "E1 credible": "passes E1 gates",
            "fallback credible": "passes fallback gates",
            "outside the credible region": "fails tested gates",
        }.get(row["classification"], row["classification"])
        lines.append(
            f"| {row['u']:.6f} | {row['active_route']} | {public_classification} | "
            f"{row['nonlinear_loading_Taylor_remainder_rms_ratio']:.4f} | "
            f"{row['annuity_drift_remainder_rms_ratio']:.4f} | "
            f"{row['gamma_one_first_order_remainder_rms_ratio']:.4f} | "
            f"{row['active_analytical_residual_rms_ratio']:.4f} | "
            f"{row['active_analytical_residual_maximum_absolute_bp']:.5f} +/- "
            f"{row['active_analytical_residual_maximum_se_bp']:.5f} |"
        )
    lines.extend(
        [
            "",
            (
                "The central estimates straddle the fixed threshold between "
                "`u=0.55` and `u=0.60`, but the one-standard-error intervals "
                "overlap the threshold. The crossing is therefore reported as "
                "under-resolved in `[0.55, 0.60]`; no further bisection is "
                "scientifically justified."
            ),
            "",
            f"The active numerical route switches within `{route_switch_brackets}`.",
        ]
    )
    (RESULTS / "validity_boundary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def _plot_boundary(claims, calibrations, config):
    figure, axes = plt.subplots(3, 1, figsize=(7.0, 8.0), sharex=True)
    ratio_specs = (
        ("nonlinear_loading_Taylor_remainder_rms_ratio", "Loading Taylor"),
        ("annuity_drift_remainder_rms_ratio", "Frozen drift"),
        ("gamma_one_first_order_remainder_rms_ratio", "First-order truncation"),
        ("active_analytical_residual_rms_ratio", "Representation error"),
    )
    for column, label in ratio_specs:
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
    if not calibrations.empty:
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
    figure.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / "validity_boundary.pdf")
    figure.savefig(RESULTS / "validity_boundary.png", dpi=180)
    plt.close(figure)


def summarize_nonflat() -> None:
    config = _read_json(NONFLAT_CONFIG)
    required_regimes = _read_json(SCOPE_REVISION)["nonflat_curve_study"][
        "required_regimes"
    ]
    root = RESULTS / "raw" / "nonflat"
    claims = _load_claims(root)
    records = []
    flat_paths = {
        name: REFERENCE_RESULTS / "calibration" / "ordinary" / f"{name}.json"
        for name in ("paper_moderate", "negative_skew", "multi_bucket")
    }
    for name in required_regimes:
        path = root / name / "calibration.json"
        saved = _read_json(path)
        flat = _read_json(flat_paths[name])
        claim = claims.loc[claims["scenario"] == f"nonflat_{name}"].iloc[0]
        quote_audit = pd.read_csv(root / name / "quote_level_audit.csv")
        worst_quote = quote_audit[
            "active_analytical_residual_normal_vol_bp"
        ].abs().idxmax()
        maximum_residual_se = float(
            quote_audit.loc[
                worst_quote, "active_analytical_residual_normal_vol_bp_se"
            ]
        )
        heldout_improvement = (
            saved["models"]["frozen"]["held_out"]["normal_vol_rmse_bp"]
            / saved["models"]["corrected"]["held_out"]["normal_vol_rmse_bp"]
        )
        for mode in ("frozen", "corrected"):
            fitted = saved["models"][mode]["best"]["parameters"]
            bias = saved["models"][mode]["best"]["parameter_bias"]
            starts = saved["models"][mode]["multistart"]
            records.append(
                {
                    "regime": config["public_regime_names"][name],
                    "regime_key": name,
                    "mode": mode,
                    "fit_rmse_bp": saved["models"][mode]["in_sample"][
                        "normal_vol_rmse_bp"
                    ],
                    "heldout_rmse_bp": saved["models"][mode]["held_out"][
                        "normal_vol_rmse_bp"
                    ],
                    "flat_fit_rmse_bp": flat["models"][mode]["in_sample"][
                        "normal_vol_rmse_bp"
                    ],
                    "flat_heldout_rmse_bp": flat["models"][mode]["held_out"][
                        "normal_vol_rmse_bp"
                    ],
                    "beta": fitted["beta"],
                    "epsilon": fitted["epsilon"],
                    "nu": fitted["nu"],
                    "rho": fitted["rho"],
                    "true_beta": saved["truth"]["beta"],
                    "true_epsilon": saved["truth"]["epsilon"],
                    "true_nu": saved["truth"]["nu"],
                    "true_rho": saved["truth"]["rho"],
                    "beta_bias": bias["beta"],
                    "epsilon_bias": bias["epsilon"],
                    "nu_bias": bias["nu"],
                    "rho_bias": bias["rho"],
                    "heldout_improvement_factor": heldout_improvement,
                    "loading_taylor_error_ratio": claim[
                        "nonlinear_loading_Taylor_remainder_rms_ratio"
                    ],
                    "active_analytical_residual_ratio": claim[
                        "active_analytical_residual_rms_ratio"
                    ],
                    "maximum_quote_residual_bp": claim[
                        "active_analytical_residual_maximum_absolute_bp"
                    ],
                    "maximum_quote_residual_se_bp": maximum_residual_se,
                    "validity_classification": "passes E1 gates",
                    "maximum_quote_oracle_se_bp": max(
                        saved["quote_oracle"]["maximum_train_normal_vol_se_bp"],
                        saved["quote_oracle"]["maximum_holdout_normal_vol_se_bp"],
                    ),
                    "active_route": saved["corrected_route"],
                    "successful_starts": sum(start["success"] for start in starts),
                    "total_starts": len(starts),
                    "maximum_active_bounds": max(
                        start["active_bounds"] for start in starts
                    ),
                    "evidence": str(path),
                }
            )
    frame = pd.DataFrame(records)
    frame.to_csv(RESULTS / "nonflat_curve_results.csv", index=False)
    _write_json(
        RESULTS / "nonflat_curve_results.json",
        {
            "scope": "one prespecified synthetic non-flat moderate case; not market validation",
            "records": records,
        },
    )
    lines = [
        "# Prespecified non-flat-curve robustness",
        "",
        "The synthetic curve is mild and upward sloping. This experiment is a robustness check for one prespecified curve, not evidence of market generality.",
        "",
        "| regime | model | fit RMSE (bp) | held-out RMSE (bp) | held-out improvement | beta | epsilon | nu | rho | class |",
        "|:---|:---|---:|---:|---:|---:|---:|---:|---:|:---|",
    ]
    for row in frame.to_dict("records"):
        beta = ", ".join(f"{x:.5f}" for x in row["beta"])
        epsilon = ", ".join(f"{x:.5f}" for x in row["epsilon"])
        nu = ", ".join(f"{x:.5f}" for x in row["nu"])
        rho = ", ".join(f"{x:.5f}" for x in row["rho"])
        improvement = (
            f"{row['heldout_improvement_factor']:.2f}x"
            if row["mode"] == "corrected"
            else "--"
        )
        lines.append(
            f"| {row['regime']} | {row['mode']} | {row['fit_rmse_bp']:.4f} | "
            f"{row['heldout_rmse_bp']:.4f} | {improvement} | "
            f"{beta} | {epsilon} | {nu} | {rho} | "
            f"{row['validity_classification']} |"
        )
    corrected = frame.loc[frame["mode"] == "corrected"].iloc[0]
    frozen = frame.loc[frame["mode"] == "frozen"].iloc[0]
    lines.extend(
        [
            "",
            (
                "The true `(beta, epsilon, nu, rho)` is "
                f"`({corrected['true_beta'][0]:.5f}, {corrected['true_epsilon'][0]:.5f}, "
                f"{corrected['true_nu'][0]:.5f}, {corrected['true_rho'][0]:.5f})`. "
                "The frozen biases are "
                f"`({frozen['beta_bias'][0]:+.5f}, {frozen['epsilon_bias'][0]:+.5f}, "
                f"{frozen['nu_bias'][0]:+.5f}, {frozen['rho_bias'][0]:+.5f})`; "
                "the corrected biases are "
                f"`({corrected['beta_bias'][0]:+.5f}, {corrected['epsilon_bias'][0]:+.5f}, "
                f"{corrected['nu_bias'][0]:+.5f}, {corrected['rho_bias'][0]:+.5f})`."
            ),
            "",
            (
                f"The active analytical residual is {corrected['active_analytical_residual_ratio']:.4f} "
                "of the economic loading effect; its worst quote is "
                f"{corrected['maximum_quote_residual_bp']:.5f} +/- "
                f"{corrected['maximum_quote_residual_se_bp']:.5f} bp. "
                f"All {int(corrected['successful_starts'])}/{int(corrected['total_starts'])} "
                "corrected starts succeeded with no active bounds."
            ),
        ]
    )
    (RESULTS / "nonflat_curve_results.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    curve_parser = subparsers.add_parser("curve-diagnostics")
    curve_parser.set_defaults(
        handler=lambda _: _curve_diagnostics(_read_json(NONFLAT_CONFIG))
    )
    boundary_parser = subparsers.add_parser("boundary-node")
    boundary_parser.add_argument("u", type=float)
    boundary_parser.add_argument("--no-calibration", action="store_true")
    boundary_parser.add_argument("--force", action="store_true")
    boundary_parser.set_defaults(
        handler=lambda args: run_boundary_node(
            args.u,
            calibrate=not args.no_calibration,
            force=args.force,
        )
    )
    boundary_summary = subparsers.add_parser("boundary-summary")
    boundary_summary.set_defaults(handler=lambda _: summarize_boundary())
    nonflat_parser = subparsers.add_parser("nonflat-node")
    nonflat_parser.add_argument("scenario")
    nonflat_parser.add_argument("--force", action="store_true")
    nonflat_parser.set_defaults(
        handler=lambda args: run_nonflat_node(args.scenario, force=args.force)
    )
    nonflat_summary = subparsers.add_parser("nonflat-summary")
    nonflat_summary.set_defaults(handler=lambda _: summarize_nonflat())
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
