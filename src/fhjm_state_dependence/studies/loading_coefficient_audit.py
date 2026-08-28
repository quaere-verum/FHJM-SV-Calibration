#!/usr/bin/env python3
"""Narrow coefficient-level loading audit for the five paper regimes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fhjm_state_dependence.calibration.model import (
    Curve,
    simulate_projected_swap_rate,
)
from fhjm_state_dependence.calibration.scenarios import scenario
from fhjm_state_dependence.studies.error_decomposition import _antithetic_normals
from fhjm_state_dependence.studies.ordinary_calibration import SWAPS

SCENARIOS = (
    "paper_moderate",
    "negative_skew",
    "multi_bucket",
    "state_dependence_stress",
    "broad_logvol_stress",
)
ENERGY_KEYS = (
    "exact_loading_energy",
    "frozen_error_energy",
    "linear_xy_error_energy",
    "quadratic_error_energy",
    "linear_increment_energy",
    "x_increment_energy",
    "y_increment_energy",
    "xy_increment_cross_energy",
)


def _standard_error(values: np.ndarray) -> float:
    if values.size < 2:
        return 0.0
    return float(np.std(values, ddof=1) / np.sqrt(values.size))


def _metrics(statistics: dict[str, float]) -> dict[str, float]:
    exact = max(statistics["exact_loading_energy"], 1.0e-30)
    increment = max(statistics["linear_increment_energy"], 1.0e-30)
    return {
        "R_frozen": float(np.sqrt(statistics["frozen_error_energy"] / exact)),
        "R_linear": float(np.sqrt(statistics["linear_xy_error_energy"] / exact)),
        "R_quadratic": float(np.sqrt(statistics["quadratic_error_energy"] / exact)),
        "E_x": statistics["x_increment_energy"] / increment,
        "E_y": statistics["y_increment_energy"] / increment,
        "E_xy": statistics["xy_increment_cross_energy"] / increment,
    }


def _checkpoint(path: Path, configuration: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"configuration": configuration, "rows": rows},
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def run(
    *,
    output_dir: Path,
    accepted_results: Path,
    paths: int = 32768,
    scrambles: int = 8,
    steps_per_year: int = 128,
    seed: int = 20260826,
    scenarios: tuple[str, ...] = SCENARIOS,
    resume: bool = True,
) -> tuple[Path, Path]:
    """Run missing coefficient diagnostics without touching accepted inputs."""
    if paths < 2 or paths & (paths - 1):
        raise ValueError("paths must be an even power of two")
    configuration: dict[str, Any] = {
        "paths_per_scramble": paths,
        "scrambles": scrambles,
        "steps_per_year": steps_per_year,
        "previous_steps_per_year": steps_per_year // 2,
        "time_discretization_correction_applied": True,
        "time_discretization_correction": "first-order weak Richardson: 2*fine - coarse",
        "seed": seed,
        "scenarios": list(scenarios),
        "instruments": [swap.name for swap in SWAPS],
        "measure_mode": "frozen",
        "loading_mode": "exact",
    }
    checkpoint = output_dir / "loading_coefficient_audit_checkpoint.json"
    rows: list[dict[str, Any]] = []
    if resume and checkpoint.is_file():
        previous = json.loads(checkpoint.read_text(encoding="utf-8"))
        if previous["configuration"] != configuration:
            raise ValueError("Existing checkpoint uses different audit settings")
        rows = previous["rows"]
    completed = {(row["scenario"], row["instrument"]) for row in rows}
    curve = Curve(0.025)

    for scenario_index, scenario_name in enumerate(scenarios):
        structural, schedule = scenario(scenario_name)
        for instrument_index, swap in enumerate(SWAPS):
            if (scenario_name, swap.name) in completed:
                continue
            grid = np.linspace(
                0.0,
                swap.expiry,
                round(swap.expiry * steps_per_year) + 1,
            )
            replicate_statistics: list[dict[str, float]] = []
            replicate_metrics: list[dict[str, float]] = []
            coarse_statistics: list[dict[str, float]] = []
            coarse_metrics: list[dict[str, float]] = []
            corrected_statistics: list[dict[str, float]] = []
            corrected_metrics: list[dict[str, float]] = []
            for replicate in range(scrambles):
                z0, z1 = _antithetic_normals(
                    paths,
                    grid.size - 1,
                    seed
                    + 1009 * replicate
                    + 7919 * instrument_index
                    + 104729 * scenario_index,
                )
                simulation = simulate_projected_swap_rate(
                    swap=swap,
                    curve=curve,
                    structural=structural,
                    schedule=schedule,
                    time_grid=grid,
                    normal_rate=z0,
                    normal_orthogonal=z1,
                    loading_mode="exact",
                    measure_mode="frozen",
                    collect_coefficient_statistics=True,
                )
                statistics = {
                    key: float(simulation.coefficient_statistics[key])
                    for key in ENERGY_KEYS
                }
                replicate_statistics.append(statistics)
                replicate_metrics.append(_metrics(statistics))
                if grid.size % 2 != 1:
                    raise ValueError("fine grid must contain an even number of steps")
                coarse_grid = grid[::2]
                coarse_z0 = z0.reshape(paths, coarse_grid.size - 1, 2).sum(axis=2) / np.sqrt(2.0)
                coarse_z1 = z1.reshape(paths, coarse_grid.size - 1, 2).sum(axis=2) / np.sqrt(2.0)
                coarse_simulation = simulate_projected_swap_rate(
                    swap=swap,
                    curve=curve,
                    structural=structural,
                    schedule=schedule,
                    time_grid=coarse_grid,
                    normal_rate=coarse_z0,
                    normal_orthogonal=coarse_z1,
                    loading_mode="exact",
                    measure_mode="frozen",
                    collect_coefficient_statistics=True,
                )
                coarse_item = {
                    key: float(coarse_simulation.coefficient_statistics[key])
                    for key in ENERGY_KEYS
                }
                coarse_statistics.append(coarse_item)
                coarse_metrics.append(_metrics(coarse_item))
                corrected_item = {
                    key: 2.0 * statistics[key] - coarse_item[key]
                    for key in ENERGY_KEYS
                }
                if min(
                    corrected_item["exact_loading_energy"],
                    corrected_item["frozen_error_energy"],
                    corrected_item["linear_xy_error_energy"],
                    corrected_item["quadratic_error_energy"],
                    corrected_item["linear_increment_energy"],
                ) <= 0.0:
                    raise FloatingPointError(
                        "Richardson-corrected energy is non-positive"
                    )
                corrected_statistics.append(corrected_item)
                corrected_metrics.append(_metrics(corrected_item))

            fine_mean_statistics = {
                key: float(np.mean([item[key] for item in replicate_statistics]))
                for key in ENERGY_KEYS
            }
            coarse_mean_statistics = {
                key: float(np.mean([item[key] for item in coarse_statistics]))
                for key in ENERGY_KEYS
            }
            mean_statistics = {
                key: 2.0 * fine_mean_statistics[key] - coarse_mean_statistics[key]
                for key in ENERGY_KEYS
            }
            point = _metrics(mean_statistics)
            fine_point = _metrics(fine_mean_statistics)
            coarse_point = _metrics(coarse_mean_statistics)
            row: dict[str, Any] = {
                "scenario": scenario_name,
                "instrument": swap.name,
                "expiry_years": swap.expiry,
                "tenor_years": swap.tenor,
                "paths_per_scramble": paths,
                "scrambles": scrambles,
                "steps_per_year": steps_per_year,
            }
            for key, value in mean_statistics.items():
                row[key] = value
                row[f"{key}_fine_grid"] = fine_mean_statistics[key]
                row[f"{key}_coarse_grid"] = coarse_mean_statistics[key]
            for key, value in point.items():
                values = np.asarray([item[key] for item in corrected_metrics], dtype=float)
                row[key] = value
                row[f"{key}_standard_error"] = _standard_error(values)
                paired_time_differences = np.asarray(
                    [
                        fine[key] - coarse[key]
                        for fine, coarse in zip(
                            replicate_metrics, coarse_metrics, strict=True
                        )
                    ],
                    dtype=float,
                )
                row[f"{key}_fine_grid"] = fine_point[key]
                row[f"{key}_coarse_grid"] = coarse_point[key]
                row[f"{key}_time_refinement_difference"] = (
                    fine_point[key] - coarse_point[key]
                )
                row[f"{key}_time_refinement_standard_error"] = _standard_error(
                    paired_time_differences
                )
            row["energy_identity_error"] = (
                point["E_x"] + point["E_y"] + point["E_xy"] - 1.0
            )
            rows.append(row)
            _checkpoint(checkpoint, configuration, rows)
            print(f"coefficient audit: completed {scenario_name} {swap.name}", flush=True)

    claims = pd.read_csv(
        accepted_results / "decomposition" / "credible_region_claims.csv"
    ).set_index("scenario")
    records = pd.DataFrame(rows).sort_values(["scenario", "expiry_years"])
    summaries: list[dict[str, Any]] = []
    for scenario_name in scenarios:
        block = records[records["scenario"] == scenario_name]
        summary: dict[str, Any] = {
            "scenario": scenario_name,
            "price_quadratic_to_linear_remainder_rms_ratio": float(
                claims.loc[scenario_name, "quadratic_to_linear_remainder_rms_ratio"]
            ),
        }
        for metric in ("R_frozen", "R_linear", "R_quadratic", "E_y"):
            index = block[metric].idxmax()
            selected = block.loc[index]
            summary[f"maximum_{metric}"] = {
                "instrument": selected["instrument"],
                "estimate": float(selected[metric]),
                "standard_error": float(selected[f"{metric}_standard_error"]),
            }
        cross_index = block["E_xy"].abs().idxmax()
        cross = block.loc[cross_index]
        summary["maximum_absolute_E_xy"] = {
            "instrument": cross["instrument"],
            "estimate": float(cross["E_xy"]),
            "absolute_estimate": abs(float(cross["E_xy"])),
            "standard_error": float(cross["E_xy_standard_error"]),
        }
        summary["maximum_energy_identity_error"] = float(
            block["energy_identity_error"].abs().max()
        )
        summaries.append(summary)

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "loading_coefficient_audit.csv"
    records.to_csv(csv_path, index=False, float_format="%.16g")
    json_path = output_dir / "loading_coefficient_audit.json"
    payload = {
        "schema_version": 1,
        "scope": "narrow coefficient-level loading audit",
        "configuration": configuration,
        "definitions": {
            "R_frozen": "sqrt(E integral sigma^2 (Lambda-Lambda0)^2 dt / E integral sigma^2 Lambda^2 dt)",
            "R_linear": "sqrt(E integral sigma^2 (Lambda-Lambda_linear)^2 dt / E integral sigma^2 Lambda^2 dt)",
            "R_quadratic": "sqrt(E integral sigma^2 (Lambda-Lambda_quadratic)^2 dt / E integral sigma^2 Lambda^2 dt)",
            "E_x": "E integral sigma^2 h_x^2 dt / E integral sigma^2 (h_x+h_y)^2 dt",
            "E_y": "E integral sigma^2 h_y^2 dt / E integral sigma^2 (h_x+h_y)^2 dt",
            "E_xy": "E integral 2 sigma^2 h_x h_y dt / E integral sigma^2 (h_x+h_y)^2 dt",
        },
        "standard_error": "sample standard deviation of replicate-level ratios divided by sqrt(scrambles)",
        "time_refinement": (
            "The displayed point estimate uses the first-order weak Richardson correction "
            "2*fine - coarse. A paired nested Brownian 64-to-128 step-per-year difference "
            "(or the corresponding half-to-fine pair when settings change) is retained for "
            "every metric."
        ),
        "loading_derivatives": {
            "first_derivatives": "closed-form bond/swap derivatives",
            "second_derivatives": "five-point centered differences of closed-form first derivatives",
            "validation": "tests/calibration/test_experiment.py::test_loading_hessian_vector_matches_scaled_finite_differences checks convergence at three perturbed states",
        },
        "records": rows,
        "regime_maxima": summaries,
    }
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    checkpoint.unlink(missing_ok=True)
    return csv_path, json_path


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--results-dir", type=Path, required=True)
    result.add_argument("--paths", type=int, default=32768)
    result.add_argument("--scrambles", type=int, default=8)
    result.add_argument("--steps-per-year", type=int, default=128)
    result.add_argument("--seed", type=int, default=20260826)
    result.add_argument("--force", action="store_true")
    return result


def main(arguments: list[str] | None = None) -> None:
    options = parser().parse_args(arguments)
    checkpoint = options.output_dir / "loading_coefficient_audit_checkpoint.json"
    if options.force:
        checkpoint.unlink(missing_ok=True)
    paths = run(
        output_dir=options.output_dir,
        accepted_results=options.results_dir,
        paths=options.paths,
        scrambles=options.scrambles,
        steps_per_year=options.steps_per_year,
        seed=options.seed,
        resume=not options.force,
    )
    print("\n".join(str(path) for path in paths))


if __name__ == "__main__":
    main()
