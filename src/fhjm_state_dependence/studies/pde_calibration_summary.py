#!/usr/bin/env python3
"""Summarize a PDE calibration, multistart agreement, and grid refinement."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fhjm_state_dependence.studies.pde_pricer_validation import _json_value


def _maximum_pairwise_distance(coordinates: np.ndarray) -> float:
    differences = coordinates[:, None, :] - coordinates[None, :, :]
    return float(np.max(np.linalg.norm(differences, axis=2)))


def run(
    calibration_file: Path,
    refinement_file: Path,
    *,
    pricing_gate_file: Path | None,
    required_starts: int,
) -> dict[str, object]:
    calibration = json.loads(calibration_file.read_text(encoding="utf-8"))
    refinement = json.loads(refinement_file.read_text(encoding="utf-8"))
    if calibration["scenario"] != refinement["scenario"]:
        raise ValueError("Calibration and refinement scenarios do not match")
    records = calibration["multistart"]
    coordinates = np.asarray([record["coordinates"] for record in records])
    fit_rmses = np.asarray([record["fit_rmse_bp"] for record in records])
    parameter_dispersion = {
        parameter: np.ptp(
            np.asarray([record["parameters"][parameter] for record in records]),
            axis=0,
        )
        for parameter in calibration["truth"]
    }
    refinement_changes = {
        section: (
            refinement[section]["normal_vol_rmse_bp"]
            - calibration[section]["normal_vol_rmse_bp"]
        )
        for section in ("in_sample", "held_out")
    }
    pricing_gate = None
    if pricing_gate_file is not None:
        pricing_gate = json.loads(pricing_gate_file.read_text(encoding="utf-8"))
        if pricing_gate["scenario"] != calibration["scenario"]:
            raise ValueError("Pricing gate and calibration scenarios do not match")
    checks = {
        "required_multistarts": len(records) >= required_starts,
        "all_starts_successful": all(record["success"] for record in records),
        "no_active_bounds": all(record["active_bounds"] == 0 for record in records),
        "multistart_fit_rmse_spread_below_0.001_bp": (
            float(np.ptp(fit_rmses)) <= 0.001
        ),
        "multistart_coordinate_distance_below_0.01": (
            _maximum_pairwise_distance(coordinates) <= 0.01
        ),
        "refined_in_sample_rmse_change_below_0.01_bp": (
            abs(refinement_changes["in_sample"]) <= 0.01
        ),
        "refined_heldout_rmse_change_below_0.01_bp": (
            abs(refinement_changes["held_out"]) <= 0.01
        ),
        "pricing_gate_passed": (
            True if pricing_gate is None else pricing_gate["gate_passed"]
        ),
    }
    return {
        "gate": 3,
        "scenario": calibration["scenario"],
        "calibration_configuration": calibration["configuration_name"],
        "refinement_configuration": refinement["evaluation_configuration"],
        "multistart": {
            "required_starts": required_starts,
            "completed_starts": len(records),
            "fit_rmse_bp": fit_rmses,
            "fit_rmse_spread_bp": float(np.ptp(fit_rmses)),
            "maximum_coordinate_distance": _maximum_pairwise_distance(coordinates),
            "natural_parameter_peak_to_peak": parameter_dispersion,
        },
        "best": calibration["best"],
        "reference_grid_error": {
            "in_sample": calibration["in_sample"],
            "held_out": calibration["held_out"],
        },
        "refined_grid_error": {
            "in_sample": refinement["in_sample"],
            "held_out": refinement["held_out"],
        },
        "refined_minus_reference_rmse_bp": refinement_changes,
        "checks": checks,
        "calibration_accepted": all(checks.values()),
        "evidence": {
            "calibration": str(calibration_file),
            "refinement": str(refinement_file),
            "pricing_gate": (
                None if pricing_gate_file is None else str(pricing_gate_file)
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration_file", type=Path)
    parser.add_argument("refinement_file", type=Path)
    parser.add_argument("--pricing-gate", type=Path)
    parser.add_argument("--required-starts", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    result = run(
        arguments.calibration_file,
        arguments.refinement_file,
        pricing_gate_file=arguments.pricing_gate,
        required_starts=arguments.required_starts,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(_json_value(result), indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(_json_value(result), indent=2))


if __name__ == "__main__":
    main()
