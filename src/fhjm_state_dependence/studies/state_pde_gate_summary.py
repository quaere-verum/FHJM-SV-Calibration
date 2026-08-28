#!/usr/bin/env python3
"""Summarize the state-stress PDE refinement gate from full quote arrays."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fhjm_state_dependence.studies.pde_pricer_validation import _json_value


def _maximum_volatility_difference_bp(
    left: dict[str, object],
    right: dict[str, object],
) -> float:
    maximum = 0.0
    for mode in ("frozen", "corrected"):
        for strike_kind in ("train", "holdout"):
            left_vols = np.asarray(
                left[mode][strike_kind]["normal_volatilities"],
                dtype=float,
            )
            right_vols = np.asarray(
                right[mode][strike_kind]["normal_volatilities"],
                dtype=float,
            )
            maximum = max(
                maximum,
                float(np.max(np.abs(left_vols - right_vols)) / 1.0e-4),
            )
    return maximum


def _truth_error(
    validation: dict[str, object],
    quotes: dict[str, object],
    mode: str,
    strike_kind: str,
) -> dict[str, float]:
    model = np.asarray(
        validation["configurations"]["ultra_pde"][mode][strike_kind][
            "normal_volatilities"
        ],
        dtype=float,
    )
    target = np.asarray(
        quotes["quote_surfaces"][strike_kind]["normal_vols"],
        dtype=float,
    )
    difference_bp = (model - target) / 1.0e-4
    return {
        "rmse_bp": float(np.sqrt(np.mean(difference_bp**2))),
        "maximum_absolute_bp": float(np.max(np.abs(difference_bp))),
    }


def run(
    validation_file: Path,
    adjusted_quote_file: Path,
) -> dict[str, object]:
    validation = json.loads(validation_file.read_text(encoding="utf-8"))
    quotes = json.loads(adjusted_quote_file.read_text(encoding="utf-8"))
    if validation["scenario"] != quotes["scenario"]:
        raise ValueError("Validation and quote scenarios do not match")
    configurations = validation["configurations"]
    successive_pde = _maximum_volatility_difference_bp(
        configurations["fine_pde"],
        configurations["ultra_pde"],
    )
    reference_to_ultra = _maximum_volatility_difference_bp(
        configurations["reference"],
        configurations["ultra_pde"],
    )
    domain = max(
        validation["comparisons"]["expanded_domain_minus_reference"][mode][kind][
            "maximum_absolute_normal_volatility_difference_bp"
        ]
        for mode in ("frozen", "corrected")
        for kind in ("train", "holdout")
    )
    fourier = max(
        validation["comparisons"]["fine_fourier_minus_reference"][mode][kind][
            "maximum_absolute_normal_volatility_difference_bp"
        ]
        for mode in ("frozen", "corrected")
        for kind in ("train", "holdout")
    )
    replacement = quotes["quote_oracle"]["frozen_control_replacement"]
    control_shift = max(
        replacement["shifts"][kind][
            "maximum_absolute_target_normal_volatility_shift_bp"
        ]
        for kind in ("train", "holdout")
    )
    tolerance = 0.01
    checks = {
        "successive_pde": successive_pde <= tolerance,
        "reference_to_ultra": reference_to_ultra <= tolerance,
        "domain": domain <= tolerance,
        "fourier": fourier <= tolerance,
        "quote_control": control_shift <= tolerance,
    }
    return {
        "gate": 3,
        "scenario": validation["scenario"],
        "deterministic_tolerance_bp": tolerance,
        "maximum_normal_volatility_difference_bp": {
            "fine_601_192_to_ultra_801_256": successive_pde,
            "reference_401_128_to_ultra_801_256": reference_to_ultra,
            "domain_expansion": domain,
            "fourier_step_0.025_to_0.0125": fourier,
            "original_to_replacement_quote_control": control_shift,
        },
        "truth_parameter_error": {
            mode: {
                kind: _truth_error(validation, quotes, mode, kind)
                for kind in ("train", "holdout")
            }
            for mode in ("frozen", "corrected")
        },
        "checks": checks,
        "gate_passed": all(checks.values()),
        "evidence": {
            "validation": str(validation_file),
            "adjusted_quotes": str(adjusted_quote_file),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation_file", type=Path)
    parser.add_argument("adjusted_quote_file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    result = run(arguments.validation_file, arguments.adjusted_quote_file)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(_json_value(result), indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(_json_value(result), indent=2))


if __name__ == "__main__":
    main()
