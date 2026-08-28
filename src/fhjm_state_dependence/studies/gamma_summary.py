#!/usr/bin/env python3
"""Collect the resolved Phase 5 gamma-scaling experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def summarize(input_files: list[Path]) -> dict[str, object]:
    if not input_files:
        raise ValueError("At least one Phase 5 result is required")
    scenarios: dict[str, object] = {}
    for input_file in input_files:
        result = json.loads(input_file.read_text(encoding="utf-8"))
        if result.get("phase") != 5:
            raise ValueError(f"Not a Phase 5 result: {input_file}")
        scenario = result["scenario"]
        if scenario in scenarios:
            raise ValueError(f"Duplicate scenario: {scenario}")
        instruments = []
        for instrument in result["instruments"]:
            gamma_one = next(
                item for item in instrument["scaling"] if item["gamma"] == 1.0
            )
            instruments.append(
                {
                    "instrument": instrument["instrument"],
                    "resolved_gamma_count": instrument["resolved_gamma_count"],
                    "resolved_log_log_slope": instrument["resolved_log_log_slope"],
                    "quadratic_scaling_demonstrated": instrument[
                        "quadratic_scaling_demonstrated"
                    ],
                    "remainder_rms_divided_by_gamma_squared_bp": [
                        item["remainder_rms_divided_by_gamma_squared_bp"]
                        for item in instrument["scaling"]
                    ],
                    "gamma_one_remainder_rms_bp": gamma_one[
                        "one_sided_remainder_rms_bp"
                    ],
                    "gamma_one_remainder_rms_se_bp": gamma_one[
                        "one_sided_remainder_rms_se_bp"
                    ],
                    "gamma_one_remainder_maximum_absolute_bp": gamma_one[
                        "one_sided_remainder_maximum_absolute_bp"
                    ],
                }
            )
        scenarios[scenario] = {
            "paths_per_scramble": result["paths_per_scramble"],
            "scrambles": result["scrambles"],
            "steps_per_year": result["steps_per_year"],
            "gammas": result["gammas"],
            "instruments": instruments,
            "gate_passed": result["gate_passed"],
            "evidence": str(input_file),
        }
    return {
        "phase": 5,
        "scope": "resolved one-sided call-price remainder scaling",
        "scenarios": scenarios,
        "gate_passed_for_included_scenarios": all(
            scenario["gate_passed"] for scenario in scenarios.values()
        ),
        "interpretation": (
            "The one-sided call-price remainder is tested over gamma values large "
            "enough to be statistically resolved; a slope near two demonstrates "
            "the required quadratic small-gamma order."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_files", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    result = summarize(arguments.input_files)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"summarized {len(result['scenarios'])} scenarios")


if __name__ == "__main__":
    main()
