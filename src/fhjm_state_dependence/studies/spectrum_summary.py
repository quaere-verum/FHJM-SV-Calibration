#!/usr/bin/env python3
"""Summarize frozen-versus-corrected calibration singular spectra."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fhjm_state_dependence.studies.pde_pricer_validation import _json_value

SCENARIOS = ("paper_moderate", "negative_skew", "multi_bucket")


def run(input_directory: Path) -> dict[str, object]:
    results: dict[str, object] = {}
    for scenario in SCENARIOS:
        records = {
            mode: json.loads(
                (input_directory / f"{scenario}_{mode}.json").read_text(
                    encoding="utf-8"
                )
            )
            for mode in ("frozen", "corrected")
        }
        frozen_values = np.asarray(records["frozen"]["singular_values"], dtype=float)
        corrected_values = np.asarray(
            records["corrected"]["singular_values"],
            dtype=float,
        )
        frozen_weak = np.asarray(
            records["frozen"]["right_singular_vectors"][-1],
            dtype=float,
        )
        corrected_weak = np.asarray(
            records["corrected"]["right_singular_vectors"][-1],
            dtype=float,
        )
        results[scenario] = {
            mode: {
                "singular_values": records[mode]["singular_values"],
                "condition": records[mode]["condition"],
                "rank": records[mode]["rank"],
                "weakest_combination": records[mode][
                    "singular_combinations_strong_to_weak"
                ][-1],
            }
            for mode in ("frozen", "corrected")
        }
        results[scenario]["comparison"] = {
            "corrected_to_frozen_singular_value_ratios": (
                corrected_values / frozen_values
            ),
            "corrected_to_frozen_condition_ratio": (
                records["corrected"]["condition"]
                / records["frozen"]["condition"]
            ),
            "absolute_weakest_vector_cosine": float(
                abs(np.dot(frozen_weak, corrected_weak))
            ),
        }
    return {
        "phase": 7,
        "scope": "accepted ordinary-regime point-estimate spectra",
        "scenarios": results,
        "interpretation": (
            "The correction changes the weighted singular spectra only modestly; "
            "the large parameter-recovery gains therefore primarily reflect "
            "reduced approximation-induced compensation rather than a material "
            "change in intrinsic local identifiability."
        ),
        "remaining_gate_work": (
            "Independent quote-generation and market-like perturbation replicate "
            "families are still required before Gate 7 is complete."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    result = run(arguments.input_directory)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(_json_value(result), indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(_json_value(result), indent=2))


if __name__ == "__main__":
    main()
