#!/usr/bin/env python3
"""Collect completed calibration-replicate audits without raw replicate payloads."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fhjm_state_dependence.studies.pde_pricer_validation import _json_value

REQUIRED_FAMILIES = {"qmc": 8, "market": 20}


def _distribution(values: np.ndarray) -> dict[str, object]:
    return {
        "mean": np.mean(values, axis=0),
        "standard_deviation": np.std(values, axis=0, ddof=1),
        "minimum": np.min(values, axis=0),
        "maximum": np.max(values, axis=0),
    }


def _right_vector_summary(
    records: list[dict[str, object]],
    mode: str,
    coordinate_labels: list[str],
) -> dict[str, object]:
    vectors = np.asarray(
        [record["models"][mode]["best"]["right_singular_vectors"] for record in records],
        dtype=float,
    )
    reference = vectors[0]
    signs = np.where(np.einsum("rkj,kj->rk", vectors, reference) < 0.0, -1.0, 1.0)
    aligned = vectors * signs[:, :, None]
    summary = _distribution(aligned)
    summary["weakest_coordinate_direction_mean"] = dict(
        zip(coordinate_labels, summary["mean"][-1], strict=True)
    )
    return summary


def _classification(families: dict[str, object]) -> str:
    paired = [family["paired_comparison"] for family in families.values()]
    if any(
        item["material_condition_change"]
        or item["material_weakest_direction_rotation"]
        for item in paired
    ):
        return "material-identifiability-change"
    if any(item["material_weakest_singular_value_change"] for item in paired):
        return "modest-spectrum-change-without-weak-direction-rotation"
    return "bias-removal-without-material-identifiability-change"


def _family_summary(
    family: dict[str, object],
    required_count: int,
) -> dict[str, object]:
    records = family["replicates"]
    summary = family["summary"]
    paired = summary["paired_comparison"]
    bucket_count = len(summary["frozen"]["parameters"]["alpha"]["mean"])
    coordinate_labels = [
        *(f"log_alpha_{index + 1}" for index in range(bucket_count)),
        *(f"scaled_beta_{index + 1}" for index in range(bucket_count)),
        *(f"log_epsilon_{index + 1}" for index in range(bucket_count)),
    ]
    return {
        "replicate_count": len(records),
        "required_replicate_count": required_count,
        "replicate_count_passed": len(records) >= required_count,
        "quote_generation": family["quote_generation"],
        "models": {
            mode: {
                "parameters": summary[mode]["parameters"],
                "fit_rmse_bp": summary[mode]["fit_rmse_bp"],
                "heldout_rmse_bp": summary[mode]["heldout_rmse_bp"],
                "objective_cost": summary[mode]["objective_cost"],
                "success_rate": summary[mode]["success_rate"],
                "active_bound_rate": summary[mode]["active_bound_rate"],
                "multistart_maximum_coordinate_distance": summary[mode][
                    "multistart_maximum_coordinate_distance"
                ],
                "singular_values": summary[mode]["singular_values"],
                "coordinate_labels": coordinate_labels,
                "right_singular_vectors_sign_aligned": _right_vector_summary(
                    records,
                    mode,
                    coordinate_labels,
                ),
                "condition": summary[mode]["condition"],
                "weakest_vector_absolute_cosine_to_first": summary[mode][
                    "weakest_vector_absolute_cosine_to_first"
                ],
            }
            for mode in ("frozen", "corrected")
        },
        "paired_comparison": paired,
        "all_calibrations_succeeded": all(
            summary[mode]["success_rate"] == 1.0
            for mode in ("frozen", "corrected")
        ),
    }


def run(input_files: list[Path]) -> dict[str, object]:
    if not input_files:
        raise ValueError("At least one Phase 7 replicate file is required")
    scenarios: dict[str, object] = {}
    for input_file in input_files:
        record = json.loads(input_file.read_text(encoding="utf-8"))
        if record.get("phase") != 7 or record.get("status") != "complete":
            raise ValueError(f"Phase 7 input is not complete: {input_file}")
        scenario = record["scenario"]
        if scenario in scenarios:
            raise ValueError(f"Duplicate scenario {scenario}")
        missing = set(REQUIRED_FAMILIES) - set(record["families"])
        if missing:
            raise ValueError(f"Missing replicate families for {scenario}: {missing}")
        families = {
            name: _family_summary(record["families"][name], required_count)
            for name, required_count in REQUIRED_FAMILIES.items()
        }
        protocol_complete = all(
            family["replicate_count_passed"]
            and family["all_calibrations_succeeded"]
            for family in families.values()
        )
        scenarios[scenario] = {
            "settings": record["settings"],
            "families": families,
            "protocol_complete": protocol_complete,
            "identifiability_classification": _classification(families),
            "evidence": str(input_file),
        }
    return {
        "phase": 7,
        "scope": "calibration uncertainty and paired singular-spectrum audit",
        "scenarios": scenarios,
        "gate_passed_for_included_scenarios": all(
            scenario["protocol_complete"] for scenario in scenarios.values()
        ),
        "interpretation_rule": (
            "Parameter and held-out-error gains are attributed to removal of "
            "approximation-induced compensation unless the prespecified paired "
            "spectrum or weakest-direction criteria show a material change."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_files", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    result = run(arguments.input_files)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(_json_value(result), indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(_json_value(result), indent=2))


if __name__ == "__main__":
    main()
