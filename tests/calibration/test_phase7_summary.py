from __future__ import annotations

import json
from pathlib import Path

import pytest

from fhjm_state_dependence.studies.replicate_summary import run


def _distribution(value: float) -> dict[str, float]:
    return {
        "mean": value,
        "standard_deviation": 0.0,
        "minimum": value,
        "maximum": value,
    }


def _model_summary() -> dict[str, object]:
    return {
        "parameters": {
            "alpha": {
                "mean": [0.01],
                "standard_deviation": [0.0],
                "minimum": [0.01],
                "maximum": [0.01],
                "bias": [0.0],
                "rmse": [0.0],
            },
            "beta": {**_distribution(-0.05), "bias": 0.0, "rmse": 0.0}
        },
        "fit_rmse_bp": _distribution(0.1),
        "heldout_rmse_bp": _distribution(0.2),
        "objective_cost": _distribution(0.01),
        "success_rate": 1.0,
        "active_bound_rate": 0.0,
        "multistart_maximum_coordinate_distance": _distribution(1.0e-8),
        "singular_values": _distribution([3.0, 1.0]),
        "condition": _distribution(3.0),
        "weakest_vector_absolute_cosine_to_first": _distribution(1.0),
    }


def _paired(material_weakest: bool = False) -> dict[str, object]:
    return {
        "material_weakest_singular_value_change": material_weakest,
        "material_condition_change": False,
        "material_weakest_direction_rotation": False,
    }


def _input(status: str = "complete") -> dict[str, object]:
    families = {}
    for name, count in (("qmc", 8), ("market", 20)):
        summary = {
            "frozen": _model_summary(),
            "corrected": _model_summary(),
            "paired_comparison": _paired(name == "qmc"),
        }
        families[name] = {
            "quote_generation": {"kind": name},
            "replicates": [
                {
                    "models": {
                        mode: {
                            "best": {
                                "right_singular_vectors": [
                                    [1.0, 0.0, 0.0],
                                    [0.0, 1.0, 0.0],
                                    [0.0, 0.0, (-1.0) ** index],
                                ]
                            }
                        }
                        for mode in ("frozen", "corrected")
                    }
                }
                for index in range(count)
            ],
            "summary": summary,
        }
    return {
        "phase": 7,
        "status": status,
        "scenario": "paper_moderate",
        "settings": {"qmc_replicates": 8, "market_replicates": 20},
        "families": families,
    }


def test_summary_strips_raw_replicates_and_applies_classification(tmp_path: Path):
    input_file = tmp_path / "replicates.json"
    input_file.write_text(json.dumps(_input()), encoding="utf-8")
    result = run([input_file])
    scenario = result["scenarios"]["paper_moderate"]
    assert result["gate_passed_for_included_scenarios"]
    assert scenario["protocol_complete"]
    assert scenario["identifiability_classification"] == (
        "modest-spectrum-change-without-weak-direction-rotation"
    )
    assert "replicates" not in scenario["families"]["qmc"]
    weak = scenario["families"]["qmc"]["models"]["corrected"][
        "right_singular_vectors_sign_aligned"
    ]["weakest_coordinate_direction_mean"]
    assert weak == {"log_alpha_1": 0.0, "scaled_beta_1": 0.0, "log_epsilon_1": 1.0}


def test_incomplete_input_is_rejected(tmp_path: Path):
    input_file = tmp_path / "replicates.json"
    input_file.write_text(json.dumps(_input("in_progress")), encoding="utf-8")
    with pytest.raises(ValueError, match="not complete"):
        run([input_file])
