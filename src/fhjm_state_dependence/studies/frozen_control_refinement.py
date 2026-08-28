#!/usr/bin/env python3
"""Replace a Phase 3 deterministic frozen control without rerunning Monte Carlo."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from fhjm_state_dependence.calibration.calibration import build_instruments
from fhjm_state_dependence.calibration.fourier import exact_frozen_pde_price_pair
from fhjm_state_dependence.calibration.model import Curve
from fhjm_state_dependence.calibration.scenarios import scenario
from fhjm_state_dependence.studies.ordinary_calibration import (
    HOLDOUT_MONEYNESS,
    SWAPS,
    TRAIN_MONEYNESS,
)
from fhjm_state_dependence.studies.pde_calibration import _surface_from_prices
from fhjm_state_dependence.studies.pde_pricer_validation import _json_value
from fhjm_state_dependence.transform.batched_pde import BatchedPDESettings
from fhjm_state_dependence.transform.fourier import FourierGrid

ORIGINAL_CONTROL_PDE_SETTINGS = BatchedPDESettings(-4.5, 2.3, 401, 128)
ORIGINAL_CONTROL_FOURIER_GRID = FourierGrid(
    transformed_step=0.025,
    negative_nodes=140,
    positive_nodes=88,
)


def run(
    source: Path,
    validation_file: Path,
    *,
    replacement_configuration: str,
) -> dict[str, object]:
    saved = json.loads(source.read_text(encoding="utf-8"))
    validation = json.loads(validation_file.read_text(encoding="utf-8"))
    name = saved["scenario"]
    if validation["scenario"] != name:
        raise ValueError("Source and validation scenarios do not match")
    replacement = validation["configurations"][replacement_configuration]
    structural, truth = scenario(name)
    curve = Curve(0.025)
    settings = saved["settings"]
    instruments = build_instruments(
        swaps=SWAPS,
        curve=curve,
        structural=structural,
        true_schedule=truth,
        steps_per_year=settings["oracle_steps_per_year"],
        train_paths=256,
        validation_paths=512,
        seed=settings["seed"],
        train_moneyness=TRAIN_MONEYNESS,
        holdout_moneyness=HOLDOUT_MONEYNESS,
    )
    original_train, original_holdout = exact_frozen_pde_price_pair(
        instruments=instruments,
        curve=curve,
        structural=structural,
        schedule=truth,
        coefficient_steps_per_year=96,
        pde_settings=ORIGINAL_CONTROL_PDE_SETTINGS,
        fourier_grid=ORIGINAL_CONTROL_FOURIER_GRID,
    )
    adjusted = copy.deepcopy(saved)
    shifts: dict[str, object] = {}
    for strike_kind, original_control in (
        ("train", original_train),
        ("holdout", original_holdout),
    ):
        replacement_control = np.asarray(
            replacement["frozen"][strike_kind]["prices"],
            dtype=float,
        )
        control_shift = replacement_control - original_control
        original_target = np.asarray(
            saved["quote_surfaces"][strike_kind]["prices"],
            dtype=float,
        )
        adjusted_prices = original_target + control_shift
        adjusted_surface = _surface_from_prices(
            instruments,
            adjusted_prices,
            strike_kind,
        )
        original_target_vols = np.asarray(
            saved["quote_surfaces"][strike_kind]["normal_vols"],
            dtype=float,
        )
        target_shift_bp = (adjusted_surface.vols - original_target_vols) / 1.0e-4
        adjusted["quote_surfaces"][strike_kind] = {
            "prices": adjusted_surface.prices,
            "normal_vols": adjusted_surface.vols,
            "vegas": adjusted_surface.vegas,
        }
        shifts[strike_kind] = {
            "original_control_prices": original_control,
            "replacement_control_prices": replacement_control,
            "control_price_shift": control_shift,
            "target_normal_volatility_shift_bp": target_shift_bp,
            "maximum_absolute_target_normal_volatility_shift_bp": float(
                np.max(np.abs(target_shift_bp))
            ),
        }
    replacement_record = {
        "reason": (
            "Replace the deterministic frozen-PDE control by the converged "
            "state-stress reference; Monte Carlo differences, Richardson "
            "corrections, and their uncertainty estimates are unchanged."
        ),
        "source": str(source),
        "validation_file": str(validation_file),
        "replacement_configuration": replacement_configuration,
        "original_pde_settings": ORIGINAL_CONTROL_PDE_SETTINGS.__dict__,
        "original_fourier_grid": ORIGINAL_CONTROL_FOURIER_GRID.__dict__,
        "replacement_pde_settings": replacement["pde_settings"],
        "replacement_fourier_grid": replacement["fourier_grid"],
        "shifts": shifts,
    }
    adjusted["quote_oracle"]["frozen_control_replacement"] = replacement_record
    adjusted["quote_oracle"]["estimator"] = (
        "converged_frozen_PDE_plus_common_path_nonlinear_minus_frozen_"
        "plus_Richardson_time_correction"
    )
    adjusted["derived_from"] = str(source)
    return adjusted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("validation_file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replacement-configuration", default="reference")
    arguments = parser.parse_args()
    result = run(
        arguments.source,
        arguments.validation_file,
        replacement_configuration=arguments.replacement_configuration,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(_json_value(result), indent=2) + "\n",
        encoding="utf-8",
    )
    replacement = result["quote_oracle"]["frozen_control_replacement"]
    print(
        json.dumps(
            {
                strike_kind: values[
                    "maximum_absolute_target_normal_volatility_shift_bp"
                ]
                for strike_kind, values in replacement["shifts"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
