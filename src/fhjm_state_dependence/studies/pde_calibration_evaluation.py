#!/usr/bin/env python3
"""Re-evaluate a saved PDE calibration on an independent refinement grid."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from fhjm_state_dependence.calibration.calibration import (
    ParameterCodec,
    build_instruments,
    natural,
)
from fhjm_state_dependence.calibration.fourier import LogVolatilityPDEPanelPricer
from fhjm_state_dependence.calibration.model import Curve
from fhjm_state_dependence.calibration.scenarios import scenario
from fhjm_state_dependence.studies.ordinary_calibration import (
    HOLDOUT_MONEYNESS,
    SWAPS,
    TRAIN_MONEYNESS,
)
from fhjm_state_dependence.studies.pde_calibration import (
    _error,
    _saved_surface,
    _surface_from_prices,
)
from fhjm_state_dependence.studies.pde_pricer_validation import (
    _configuration,
    _json_value,
)


def run(
    source: Path,
    calibration_file: Path,
    *,
    configuration_name: str,
) -> dict[str, object]:
    saved = json.loads(source.read_text(encoding="utf-8"))
    calibration = json.loads(calibration_file.read_text(encoding="utf-8"))
    name = saved["scenario"]
    if calibration["scenario"] != name:
        raise ValueError("Quote source and calibration scenarios do not match")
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
    target = _saved_surface(saved, instruments, "train")
    holdout = _saved_surface(saved, instruments, "holdout")
    codec = ParameterCodec(truth.bucket_count, epsilon_upper=0.70)
    schedule = codec.decode(
        np.asarray(calibration["best"]["coordinates"], dtype=float),
        truth.knot_times,
    )
    pde_settings, fourier_grid = _configuration(configuration_name)
    pricer = LogVolatilityPDEPanelPricer(
        instruments,
        curve,
        structural,
        coefficient_steps_per_year=96,
        pde_settings=pde_settings,
        fourier_grid=fourier_grid,
    )
    started = time.perf_counter()
    train_model = _surface_from_prices(
        instruments,
        pricer.prices(schedule, "corrected", "train"),
        "train",
    )
    holdout_model = _surface_from_prices(
        instruments,
        pricer.prices(schedule, "corrected", "holdout"),
        "holdout",
    )
    return {
        "scenario": name,
        "source": str(source),
        "calibration_file": str(calibration_file),
        "calibration_configuration": calibration["configuration_name"],
        "evaluation_configuration": configuration_name,
        "pde_settings": pde_settings.__dict__,
        "fourier_grid": fourier_grid.__dict__,
        "parameters": natural(schedule),
        "in_sample": _error(train_model, target),
        "held_out": _error(holdout_model, holdout),
        "elapsed_seconds": time.perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("calibration_file", type=Path)
    parser.add_argument("--configuration", default="ultra_pde")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    result = run(
        arguments.source,
        arguments.calibration_file,
        configuration_name=arguments.configuration,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(_json_value(result), indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(_json_value(result), indent=2))


if __name__ == "__main__":
    main()
