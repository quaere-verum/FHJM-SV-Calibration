#!/usr/bin/env python3
"""Reconstruct and store quote surfaces in an existing Phase 3 result JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fhjm_state_dependence.calibration.calibration import build_instruments
from fhjm_state_dependence.calibration.fourier import exact_frozen_pde_price_pair
from fhjm_state_dependence.calibration.model import Curve
from fhjm_state_dependence.calibration.quote_oracle import _surface_from_prices
from fhjm_state_dependence.studies.ordinary_calibration import (
    HOLDOUT_MONEYNESS,
    SWAPS,
    TRAIN_MONEYNESS,
    _json_value,
    scenario,
)


def augment(path: Path) -> None:
    result = json.loads(path.read_text(encoding="utf-8"))
    structural, truth = scenario(result["scenario"])
    settings = result["settings"]
    curve = Curve(0.025)
    instruments = build_instruments(
        swaps=SWAPS[:2] if result["quick"] else SWAPS,
        curve=curve,
        structural=structural,
        true_schedule=truth,
        steps_per_year=settings["oracle_steps_per_year"],
        train_paths=256,
        validation_paths=512,
        seed=settings.get("seed", 20260826),
        train_moneyness=TRAIN_MONEYNESS,
        holdout_moneyness=HOLDOUT_MONEYNESS,
    )
    diagnostics = result["quote_oracle"]
    estimator = diagnostics.get("estimator", "direct_single_level")
    if estimator.startswith("exact_frozen_PDE"):
        frozen_train, frozen_holdout = exact_frozen_pde_price_pair(
            instruments=instruments,
            curve=curve,
            structural=structural,
            schedule=truth,
        )
        train_prices = (
            frozen_train
            + np.mean(diagnostics["control_difference_train_price_replicates"], axis=0)
            + np.mean(diagnostics["time_correction_train_price_replicates"], axis=0)
        )
        holdout_prices = (
            frozen_holdout
            + np.mean(diagnostics["control_difference_holdout_price_replicates"], axis=0)
            + np.mean(diagnostics["time_correction_holdout_price_replicates"], axis=0)
        )
    elif "base_train_price_replicates" in diagnostics:
        train_prices = np.mean(diagnostics["base_train_price_replicates"], axis=0)
        holdout_prices = np.mean(diagnostics["base_holdout_price_replicates"], axis=0)
        if "time_correction_train_price_replicates" in diagnostics:
            train_prices += np.mean(
                diagnostics["time_correction_train_price_replicates"],
                axis=0,
            )
            holdout_prices += np.mean(
                diagnostics["time_correction_holdout_price_replicates"],
                axis=0,
            )
    else:
        raise ValueError("The result does not contain reconstructible quote replicates")
    train = _surface_from_prices(instruments, train_prices, "train")
    holdout = _surface_from_prices(instruments, holdout_prices, "holdout")
    result["quote_surfaces"] = {
        "train": {
            "prices": train.prices,
            "normal_vols": train.vols,
            "vegas": train.vegas,
        },
        "holdout": {
            "prices": holdout.prices,
            "normal_vols": holdout.vols,
            "vegas": holdout.vegas,
        },
        "instruments": [
            {
                "name": instrument.swap.name,
                "expiry": instrument.swap.expiry,
                "tenor": instrument.swap.tenor,
                "forward": instrument.forward,
                "train_strikes": instrument.train_strikes,
                "holdout_strikes": instrument.holdout_strikes,
            }
            for instrument in instruments
        ],
    }
    path.write_text(
        json.dumps(_json_value(result), indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    arguments = parser.parse_args()
    augment(arguments.result)


if __name__ == "__main__":
    main()
