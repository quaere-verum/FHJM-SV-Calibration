#!/usr/bin/env python3
"""Validate the log-volatility PDE panel pricer on saved Phase 3 strikes."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np

from fhjm_state_dependence.calibration.calibration import build_instruments
from fhjm_state_dependence.calibration.fourier import LogVolatilityPDEPanelPricer
from fhjm_state_dependence.calibration.model import (
    Curve,
    implied_bachelier_volatility_vector,
)
from fhjm_state_dependence.calibration.scenarios import scenario
from fhjm_state_dependence.studies.ordinary_calibration import (
    HOLDOUT_MONEYNESS,
    SWAPS,
    TRAIN_MONEYNESS,
)
from fhjm_state_dependence.transform.batched_pde import BatchedPDESettings
from fhjm_state_dependence.transform.fourier import FourierGrid


def _normal_volatilities(instruments, prices: np.ndarray, strike_kind: str) -> np.ndarray:
    output: list[np.ndarray] = []
    offset = 0
    for instrument in instruments:
        strikes = (
            instrument.train_strikes
            if strike_kind == "train"
            else instrument.holdout_strikes
        )
        width = strikes.size
        output.append(
            implied_bachelier_volatility_vector(
                instrument.forward,
                strikes,
                instrument.swap.expiry,
                prices[offset : offset + width],
            )
        )
        offset += width
    return np.concatenate(output)


def _grid(step: float) -> FourierGrid:
    scale = 0.05 / step
    return FourierGrid(
        damping=0.5,
        transformed_step=step,
        negative_nodes=round(70 * scale),
        positive_nodes=round(44 * scale),
    )


def _configuration(
    name: str,
) -> tuple[BatchedPDESettings, FourierGrid]:
    configurations = {
        "quote_control": (
            BatchedPDESettings(-4.5, 2.3, 401, 128, "xy"),
            _grid(0.025),
        ),
        "coarse": (
            BatchedPDESettings(-3.75, 3.35, 241, 64, "xy"),
            _grid(0.05),
        ),
        "calibration": (
            BatchedPDESettings(-3.75, 3.35, 321, 96, "xy"),
            _grid(0.025),
        ),
        "reference": (
            BatchedPDESettings(-3.75, 3.35, 401, 128, "xy"),
            _grid(0.025),
        ),
        "fine_pde": (
            BatchedPDESettings(-3.75, 3.35, 601, 192, "xy"),
            _grid(0.025),
        ),
        "ultra_pde": (
            BatchedPDESettings(-3.75, 3.35, 801, 256, "xy"),
            _grid(0.025),
        ),
        "expanded_domain": (
            BatchedPDESettings(-4.25, 3.85, 457, 128, "xy"),
            _grid(0.025),
        ),
        "fine_fourier": (
            BatchedPDESettings(-3.75, 3.35, 401, 128, "xy"),
            _grid(0.0125),
        ),
        "broad_reference": (
            BatchedPDESettings(
                -4.799577915017648,
                3.921082680581849,
                601,
                192,
                "xy",
            ),
            _grid(0.025),
        ),
        "broad_fine": (
            BatchedPDESettings(
                -4.799577915017648,
                3.921082680581849,
                801,
                256,
                "xy",
            ),
            _grid(0.025),
        ),
    }
    return configurations[name]


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def run(
    source: Path,
    configuration_names: tuple[str, ...],
    existing_validation: dict[str, object] | None = None,
) -> dict[str, object]:
    saved = json.loads(source.read_text(encoding="utf-8"))
    name = saved["scenario"]
    if (
        existing_validation is not None
        and existing_validation["scenario"] != name
    ):
        raise ValueError("Existing validation belongs to a different scenario")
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
    for instrument, record in zip(
        instruments,
        saved["quote_surfaces"]["instruments"],
        strict=True,
    ):
        np.testing.assert_allclose(
            instrument.train_strikes,
            record["train_strikes"],
            rtol=0.0,
            atol=1.0e-15,
        )
        np.testing.assert_allclose(
            instrument.holdout_strikes,
            record["holdout_strikes"],
            rtol=0.0,
            atol=1.0e-15,
        )

    results: dict[str, object] = (
        copy.deepcopy(existing_validation["configurations"])
        if existing_validation is not None
        else {}
    )
    for configuration_name in configuration_names:
        if configuration_name in results:
            print(f"{name} {configuration_name}: reused", flush=True)
            continue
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
        configuration_result: dict[str, object] = {
            "pde_settings": pde_settings.__dict__,
            "fourier_grid": fourier_grid.__dict__,
        }
        for mode in ("frozen", "corrected"):
            configuration_result[mode] = {}
            for strike_kind in ("train", "holdout"):
                prices = pricer.prices(truth, mode, strike_kind)
                configuration_result[mode][strike_kind] = {
                    "prices": prices,
                    "normal_volatilities": _normal_volatilities(
                        instruments,
                        prices,
                        strike_kind,
                    ),
                }
        configuration_result["elapsed_seconds"] = time.perf_counter() - started
        results[configuration_name] = configuration_result
        print(
            f"{name} {configuration_name}: "
            f"{configuration_result['elapsed_seconds']:.1f}s",
            flush=True,
        )

    comparisons: dict[str, object] = {}
    comparison_names = tuple(name for name in results if name != "reference")
    for comparison_name in comparison_names:
        comparisons[f"{comparison_name}_minus_reference"] = {}
        for mode in ("frozen", "corrected"):
            comparisons[f"{comparison_name}_minus_reference"][mode] = {}
            for strike_kind in ("train", "holdout"):
                comparison_vols = np.asarray(
                    results[comparison_name][mode][strike_kind][
                        "normal_volatilities"
                    ]
                )
                reference_vols = np.asarray(
                    results["reference"][mode][strike_kind][
                        "normal_volatilities"
                    ]
                )
                difference_bp = (comparison_vols - reference_vols) / 1.0e-4
                comparisons[f"{comparison_name}_minus_reference"][mode][
                    strike_kind
                ] = {
                    "normal_volatility_difference_bp": difference_bp,
                    "maximum_absolute_normal_volatility_difference_bp": float(
                        np.max(np.abs(difference_bp))
                    ),
                }
    return {
        "scenario": name,
        "source": str(source),
        "configurations": results,
        "comparisons": comparisons,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--configurations",
        nargs="+",
        choices=(
            "quote_control",
            "coarse",
            "calibration",
            "reference",
            "fine_pde",
            "ultra_pde",
            "expanded_domain",
            "fine_fourier",
            "broad_reference",
            "broad_fine",
        ),
        default=("coarse", "reference", "expanded_domain", "fine_fourier"),
    )
    parser.add_argument("--resume-from", type=Path)
    arguments = parser.parse_args()
    configuration_names = tuple(arguments.configurations)
    if "reference" not in configuration_names:
        raise ValueError("The reference configuration must be included")
    existing_validation = (
        json.loads(arguments.resume_from.read_text(encoding="utf-8"))
        if arguments.resume_from is not None
        else None
    )
    result = run(arguments.source, configuration_names, existing_validation)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(_json_value(result), indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(_json_value(result["comparisons"]), indent=2))


if __name__ == "__main__":
    main()
