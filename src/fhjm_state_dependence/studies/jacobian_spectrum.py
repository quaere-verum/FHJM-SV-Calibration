#!/usr/bin/env python3
"""Compute full weighted calibration spectra and parameter combinations."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from fhjm_state_dependence.calibration.calibration import (
    ParameterCodec,
    _svd,
    build_instruments,
)
from fhjm_state_dependence.calibration.fourier import (
    FourierPanelPricer,
    LogVolatilityPDEPanelPricer,
)
from fhjm_state_dependence.calibration.model import Curve
from fhjm_state_dependence.calibration.scenarios import scenario
from fhjm_state_dependence.studies.ordinary_calibration import (
    HOLDOUT_MONEYNESS,
    SWAPS,
    TRAIN_MONEYNESS,
)
from fhjm_state_dependence.studies.pde_calibration import _saved_surface
from fhjm_state_dependence.studies.pde_pricer_validation import (
    _configuration,
    _json_value,
)


def _calibration_record(calibration: dict[str, object], mode: str):
    if "models" in calibration:
        return calibration["models"][mode]["best"]
    return calibration["best"]


def _coordinate_labels(bucket_count: int) -> list[str]:
    return [
        *[f"log_alpha_{index + 1}" for index in range(bucket_count)],
        *[f"scaled_beta_{index + 1}" for index in range(bucket_count)],
        *[f"log_epsilon_{index + 1}" for index in range(bucket_count)],
    ]


def _natural_direction(
    schedule,
    coordinate_direction: np.ndarray,
    codec: ParameterCodec,
) -> dict[str, np.ndarray]:
    bucket_count = codec.bucket_count
    alpha_direction = schedule.alpha * coordinate_direction[:bucket_count]
    beta_direction = (
        codec.beta_scale * coordinate_direction[bucket_count : 2 * bucket_count]
    )
    epsilon_direction = (
        schedule.epsilon * coordinate_direction[2 * bucket_count :]
    )
    nu = np.sqrt(schedule.beta**2 + schedule.epsilon**2)
    nu_direction = (
        schedule.beta * beta_direction
        + schedule.epsilon * epsilon_direction
    ) / nu
    rho_direction = beta_direction / nu - schedule.beta * nu_direction / nu**2
    return {
        "alpha": alpha_direction,
        "beta": beta_direction,
        "epsilon": epsilon_direction,
        "nu": nu_direction,
        "rho": rho_direction,
    }


def run(
    source: Path,
    calibration_file: Path,
    *,
    backend: str,
    mode: str,
    configuration_name: str,
    difference_step: float,
    seed: int,
) -> dict[str, object]:
    if difference_step <= 0.0:
        raise ValueError("difference_step must be positive")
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
        seed=int(settings.get("seed", seed)),
        train_moneyness=TRAIN_MONEYNESS,
        holdout_moneyness=HOLDOUT_MONEYNESS,
    )
    for instrument, stored in zip(
        instruments,
        saved["quote_surfaces"]["instruments"],
        strict=True,
    ):
        np.testing.assert_allclose(
            instrument.train_strikes,
            stored["train_strikes"],
            rtol=0.0,
            atol=1.0e-15,
        )
        np.testing.assert_allclose(
            instrument.holdout_strikes,
            stored["holdout_strikes"],
            rtol=0.0,
            atol=1.0e-15,
        )
    target = _saved_surface(saved, instruments, "train")
    codec = ParameterCodec(truth.bucket_count, epsilon_upper=0.70)
    record = _calibration_record(calibration, mode)
    coordinates = np.asarray(record["coordinates"], dtype=float)
    schedule = codec.decode(coordinates, truth.knot_times)
    if backend == "e1":
        pricer = FourierPanelPricer(
            instruments,
            curve,
            structural,
            transform_steps_per_year=64,
        )
        numerical_settings: dict[str, object] = {
            "transform_steps_per_year": pricer.transform_steps_per_year,
            "polynomial_degree": pricer.polynomial_degree,
            "fourier_grid": pricer.fourier_grid.__dict__,
        }
    elif backend == "pde":
        pde_settings, fourier_grid = _configuration(configuration_name)
        pricer = LogVolatilityPDEPanelPricer(
            instruments,
            curve,
            structural,
            coefficient_steps_per_year=96,
            pde_settings=pde_settings,
            fourier_grid=fourier_grid,
        )
        numerical_settings = {
            "pde_settings": pde_settings.__dict__,
            "fourier_grid": fourier_grid.__dict__,
        }
    else:
        raise ValueError("backend must be 'e1' or 'pde'")

    started = time.perf_counter()
    columns: list[np.ndarray] = []
    actual_steps: list[float] = []
    for index in range(codec.count):
        upper = coordinates.copy()
        lower = coordinates.copy()
        upper[index] = min(
            upper[index] + difference_step,
            codec.upper[index] - 1.0e-8,
        )
        lower[index] = max(
            lower[index] - difference_step,
            codec.lower[index] + 1.0e-8,
        )
        actual_step = float(upper[index] - lower[index])
        upper_prices = pricer.prices(
            codec.decode(upper, truth.knot_times),
            mode,
            "train",
        )
        lower_prices = pricer.prices(
            codec.decode(lower, truth.knot_times),
            mode,
            "train",
        )
        columns.append(
            (upper_prices - lower_prices)
            / actual_step
            / target.vegas
            / 1.0e-4
        )
        actual_steps.append(actual_step)
        print(
            f"{name} {backend} {mode}: Jacobian column "
            f"{index + 1}/{codec.count}",
            flush=True,
        )
    jacobian = np.column_stack(columns)
    singular_values, condition, rank, right_vectors = _svd(jacobian)
    labels = _coordinate_labels(codec.bucket_count)
    combinations = [
        {
            "singular_value": singular_values[index],
            "coordinate_direction": dict(
                zip(labels, right_vectors[index], strict=True)
            ),
            "natural_parameter_direction": _natural_direction(
                schedule,
                right_vectors[index],
                codec,
            ),
        }
        for index in range(codec.count)
    ]
    return {
        "phase": 7,
        "scenario": name,
        "source": str(source),
        "calibration_file": str(calibration_file),
        "backend": backend,
        "mode": mode,
        "configuration_name": configuration_name if backend == "pde" else None,
        "difference_step_requested": difference_step,
        "difference_steps_actual": actual_steps,
        "coordinate_labels": labels,
        "coordinates": coordinates,
        "weighted_jacobian": jacobian,
        "singular_values": singular_values,
        "right_singular_vectors": right_vectors,
        "condition": condition,
        "rank": rank,
        "singular_combinations_strong_to_weak": combinations,
        "numerical_settings": numerical_settings,
        "elapsed_seconds": time.perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("calibration_file", type=Path)
    parser.add_argument("--backend", choices=("e1", "pde"), required=True)
    parser.add_argument("--mode", choices=("frozen", "corrected"), required=True)
    parser.add_argument("--configuration", default="reference")
    parser.add_argument("--difference-step", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=20260826)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    result = run(
        arguments.source,
        arguments.calibration_file,
        backend=arguments.backend,
        mode=arguments.mode,
        configuration_name=arguments.configuration,
        difference_step=arguments.difference_step,
        seed=arguments.seed,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(_json_value(result), indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            _json_value(
                {
                    "singular_values": result["singular_values"],
                    "condition": result["condition"],
                    "rank": result["rank"],
                    "weakest_combination": result[
                        "singular_combinations_strong_to_weak"
                    ][-1],
                    "elapsed_seconds": result["elapsed_seconds"],
                }
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
