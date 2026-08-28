#!/usr/bin/env python3
"""Calibrate the validated log-volatility PDE first-variation pricer."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from fhjm_state_dependence.calibration.calibration import (
    VEGA_FLOOR_FRACTION,
    ParameterCodec,
    Surface,
    build_instruments,
    natural,
)
from fhjm_state_dependence.calibration.fourier import (
    LogVolatilityPDEPanelPricer,
    calibrate_fourier,
)
from fhjm_state_dependence.calibration.model import (
    Curve,
    bachelier_vega,
    implied_bachelier_volatility_vector,
)
from fhjm_state_dependence.calibration.scenarios import scenario
from fhjm_state_dependence.studies.ordinary_calibration import (
    HOLDOUT_MONEYNESS,
    SWAPS,
    TRAIN_MONEYNESS,
)
from fhjm_state_dependence.studies.pde_pricer_validation import (
    _configuration,
    _json_value,
)


def _slices(instruments, strike_kind: str) -> tuple[slice, ...]:
    output: list[slice] = []
    offset = 0
    for instrument in instruments:
        width = (
            instrument.train_strikes.size
            if strike_kind == "train"
            else instrument.holdout_strikes.size
        )
        output.append(slice(offset, offset + width))
        offset += width
    return tuple(output)


def _saved_surface(saved, instruments, strike_kind: str) -> Surface:
    record = saved["quote_surfaces"][strike_kind]
    return Surface(
        prices=np.asarray(record["prices"], dtype=float),
        vols=np.asarray(record["normal_vols"], dtype=float),
        vegas=np.asarray(record["vegas"], dtype=float),
        slices=_slices(instruments, strike_kind),
        strike_kind=strike_kind,
    )


def _surface_from_prices(instruments, prices: np.ndarray, strike_kind: str) -> Surface:
    vols: list[np.ndarray] = []
    vegas: list[np.ndarray] = []
    slices = _slices(instruments, strike_kind)
    for instrument, price_slice in zip(instruments, slices, strict=True):
        strikes = (
            instrument.train_strikes
            if strike_kind == "train"
            else instrument.holdout_strikes
        )
        volatility = implied_bachelier_volatility_vector(
            instrument.forward,
            strikes,
            instrument.swap.expiry,
            prices[price_slice],
        )
        vega = bachelier_vega(
            instrument.forward,
            strikes,
            instrument.swap.expiry,
            np.maximum(volatility, 1.0e-8),
        )
        atm = int(np.argmin(np.abs(strikes - instrument.forward)))
        vols.append(volatility)
        vegas.append(np.maximum(vega, VEGA_FLOOR_FRACTION * vega[atm]))
    return Surface(
        prices=prices,
        vols=np.concatenate(vols),
        vegas=np.concatenate(vegas),
        slices=slices,
        strike_kind=strike_kind,
    )


def _error(model: Surface, target: Surface) -> dict[str, float]:
    normal_volatility_error_bp = (model.vols - target.vols) / 1.0e-4
    return {
        "normal_vol_rmse_bp": float(
            np.sqrt(np.mean(normal_volatility_error_bp**2))
        ),
        "normal_vol_mae_bp": float(np.mean(np.abs(normal_volatility_error_bp))),
        "normal_vol_max_bp": float(np.max(np.abs(normal_volatility_error_bp))),
        "price_rmse": float(np.sqrt(np.mean((model.prices - target.prices) ** 2))),
    }


def _record(result, truth) -> dict[str, object]:
    fitted = natural(result.schedule)
    true = natural(truth)
    return {
        "success": result.success,
        "cost": result.cost,
        "fit_rmse_bp": result.fit_rmse_bp,
        "max_error_bp": result.max_error_bp,
        "elapsed_seconds": result.elapsed,
        "evaluations": result.evaluations,
        "condition": result.condition,
        "rank": result.rank,
        "active_bounds": result.active_bounds,
        "coordinates": result.coordinates,
        "singular_values": result.singular_values,
        "right_singular_vectors": result.right_singular_vectors,
        "parameters": fitted,
        "parameter_bias": {key: fitted[key] - true[key] for key in true},
    }


def _starts(
    codec: ParameterCodec,
    center: np.ndarray,
    count: int,
    seed: int,
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    starts = [center.copy()]
    width = np.concatenate(
        [
            np.full(codec.bucket_count, 0.15),
            np.full(codec.bucket_count, 0.25),
            np.full(codec.bucket_count, 0.20),
        ]
    )
    while len(starts) < count:
        starts.append(
            np.clip(
                center + rng.normal(0.0, width),
                codec.lower + 1.0e-5,
                codec.upper - 1.0e-5,
            )
        )
    return starts


def run(
    source: Path,
    *,
    configuration_name: str,
    starts: int,
    max_nfev: int,
    start_coordinates: np.ndarray | None = None,
) -> dict[str, object]:
    saved = json.loads(source.read_text(encoding="utf-8"))
    name = saved["scenario"]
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
    pde_settings, fourier_grid = _configuration(configuration_name)
    pricer = LogVolatilityPDEPanelPricer(
        instruments,
        curve,
        structural,
        coefficient_steps_per_year=96,
        pde_settings=pde_settings,
        fourier_grid=fourier_grid,
    )
    codec = ParameterCodec(truth.bucket_count, epsilon_upper=0.70)
    center = (
        codec.encode(truth)
        if start_coordinates is None
        else np.asarray(start_coordinates, dtype=float)
    )
    if center.shape != (codec.count,):
        raise ValueError("Start coordinates do not match the parameter codec")
    common_starts = _starts(codec, center, starts, settings["seed"] + 700_000)
    records = []
    for index, start in enumerate(common_starts):
        result = calibrate_fourier(
            pricer=pricer,
            target=target,
            codec=codec,
            knots=truth.knot_times,
            mode="corrected",
            start=start,
            max_nfev=max_nfev,
        )
        records.append(result)
        print(
            f"{name} {configuration_name}: start {index + 1}/{starts}, "
            f"rmse={result.fit_rmse_bp:.6f} bp, success={result.success}",
            flush=True,
        )
    best = min(records, key=lambda item: item.cost)
    train_model = _surface_from_prices(
        instruments,
        pricer.prices(best.schedule, "corrected", "train"),
        "train",
    )
    holdout_model = _surface_from_prices(
        instruments,
        pricer.prices(best.schedule, "corrected", "holdout"),
        "holdout",
    )
    truth_train_model = _surface_from_prices(
        instruments,
        pricer.prices(truth, "corrected", "train"),
        "train",
    )
    truth_holdout_model = _surface_from_prices(
        instruments,
        pricer.prices(truth, "corrected", "holdout"),
        "holdout",
    )
    return {
        "scenario": name,
        "source": str(source),
        "configuration_name": configuration_name,
        "pde_settings": pde_settings.__dict__,
        "fourier_grid": fourier_grid.__dict__,
        "truth": natural(truth),
        "starting_center_coordinates": center,
        "multistart": [_record(record, truth) for record in records],
        "best": _record(best, truth),
        "in_sample": _error(train_model, target),
        "held_out": _error(holdout_model, holdout),
        "truth_in_sample": _error(truth_train_model, target),
        "truth_held_out": _error(truth_holdout_model, holdout),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--configuration",
        choices=(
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
        default="calibration",
    )
    parser.add_argument("--starts", type=int, default=2)
    parser.add_argument("--max-nfev", type=int, default=26)
    parser.add_argument("--start-result", type=Path)
    arguments = parser.parse_args()
    start_coordinates = None
    if arguments.start_result is not None:
        start_result = json.loads(
            arguments.start_result.read_text(encoding="utf-8")
        )
        start_coordinates = np.asarray(
            start_result["best"]["coordinates"],
            dtype=float,
        )
    started = time.perf_counter()
    result = run(
        arguments.source,
        configuration_name=arguments.configuration,
        starts=arguments.starts,
        max_nfev=arguments.max_nfev,
        start_coordinates=start_coordinates,
    )
    result["elapsed_seconds"] = time.perf_counter() - started
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(_json_value(result), indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "best": _json_value(result["best"]),
                "in_sample": result["in_sample"],
                "held_out": result["held_out"],
                "elapsed_seconds": result["elapsed_seconds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
