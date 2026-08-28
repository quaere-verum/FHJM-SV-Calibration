#!/usr/bin/env python3
"""Run resumable QMC and market-like calibration replicate families."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from fhjm_state_dependence.calibration.calibration import (
    VEGA_FLOOR_FRACTION,
    ParameterCodec,
    Surface,
    build_instruments,
)
from fhjm_state_dependence.calibration.fourier import (
    FourierPanelPricer,
    calibrate_fourier,
)
from fhjm_state_dependence.calibration.model import (
    Curve,
    bachelier_call_price,
    bachelier_vega,
)
from fhjm_state_dependence.calibration.scenarios import scenario
from fhjm_state_dependence.studies.ordinary_calibration import (
    HOLDOUT_MONEYNESS,
    SWAPS,
    TRAIN_MONEYNESS,
    _error,
    _record,
    _starts,
    _surface_from_prices,
)
from fhjm_state_dependence.studies.pde_calibration import _saved_surface
from fhjm_state_dependence.studies.pde_pricer_validation import _json_value

Checkpoint = Callable[[list[dict[str, object]]], None]


def _group_replicates(array: np.ndarray, count: int) -> np.ndarray:
    array = np.asarray(array, dtype=float)
    available = array.shape[0]
    if count < 2 or count > available or available % count:
        raise ValueError(
            "Requested QMC replicate count must divide the available count "
            f"({count} requested, {available} available)"
        )
    group_size = available // count
    return np.mean(array.reshape(count, group_size, *array.shape[1:]), axis=1)


def _instruments_and_surfaces(saved: dict[str, object], seed: int):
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
        seed=int(settings.get("seed", seed)),
        train_moneyness=TRAIN_MONEYNESS,
        holdout_moneyness=HOLDOUT_MONEYNESS,
    )
    stored_instruments = saved["quote_surfaces"]["instruments"]
    if len(stored_instruments) != len(instruments):
        raise ValueError("Stored and reconstructed instrument counts differ")
    for instrument, stored in zip(instruments, stored_instruments, strict=True):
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
    return (
        instruments,
        curve,
        structural,
        truth,
        _saved_surface(saved, instruments, "train"),
        _saved_surface(saved, instruments, "holdout"),
    )


def qmc_quote_replicates(
    saved: dict[str, object],
    instruments,
    count: int,
) -> tuple[list[tuple[Surface, Surface]], dict[str, object]]:
    oracle = saved["quote_oracle"]
    keys = {
        "train_base": "control_difference_train_price_replicates",
        "holdout_base": "control_difference_holdout_price_replicates",
        "train_time": "time_correction_train_price_replicates",
        "holdout_time": "time_correction_holdout_price_replicates",
    }
    arrays = {name: np.asarray(oracle[key], dtype=float) for name, key in keys.items()}
    available_counts = {array.shape[0] for array in arrays.values()}
    if len(available_counts) != 1:
        raise ValueError("Stored QMC replicate arrays have unequal counts")
    available = available_counts.pop()
    grouped = {name: _group_replicates(array, count) for name, array in arrays.items()}
    accepted_train = _saved_surface(saved, instruments, "train")
    accepted_holdout = _saved_surface(saved, instruments, "holdout")
    control_train = (
        accepted_train.prices
        - np.mean(arrays["train_base"], axis=0)
        - np.mean(arrays["train_time"], axis=0)
    )
    control_holdout = (
        accepted_holdout.prices
        - np.mean(arrays["holdout_base"], axis=0)
        - np.mean(arrays["holdout_time"], axis=0)
    )
    surfaces = []
    for index in range(count):
        train_prices = (
            control_train
            + grouped["train_base"][index]
            + grouped["train_time"][index]
        )
        holdout_prices = (
            control_holdout
            + grouped["holdout_base"][index]
            + grouped["holdout_time"][index]
        )
        surfaces.append(
            (
                _surface_from_prices(instruments, train_prices, "train"),
                _surface_from_prices(instruments, holdout_prices, "holdout"),
            )
        )
    train_vols = np.asarray([item[0].vols for item in surfaces])
    holdout_vols = np.asarray([item[1].vols for item in surfaces])
    return surfaces, {
        "kind": "independent_randomized_QMC_quote_generation",
        "replicates_used": count,
        "replicates_available": available,
        "source_scrambles_per_replicate": available // count,
        "construction": (
            "exact frozen PDE control plus one independent nonlinear-minus-frozen "
            "scramble-group mean and one independent Richardson time-correction "
            "scramble-group mean; disjoint equal-sized groups use every retained "
            "source scramble"
        ),
        "maximum_absolute_ensemble_mean_train_difference_from_accepted_bp": float(
            np.max(np.abs(np.mean(train_vols, axis=0) - accepted_train.vols))
            / 1.0e-4
        ),
        "maximum_absolute_ensemble_mean_holdout_difference_from_accepted_bp": float(
            np.max(np.abs(np.mean(holdout_vols, axis=0) - accepted_holdout.vols))
            / 1.0e-4
        ),
        "maximum_train_quote_standard_deviation_bp": float(
            np.max(np.std(train_vols, axis=0, ddof=1)) / 1.0e-4
        ),
        "maximum_holdout_quote_standard_deviation_bp": float(
            np.max(np.std(holdout_vols, axis=0, ddof=1)) / 1.0e-4
        ),
    }


def _surface_from_normal_volatilities(
    instruments,
    normal_volatilities: np.ndarray,
    strike_kind: str,
) -> Surface:
    prices: list[np.ndarray] = []
    vegas: list[np.ndarray] = []
    slices: list[slice] = []
    offset = 0
    for instrument in instruments:
        strikes = (
            instrument.train_strikes
            if strike_kind == "train"
            else instrument.holdout_strikes
        )
        width = strikes.size
        vols = normal_volatilities[offset : offset + width]
        prices.append(
            bachelier_call_price(
                instrument.forward,
                strikes,
                instrument.swap.expiry,
                vols,
            )
        )
        block_vegas = bachelier_vega(
            instrument.forward,
            strikes,
            instrument.swap.expiry,
            vols,
        )
        atm = int(np.argmin(np.abs(strikes - instrument.forward)))
        vegas.append(
            np.maximum(block_vegas, VEGA_FLOOR_FRACTION * block_vegas[atm])
        )
        slices.append(slice(offset, offset + width))
        offset += width
    return Surface(
        prices=np.concatenate(prices),
        vols=np.asarray(normal_volatilities, dtype=float),
        vegas=np.concatenate(vegas),
        slices=tuple(slices),
        strike_kind=strike_kind,
    )


def _market_factor_loadings(
    instruments,
    moneyness: np.ndarray,
    *,
    idiosyncratic_offset: int,
    total_quote_count: int,
) -> np.ndarray:
    instrument_count = len(instruments)
    common_count = 3 + 2 * instrument_count
    row_count = instrument_count * moneyness.size
    loadings = np.zeros((row_count, common_count + total_quote_count))
    row = 0
    for instrument_index in range(instrument_count):
        for value in moneyness:
            standardized = value / 1.25
            loadings[row, 0] = 0.35
            loadings[row, 1 + instrument_index] = 0.55
            loadings[row, 1 + instrument_count] = 0.30 * standardized
            loadings[row, 2 + instrument_count + instrument_index] = 0.35 * standardized
            loadings[row, 2 + 2 * instrument_count] = 0.20 * (standardized**2 - 0.5)
            loadings[row, common_count + idiosyncratic_offset + row] = 0.55
            loadings[row] /= np.linalg.norm(loadings[row])
            row += 1
    return loadings


def market_like_quote_replicates(
    train: Surface,
    holdout: Surface,
    instruments,
    *,
    count: int,
    marginal_scale_bp: float,
    seed: int,
) -> tuple[list[tuple[Surface, Surface]], dict[str, object]]:
    if count < 2 or count % 2:
        raise ValueError("Market-like replicate count must be positive and even")
    if marginal_scale_bp <= 0.0:
        raise ValueError("Market-like marginal scale must be positive")
    train_count = train.vols.size
    holdout_count = holdout.vols.size
    total_count = train_count + holdout_count
    train_loadings = _market_factor_loadings(
        instruments,
        TRAIN_MONEYNESS,
        idiosyncratic_offset=0,
        total_quote_count=total_count,
    )
    holdout_loadings = _market_factor_loadings(
        instruments,
        HOLDOUT_MONEYNESS,
        idiosyncratic_offset=train_count,
        total_quote_count=total_count,
    )
    rng = np.random.default_rng(seed)
    independent = rng.standard_normal((count // 2, train_loadings.shape[1]))
    factors = np.concatenate((independent, -independent), axis=0)
    train_changes_bp = marginal_scale_bp * (factors @ train_loadings.T)
    holdout_changes_bp = marginal_scale_bp * (factors @ holdout_loadings.T)
    surfaces = []
    for train_change, holdout_change in zip(
        train_changes_bp,
        holdout_changes_bp,
        strict=True,
    ):
        train_vols = train.vols + train_change * 1.0e-4
        holdout_vols = holdout.vols + holdout_change * 1.0e-4
        if np.min(train_vols) <= 0.0 or np.min(holdout_vols) <= 0.0:
            raise ValueError("Market perturbation produced a nonpositive volatility")
        surfaces.append(
            (
                _surface_from_normal_volatilities(
                    instruments,
                    train_vols,
                    "train",
                ),
                _surface_from_normal_volatilities(
                    instruments,
                    holdout_vols,
                    "holdout",
                ),
            )
        )
    return surfaces, {
        "kind": "correlated_market_like_normal_volatility_perturbation",
        "replicates_used": count,
        "requested_marginal_standard_deviation_bp": marginal_scale_bp,
        "construction": (
            "antithetic Gaussian level, expiry-level, skew, expiry-skew, "
            "curvature, and idiosyncratic factors; every quote loading row is "
            "normalized to the requested marginal scale"
        ),
        "maximum_absolute_ensemble_mean_train_shift_bp": float(
            np.max(np.abs(np.mean(train_changes_bp, axis=0)))
        ),
        "maximum_absolute_ensemble_mean_holdout_shift_bp": float(
            np.max(np.abs(np.mean(holdout_changes_bp, axis=0)))
        ),
        "maximum_empirical_train_standard_deviation_bp": float(
            np.max(np.std(train_changes_bp, axis=0, ddof=1))
        ),
        "maximum_empirical_holdout_standard_deviation_bp": float(
            np.max(np.std(holdout_changes_bp, axis=0, ddof=1))
        ),
    }


def _multistart_dispersion(records: list[object]) -> float:
    coordinates = np.asarray([record.coordinates for record in records])
    differences = coordinates[:, None, :] - coordinates[None, :, :]
    return float(np.max(np.linalg.norm(differences, axis=2)))


def calibrate_replicates(
    quote_replicates: list[tuple[Surface, Surface]],
    *,
    family_name: str,
    pricer: FourierPanelPricer,
    codec: ParameterCodec,
    truth,
    starts: list[np.ndarray],
    max_nfev: int,
    existing: list[dict[str, object]],
    checkpoint: Checkpoint,
) -> list[dict[str, object]]:
    records = list(existing)
    if len(records) > len(quote_replicates):
        raise ValueError("Checkpoint has more records than requested replicates")
    for replicate_index in range(len(records), len(quote_replicates)):
        target, holdout = quote_replicates[replicate_index]
        replicate: dict[str, object] = {"replicate": replicate_index + 1, "models": {}}
        for mode in ("frozen", "corrected"):
            fitted = []
            for start_index, start in enumerate(starts):
                result = calibrate_fourier(
                    pricer=pricer,
                    target=target,
                    codec=codec,
                    knots=truth.knot_times,
                    mode=mode,
                    start=start,
                    max_nfev=max_nfev,
                )
                fitted.append(result)
                print(
                    f"{family_name} replicate {replicate_index + 1}/"
                    f"{len(quote_replicates)} {mode} start {start_index + 1}/"
                    f"{len(starts)}: rmse={result.fit_rmse_bp:.5f} bp "
                    f"success={result.success}",
                    flush=True,
                )
            best = min(fitted, key=lambda item: item.cost)
            train_model = _surface_from_prices(
                pricer.instruments,
                pricer.prices(best.schedule, mode, "train"),
                "train",
            )
            holdout_model = _surface_from_prices(
                pricer.instruments,
                pricer.prices(best.schedule, mode, "holdout"),
                "holdout",
            )
            replicate["models"][mode] = {
                "multistart": [_record(item, truth) for item in fitted],
                "multistart_maximum_coordinate_distance": _multistart_dispersion(
                    fitted
                ),
                "best": _record(best, truth),
                "in_sample": _error(train_model, target),
                "held_out": _error(holdout_model, holdout),
            }
        records.append(replicate)
        checkpoint(records)
    return records


def _distribution(values: np.ndarray) -> dict[str, object]:
    sample_count = values.shape[0]
    return {
        "mean": np.mean(values, axis=0),
        "standard_deviation": np.std(
            values,
            axis=0,
            ddof=1 if sample_count > 1 else 0,
        ),
        "minimum": np.min(values, axis=0),
        "maximum": np.max(values, axis=0),
    }


def _paired_bootstrap_summary(
    values: np.ndarray,
    *,
    seed: int,
    resamples: int = 20_000,
) -> dict[str, object]:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(resamples, values.size))
    medians = np.median(values[indices], axis=1)
    return {
        **_distribution(values),
        "median": float(np.median(values)),
        "paired_bootstrap_median_95_interval": np.quantile(
            medians,
            [0.025, 0.975],
        ),
    }


def summarize_replicates(
    records: list[dict[str, object]],
    truth,
) -> dict[str, object]:
    natural_truth = {
        "alpha": truth.alpha,
        "beta": truth.beta,
        "epsilon": truth.epsilon,
        "nu": np.sqrt(truth.beta**2 + truth.epsilon**2),
        "rho": truth.beta / np.sqrt(truth.beta**2 + truth.epsilon**2),
    }
    summary: dict[str, object] = {}
    for mode in ("frozen", "corrected"):
        models = [record["models"][mode] for record in records]
        parameter_summary = {}
        for parameter, truth_value in natural_truth.items():
            values = np.asarray(
                [model["best"]["parameters"][parameter] for model in models],
                dtype=float,
            )
            errors = values - truth_value
            parameter_summary[parameter] = {
                **_distribution(values),
                "bias": np.mean(errors, axis=0),
                "rmse": np.sqrt(np.mean(errors**2, axis=0)),
            }
        singular_values = np.asarray(
            [model["best"]["singular_values"] for model in models],
            dtype=float,
        )
        weakest_vectors = np.asarray(
            [model["best"]["right_singular_vectors"][-1] for model in models],
            dtype=float,
        )
        reference = weakest_vectors[0]
        weakest_cosines = np.abs(weakest_vectors @ reference)
        summary[mode] = {
            "parameters": parameter_summary,
            "fit_rmse_bp": _distribution(
                np.asarray(
                    [model["in_sample"]["normal_vol_rmse_bp"] for model in models]
                )
            ),
            "heldout_rmse_bp": _distribution(
                np.asarray(
                    [model["held_out"]["normal_vol_rmse_bp"] for model in models]
                )
            ),
            "objective_cost": _distribution(
                np.asarray([model["best"]["cost"] for model in models])
            ),
            "success_rate": float(
                np.mean([model["best"]["success"] for model in models])
            ),
            "active_bound_rate": float(
                np.mean([model["best"]["active_bounds"] > 0 for model in models])
            ),
            "multistart_maximum_coordinate_distance": _distribution(
                np.asarray(
                    [
                        model["multistart_maximum_coordinate_distance"]
                        for model in models
                    ]
                )
            ),
            "singular_values": _distribution(singular_values),
            "condition": _distribution(
                np.asarray([model["best"]["condition"] for model in models])
            ),
            "weakest_vector_absolute_cosine_to_first": _distribution(weakest_cosines),
        }
    frozen_models = [record["models"]["frozen"] for record in records]
    corrected_models = [record["models"]["corrected"] for record in records]
    paired_models = list(zip(frozen_models, corrected_models, strict=True))
    weakest_ratios = np.asarray(
        [
            corrected["best"]["singular_values"][-1]
            / frozen["best"]["singular_values"][-1]
            for frozen, corrected in paired_models
        ]
    )
    condition_ratios = np.asarray(
        [
            corrected["best"]["condition"] / frozen["best"]["condition"]
            for frozen, corrected in paired_models
        ]
    )
    weakest_cosines = np.asarray(
        [
            abs(
                np.dot(
                    frozen["best"]["right_singular_vectors"][-1],
                    corrected["best"]["right_singular_vectors"][-1],
                )
            )
            for frozen, corrected in paired_models
        ]
    )
    weakest_summary = _paired_bootstrap_summary(weakest_ratios, seed=20260826)
    condition_summary = _paired_bootstrap_summary(condition_ratios, seed=20260827)
    cosine_summary = _paired_bootstrap_summary(weakest_cosines, seed=20260828)
    weakest_interval = weakest_summary["paired_bootstrap_median_95_interval"]
    condition_interval = condition_summary["paired_bootstrap_median_95_interval"]
    weakest_material = (
        weakest_summary["median"] <= 0.8 or weakest_summary["median"] >= 1.2
    ) and (weakest_interval[1] < 1.0 or weakest_interval[0] > 1.0)
    condition_material = (
        condition_summary["median"] <= 0.8 or condition_summary["median"] >= 1.2
    ) and (condition_interval[1] < 1.0 or condition_interval[0] > 1.0)
    summary["paired_comparison"] = {
        "corrected_to_frozen_weakest_singular_value_ratio": weakest_summary,
        "corrected_to_frozen_condition_ratio": condition_summary,
        "absolute_weakest_vector_cosine": cosine_summary,
        "criteria": {
            "ratio_materiality_threshold": 0.20,
            "ratio_interval_must_exclude_one": True,
            "weakest_vector_rotation_cosine_threshold": 0.95,
        },
        "material_weakest_singular_value_change": bool(weakest_material),
        "material_condition_change": bool(condition_material),
        "material_weakest_direction_rotation": bool(cosine_summary["median"] < 0.95),
        "in_sample_corrected_minus_frozen_rmse_bp": _paired_bootstrap_summary(
            np.asarray(
                [
                    corrected["in_sample"]["normal_vol_rmse_bp"]
                    - frozen["in_sample"]["normal_vol_rmse_bp"]
                    for frozen, corrected in paired_models
                ]
            ),
            seed=20260829,
        ),
        "heldout_corrected_minus_frozen_rmse_bp": _paired_bootstrap_summary(
            np.asarray(
                [
                    corrected["held_out"]["normal_vol_rmse_bp"]
                    - frozen["held_out"]["normal_vol_rmse_bp"]
                    for frozen, corrected in paired_models
                ]
            ),
            seed=20260830,
        ),
    }
    return summary


def _write_checkpoint(path: Path, result: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_value(result), indent=2) + "\n",
        encoding="utf-8",
    )


def run(arguments: argparse.Namespace) -> dict[str, object]:
    saved = json.loads(arguments.source.read_text(encoding="utf-8"))
    (
        instruments,
        curve,
        structural,
        truth,
        accepted_train,
        accepted_holdout,
    ) = _instruments_and_surfaces(saved, arguments.seed)
    settings = {
        "qmc_replicates": arguments.qmc_replicates,
        "market_replicates": arguments.market_replicates,
        "market_marginal_scale_bp": arguments.market_scale_bp,
        "multistarts": arguments.multistarts,
        "max_nfev": arguments.max_nfev,
        "seed": arguments.seed,
        "transform_steps_per_year": 64,
        "polynomial_degree": 6,
    }
    result: dict[str, object] = {
        "phase": 7,
        "status": "in_progress",
        "scenario": saved["scenario"],
        "source": str(arguments.source),
        "settings": settings,
        "families": {},
    }
    if arguments.resume and arguments.output.exists():
        previous = json.loads(arguments.output.read_text(encoding="utf-8"))
        if (
            previous["scenario"] != result["scenario"]
            or previous["settings"] != settings
        ):
            raise ValueError("Checkpoint scenario or settings do not match")
        result = previous
        result["status"] = "in_progress"
    codec = ParameterCodec(truth.bucket_count, epsilon_upper=0.70)
    starts = _starts(
        codec,
        codec.encode(truth),
        arguments.multistarts,
        arguments.seed + 700_000,
    )
    pricer = FourierPanelPricer(
        instruments,
        curve,
        structural,
        transform_steps_per_year=64,
    )
    family_inputs = {
        "qmc": qmc_quote_replicates(
            saved,
            instruments,
            arguments.qmc_replicates,
        ),
        "market": market_like_quote_replicates(
            accepted_train,
            accepted_holdout,
            instruments,
            count=arguments.market_replicates,
            marginal_scale_bp=arguments.market_scale_bp,
            seed=arguments.seed + 900_000,
        ),
    }
    for family_name, (surfaces, quote_generation) in family_inputs.items():
        family = result["families"].setdefault(
            family_name,
            {"quote_generation": quote_generation, "replicates": []},
        )

        def checkpoint(records, family=family):
            family["replicates"] = records
            family["summary"] = summarize_replicates(records, truth)
            _write_checkpoint(arguments.output, result)

        family["replicates"] = calibrate_replicates(
            surfaces,
            family_name=family_name,
            pricer=pricer,
            codec=codec,
            truth=truth,
            starts=starts,
            max_nfev=arguments.max_nfev,
            existing=family["replicates"],
            checkpoint=checkpoint,
        )
        family["summary"] = summarize_replicates(family["replicates"], truth)
    result["status"] = "complete"
    _write_checkpoint(arguments.output, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qmc-replicates", type=int, default=8)
    parser.add_argument("--market-replicates", type=int, default=20)
    parser.add_argument("--market-scale-bp", type=float, default=0.25)
    parser.add_argument("--multistarts", type=int, default=2)
    parser.add_argument("--max-nfev", type=int, default=26)
    parser.add_argument("--seed", type=int, default=20260826)
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    result = run(arguments)
    print(
        json.dumps(
            _json_value(
                {
                    "status": result["status"],
                    "scenario": result["scenario"],
                    "completed_replicates": {
                        family: len(value["replicates"])
                        for family, value in result["families"].items()
                    },
                }
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
