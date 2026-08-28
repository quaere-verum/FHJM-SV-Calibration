#!/usr/bin/env python3
"""Independent nonlinear-MC quote generation and corrected-Fourier calibration."""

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
    FourierPanelPricer,
    LogVolatilityPDEPanelPricer,
    calibrate_fourier,
    exact_frozen_pde_price_pair,
)
from fhjm_state_dependence.calibration.model import (
    Curve,
    Schedule,
    StructuralParameters,
    SwapSpec,
    bachelier_vega,
    call_prices_from_terminal,
    implied_bachelier_volatility_vector,
    simulate_projected_swap_rate,
    sobol_normals,
)
from fhjm_state_dependence.calibration.quote_oracle import (
    control_variate_multilevel_quote_oracle,
    multilevel_quote_oracle,
)
from fhjm_state_dependence.calibration.scenarios import scenario
from fhjm_state_dependence.transform.batched_pde import BatchedPDESettings
from fhjm_state_dependence.transform.fourier import FourierGrid

SWAPS = (
    SwapSpec("1Yx5Y", 1.0, 5.0),
    SwapSpec("3Yx7Y", 3.0, 7.0),
    SwapSpec("5Yx10Y", 5.0, 10.0),
)
TRAIN_MONEYNESS = np.asarray([-1.25, -0.625, 0.0, 0.625, 1.25])
HOLDOUT_MONEYNESS = np.asarray([-1.0, -0.3125, 0.3125, 1.0])


def _surface_from_prices(instruments, prices: np.ndarray, strike_kind: str) -> Surface:
    vols: list[np.ndarray] = []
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
        block = prices[offset : offset + width]
        vol = implied_bachelier_volatility_vector(
            instrument.forward,
            strikes,
            instrument.swap.expiry,
            block,
        )
        vega = bachelier_vega(
            instrument.forward,
            strikes,
            instrument.swap.expiry,
            np.maximum(vol, 1.0e-8),
        )
        atm = int(np.argmin(np.abs(strikes - instrument.forward)))
        vegas.append(np.maximum(vega, VEGA_FLOOR_FRACTION * vega[atm]))
        vols.append(vol)
        slices.append(slice(offset, offset + width))
        offset += width
    return Surface(prices, np.concatenate(vols), np.concatenate(vegas), tuple(slices), strike_kind)


def quote_oracle(
    instruments,
    curve: Curve,
    structural: StructuralParameters,
    truth: Schedule,
    *,
    paths: int,
    scrambles: int,
    seed: int,
) -> tuple[Surface, Surface, dict[str, object]]:
    train_replicates: list[np.ndarray] = []
    holdout_replicates: list[np.ndarray] = []
    train_vol_replicates: list[np.ndarray] = []
    holdout_vol_replicates: list[np.ndarray] = []
    for replicate in range(scrambles):
        train_blocks: list[np.ndarray] = []
        holdout_blocks: list[np.ndarray] = []
        for index, instrument in enumerate(instruments):
            step_count = instrument.time_grid.size - 1
            z0_half, z1_half = sobol_normals(
                path_count=paths // 2,
                step_count=step_count,
                seed=seed + 1009 * replicate + 7919 * index,
            )
            z0 = np.concatenate((z0_half, -z0_half))
            z1 = np.concatenate((z1_half, -z1_half))
            simulation = simulate_projected_swap_rate(
                swap=instrument.swap,
                curve=curve,
                structural=structural,
                schedule=truth,
                time_grid=instrument.time_grid,
                normal_rate=z0,
                normal_orthogonal=z1,
                loading_mode="exact",
                measure_mode="exact",
            )
            train_blocks.append(
                call_prices_from_terminal(
                    simulation.terminal_swap_rate,
                    instrument.train_strikes,
                )
            )
            holdout_blocks.append(
                call_prices_from_terminal(
                    simulation.terminal_swap_rate,
                    instrument.holdout_strikes,
                )
            )
        train_prices = np.concatenate(train_blocks)
        holdout_prices = np.concatenate(holdout_blocks)
        train_replicates.append(train_prices)
        holdout_replicates.append(holdout_prices)
        train_vol_replicates.append(
            _surface_from_prices(instruments, train_prices, "train").vols
        )
        holdout_vol_replicates.append(
            _surface_from_prices(instruments, holdout_prices, "holdout").vols
        )
    train_array = np.asarray(train_replicates)
    holdout_array = np.asarray(holdout_replicates)
    train_vol_array = np.asarray(train_vol_replicates)
    holdout_vol_array = np.asarray(holdout_vol_replicates)
    train = _surface_from_prices(instruments, np.mean(train_array, axis=0), "train")
    holdout = _surface_from_prices(instruments, np.mean(holdout_array, axis=0), "holdout")
    train_se_bp = np.std(train_vol_array, axis=0, ddof=1) / np.sqrt(scrambles) / 1.0e-4
    holdout_se_bp = (
        np.std(holdout_vol_array, axis=0, ddof=1) / np.sqrt(scrambles) / 1.0e-4
    )
    return train, holdout, {
        "paths_per_scramble": paths,
        "scrambles": scrambles,
        "maximum_train_normal_vol_se_bp": float(np.max(train_se_bp)),
        "maximum_holdout_normal_vol_se_bp": float(np.max(holdout_se_bp)),
        "train_normal_vol_se_bp": train_se_bp,
        "holdout_normal_vol_se_bp": holdout_se_bp,
    }


def _error(model: Surface, target: Surface) -> dict[str, float]:
    error_bp = (model.vols - target.vols) / 1.0e-4
    return {
        "normal_vol_rmse_bp": float(np.sqrt(np.mean(error_bp * error_bp))),
        "normal_vol_mae_bp": float(np.mean(np.abs(error_bp))),
        "normal_vol_max_bp": float(np.max(np.abs(error_bp))),
        "price_rmse": float(np.sqrt(np.mean((model.prices - target.prices) ** 2))),
    }


def _record(result, truth: Schedule) -> dict[str, object]:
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
        "parameter_bias": {name: fitted[name] - true[name] for name in true},
    }


def _starts(codec: ParameterCodec, center: np.ndarray, count: int, seed: int):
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
    name: str,
    *,
    quick: bool,
    oracle_estimator: str,
    seed: int,
    oracle_paths: int | None = None,
    oracle_scrambles: int | None = None,
    correction_paths: int | None = None,
    correction_scrambles: int | None = None,
    control_pde_settings: BatchedPDESettings | None = None,
    control_fourier_grid: FourierGrid | None = None,
    structural_override: StructuralParameters | None = None,
    truth_override: Schedule | None = None,
    curve_override: Curve | None = None,
    corrected_route: str = "E1",
) -> dict[str, object]:
    if oracle_estimator not in ("control_variate", "direct"):
        raise ValueError("Unknown quote-oracle estimator")
    if corrected_route not in ("E1", "PDE"):
        raise ValueError("corrected_route must be E1 or PDE")
    default_structural, default_truth = (
        scenario(name)
        if structural_override is None or truth_override is None
        else (structural_override, truth_override)
    )
    structural = structural_override or default_structural
    truth = truth_override or default_truth
    curve = curve_override or Curve(0.025)
    settings = {
        "seed": seed,
        "oracle_estimator": "direct" if quick else oracle_estimator,
        "oracle_steps_per_year": 8 if quick else 16,
        "oracle_paths_per_scramble": 1024 if quick else (
            oracle_paths
            or (32768 if oracle_estimator == "control_variate" else 131072)
        ),
        "oracle_scrambles": 3 if quick else (oracle_scrambles or 8),
        "oracle_fine_steps_per_year": None if quick else 128,
        "oracle_richardson_steps_per_year": None if quick else 64,
        "oracle_time_correction_paths_per_scramble": None if quick else (
            correction_paths
            or (8192 if oracle_estimator == "control_variate" else 32768)
        ),
        "oracle_time_correction_scrambles": (
            None if quick else (correction_scrambles or 8)
        ),
        "multistarts": 1 if quick else 2,
        "max_nfev": 6 if quick else (26 if truth.bucket_count == 1 else 34),
        "control_pde_settings": (
            None if control_pde_settings is None else control_pde_settings.__dict__
        ),
        "control_fourier_grid": (
            None if control_fourier_grid is None else control_fourier_grid.__dict__
        ),
    }
    instruments = build_instruments(
        swaps=SWAPS[:2] if quick else SWAPS,
        curve=curve,
        structural=structural,
        true_schedule=truth,
        steps_per_year=settings["oracle_steps_per_year"],
        train_paths=256,
        validation_paths=512,
        seed=seed,
        train_moneyness=TRAIN_MONEYNESS,
        holdout_moneyness=HOLDOUT_MONEYNESS,
    )
    if quick:
        target, holdout, uncertainty = quote_oracle(
            instruments,
            curve,
            structural,
            truth,
            paths=settings["oracle_paths_per_scramble"],
            scrambles=settings["oracle_scrambles"],
            seed=seed + 500_000,
        )
    elif oracle_estimator == "direct":
        target, holdout, uncertainty = multilevel_quote_oracle(
            instruments=instruments,
            curve=curve,
            structural=structural,
            schedule=truth,
            pde_settings=control_pde_settings,
            fourier_grid=control_fourier_grid,
            coarse_steps_per_year=settings["oracle_steps_per_year"],
            fine_steps_per_year=settings["oracle_fine_steps_per_year"],
            richardson_steps_per_year=settings[
                "oracle_richardson_steps_per_year"
            ],
            base_paths=settings["oracle_paths_per_scramble"],
            base_scrambles=settings["oracle_scrambles"],
            correction_paths=settings[
                "oracle_time_correction_paths_per_scramble"
            ],
            correction_scrambles=settings["oracle_time_correction_scrambles"],
            seed=seed + 500_000,
        )
    else:
        frozen_train, frozen_holdout = exact_frozen_pde_price_pair(
            instruments=instruments,
            curve=curve,
            structural=structural,
            schedule=truth,
        )
        target, holdout, uncertainty = control_variate_multilevel_quote_oracle(
            instruments=instruments,
            curve=curve,
            structural=structural,
            schedule=truth,
            frozen_train_prices=frozen_train,
            frozen_holdout_prices=frozen_holdout,
            coarse_steps_per_year=settings["oracle_steps_per_year"],
            richardson_steps_per_year=settings[
                "oracle_richardson_steps_per_year"
            ],
            fine_steps_per_year=settings["oracle_fine_steps_per_year"],
            base_paths=settings["oracle_paths_per_scramble"],
            base_scrambles=settings["oracle_scrambles"],
            correction_paths=settings[
                "oracle_time_correction_paths_per_scramble"
            ],
            correction_scrambles=settings["oracle_time_correction_scrambles"],
            seed=seed + 500_000,
        )
    print(
        f"{name}: quote max SE "
        f"{max(uncertainty['maximum_train_normal_vol_se_bp'], uncertainty['maximum_holdout_normal_vol_se_bp']):.4f} bp",
        flush=True,
    )
    codec = ParameterCodec(truth.bucket_count, epsilon_upper=0.70)
    center = codec.encode(truth)
    common_starts = _starts(codec, center, settings["multistarts"], seed + 700_000)
    e1_pricer = FourierPanelPricer(
        instruments,
        curve,
        structural,
        transform_steps_per_year=64,
    )
    corrected_pricer = (
        e1_pricer
        if corrected_route == "E1"
        else LogVolatilityPDEPanelPricer(
            instruments,
            curve,
            structural,
            coefficient_steps_per_year=96,
            pde_settings=control_pde_settings,
            fourier_grid=control_fourier_grid,
        )
    )
    models: dict[str, object] = {}
    for mode in ("frozen", "corrected"):
        active_pricer = e1_pricer if mode == "frozen" else corrected_pricer
        records = []
        for index, start in enumerate(common_starts):
            record = calibrate_fourier(
                    pricer=active_pricer,
                    target=target,
                    codec=codec,
                    knots=truth.knot_times,
                    mode=mode,
                    start=start,
                    max_nfev=settings["max_nfev"],
                )
            records.append(record)
            print(
                f"{name}: {mode} start {index + 1}/{len(common_starts)} "
                f"rmse={record.fit_rmse_bp:.4f} bp success={record.success}",
                flush=True,
            )
        best = min(records, key=lambda item: item.cost)
        train_prices = active_pricer.prices(best.schedule, mode, "train")
        holdout_prices = active_pricer.prices(best.schedule, mode, "holdout")
        train_model = _surface_from_prices(instruments, train_prices, "train")
        holdout_model = _surface_from_prices(instruments, holdout_prices, "holdout")
        models[mode] = {
            "multistart": [_record(record, truth) for record in records],
            "best": _record(best, truth),
            "in_sample": _error(train_model, target),
            "held_out": _error(holdout_model, holdout),
        }

    corrected_degree8 = FourierPanelPricer(
        instruments,
        curve,
        structural,
        transform_steps_per_year=128,
        polynomial_degree=8,
        fourier_grid=e1_pricer.fourier_grid,
    )
    degree6_prices = e1_pricer.prices(truth, "corrected", "train")
    degree8_prices = corrected_degree8.prices(truth, "corrected", "train")
    degree6_surface = _surface_from_prices(instruments, degree6_prices, "train")
    degree8_surface = _surface_from_prices(instruments, degree8_prices, "train")
    stability_bp = float(np.max(np.abs(degree8_surface.vols - degree6_surface.vols)) / 1.0e-4)
    improvement = (
        models["frozen"]["held_out"]["normal_vol_rmse_bp"]
        - models["corrected"]["held_out"]["normal_vol_rmse_bp"]
    )
    uncertainty_threshold = min(0.05, max(0.0, 0.10 * improvement))
    maximum_quote_se = max(
        uncertainty["maximum_train_normal_vol_se_bp"],
        uncertainty["maximum_holdout_normal_vol_se_bp"],
    )
    return {
        "scenario": name,
        "quick": quick,
        "corrected_route": corrected_route,
        "settings": settings,
        "structural": structural.__dict__,
        "curve": curve.as_dict(),
        "truth": natural(truth),
        "quote_oracle": uncertainty,
        "quote_surfaces": {
            "train": {
                "prices": target.prices,
                "normal_vols": target.vols,
                "vegas": target.vegas,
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
        },
        "models": models,
        "corrected_minus_frozen_heldout_rmse_bp": float(-improvement),
        "validity": {
            "degree_time_stability_max_bp": stability_bp,
            "polynomial_gate_passed": stability_bp <= 0.02,
            "quote_uncertainty_threshold_bp": uncertainty_threshold,
            "maximum_quote_se_bp": maximum_quote_se,
            "quote_uncertainty_gate_passed": bool(
                improvement > 0.0 and maximum_quote_se <= uncertainty_threshold
            ),
        },
    }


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=("all", *(
        "paper_moderate",
        "negative_skew",
        "state_dependence_stress",
        "broad_logvol_stress",
        "multi_bucket",
    )))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260826)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--oracle-estimator",
        choices=("control_variate", "direct"),
        default="control_variate",
    )
    parser.add_argument("--oracle-paths", type=int)
    parser.add_argument("--oracle-scrambles", type=int)
    parser.add_argument("--correction-paths", type=int)
    parser.add_argument("--correction-scrambles", type=int)
    parser.add_argument("--control-pde-log-minimum", type=float, default=-4.5)
    parser.add_argument("--control-pde-log-maximum", type=float, default=2.3)
    parser.add_argument("--control-pde-spatial-points", type=int, default=401)
    parser.add_argument("--control-pde-time-steps-per-year", type=int, default=128)
    parser.add_argument("--control-fourier-step", type=float, default=0.025)
    args = parser.parse_args()
    control_scale = 0.05 / args.control_fourier_step
    control_pde_settings = BatchedPDESettings(
        args.control_pde_log_minimum,
        args.control_pde_log_maximum,
        args.control_pde_spatial_points,
        args.control_pde_time_steps_per_year,
    )
    control_fourier_grid = FourierGrid(
        transformed_step=args.control_fourier_step,
        negative_nodes=round(70 * control_scale),
        positive_nodes=round(44 * control_scale),
    )
    names = (
        (
            "paper_moderate",
            "negative_skew",
            "state_dependence_stress",
            "broad_logvol_stress",
            "multi_bucket",
        )
        if args.scenario == "all"
        else (args.scenario,)
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, name in enumerate(names):
        started = time.perf_counter()
        print(f"running {name}", flush=True)
        result = run(
            name,
            quick=args.quick,
            oracle_estimator=args.oracle_estimator,
            seed=args.seed + 100_000 * index,
            oracle_paths=args.oracle_paths,
            oracle_scrambles=args.oracle_scrambles,
            correction_paths=args.correction_paths,
            correction_scrambles=args.correction_scrambles,
            control_pde_settings=control_pde_settings,
            control_fourier_grid=control_fourier_grid,
        )
        result["elapsed_seconds"] = time.perf_counter() - started
        output = args.output_dir / f"{name}.json"
        output.write_text(json.dumps(_json_value(result), indent=2) + "\n", encoding="utf-8")
        print(
            f"{name}: frozen holdout "
            f"{result['models']['frozen']['held_out']['normal_vol_rmse_bp']:.3f} bp, "
            f"corrected "
            f"{result['models']['corrected']['held_out']['normal_vol_rmse_bp']:.3f} bp, "
            f"elapsed {result['elapsed_seconds']:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
