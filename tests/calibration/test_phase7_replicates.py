from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from fhjm_state_dependence.studies.calibration_replicates import (
    HOLDOUT_MONEYNESS,
    TRAIN_MONEYNESS,
    _group_replicates,
    _market_factor_loadings,
    _paired_bootstrap_summary,
    _surface_from_normal_volatilities,
    market_like_quote_replicates,
)


def test_qmc_groups_are_disjoint_and_preserve_the_full_mean():
    source = np.arange(24 * 3, dtype=float).reshape(24, 3)
    grouped = _group_replicates(source, 8)
    assert grouped.shape == (8, 3)
    np.testing.assert_allclose(grouped[0], np.mean(source[:3], axis=0))
    np.testing.assert_allclose(np.mean(grouped, axis=0), np.mean(source, axis=0))


def _instruments():
    instruments = []
    for index, expiry in enumerate((1.0, 3.0, 5.0)):
        forward = 0.02 + 0.002 * index
        instruments.append(
            SimpleNamespace(
                forward=forward,
                swap=SimpleNamespace(expiry=expiry),
                train_strikes=forward + 0.005 * TRAIN_MONEYNESS,
                holdout_strikes=forward + 0.005 * HOLDOUT_MONEYNESS,
            )
        )
    return tuple(instruments)


def test_market_factor_rows_have_requested_marginal_variance():
    instruments = _instruments()
    train_count = len(instruments) * TRAIN_MONEYNESS.size
    holdout_count = len(instruments) * HOLDOUT_MONEYNESS.size
    loadings = _market_factor_loadings(
        instruments,
        TRAIN_MONEYNESS,
        idiosyncratic_offset=0,
        total_quote_count=train_count + holdout_count,
    )
    np.testing.assert_allclose(np.linalg.norm(loadings, axis=1), 1.0, atol=1e-15)
    assert loadings.shape == (
        train_count,
        3 + 2 * len(instruments) + train_count + holdout_count,
    )


def test_market_replicates_are_antithetic_and_share_the_central_surface():
    instruments = _instruments()
    train_vols = np.full(len(instruments) * TRAIN_MONEYNESS.size, 0.01)
    holdout_vols = np.full(len(instruments) * HOLDOUT_MONEYNESS.size, 0.01)
    train = _surface_from_normal_volatilities(instruments, train_vols, "train")
    holdout = _surface_from_normal_volatilities(instruments, holdout_vols, "holdout")
    replicates, diagnostics = market_like_quote_replicates(
        train,
        holdout,
        instruments,
        count=20,
        marginal_scale_bp=0.25,
        seed=7,
    )
    replicated_train = np.asarray([item[0].vols for item in replicates])
    replicated_holdout = np.asarray([item[1].vols for item in replicates])
    np.testing.assert_allclose(
        np.mean(replicated_train, axis=0), train_vols, atol=1e-16
    )
    np.testing.assert_allclose(
        np.mean(replicated_holdout, axis=0),
        holdout_vols,
        atol=1e-16,
    )
    assert diagnostics["maximum_absolute_ensemble_mean_train_shift_bp"] < 1e-14
    assert diagnostics["maximum_absolute_ensemble_mean_holdout_shift_bp"] < 1e-14


def test_paired_bootstrap_summary_is_reproducible():
    first = _paired_bootstrap_summary(np.asarray([0.8, 0.9, 1.0, 1.1]), seed=19)
    second = _paired_bootstrap_summary(np.asarray([0.8, 0.9, 1.0, 1.1]), seed=19)
    np.testing.assert_array_equal(
        first["paired_bootstrap_median_95_interval"],
        second["paired_bootstrap_median_95_interval"],
    )
