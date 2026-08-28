from __future__ import annotations

import numpy as np

from fhjm_state_dependence.calibration.calibration import build_instruments
from fhjm_state_dependence.calibration.fourier import (
    FourierPanelPricer,
    exact_frozen_pde_price_pair,
)
from fhjm_state_dependence.calibration.model import (
    Curve,
    Schedule,
    StructuralParameters,
    SwapSpec,
)
from fhjm_state_dependence.transform.batched_pde import BatchedPDESettings
from fhjm_state_dependence.transform.fourier import FourierGrid


def test_fourier_panel_prices_are_finite_and_quadrature_stable() -> None:
    curve = Curve(0.025)
    structural = StructuralParameters()
    schedule = Schedule(
        np.asarray([0.012]),
        np.asarray([-0.20]),
        np.asarray([0.30]),
        np.asarray([]),
    )
    instruments = build_instruments(
        swaps=(SwapSpec("1Yx5Y", 1.0, 5.0),),
        curve=curve,
        structural=structural,
        true_schedule=schedule,
        steps_per_year=4,
        train_paths=256,
        validation_paths=256,
        seed=123,
        train_moneyness=np.asarray([-1.0, 0.0, 1.0]),
        holdout_moneyness=np.asarray([-0.5, 0.5]),
    )
    fast = FourierPanelPricer(
        instruments,
        curve,
        structural,
        transform_steps_per_year=64,
    )
    refined = FourierPanelPricer(
        instruments,
        curve,
        structural,
        transform_steps_per_year=192,
        fourier_grid=FourierGrid(
            transformed_step=0.025,
            negative_nodes=140,
            positive_nodes=88,
        ),
    )
    for mode in ("frozen", "corrected"):
        prices = fast.prices(schedule, mode, "train")
        refined_prices = refined.prices(schedule, mode, "train")
        assert np.all(np.isfinite(prices))
        np.testing.assert_allclose(prices, refined_prices, atol=2.0e-8, rtol=0.0)
    assert np.max(
        np.abs(
            fast.prices(schedule, "corrected", "train")
            - fast.prices(schedule, "frozen", "train")
        )
    ) > 1.0e-9

    pde_train, pde_holdout = exact_frozen_pde_price_pair(
        instruments=instruments,
        curve=curve,
        structural=structural,
        schedule=schedule,
        coefficient_steps_per_year=16,
        pde_settings=BatchedPDESettings(-3.5, 1.7, 81, 16),
        fourier_grid=FourierGrid(
            transformed_step=0.05,
            negative_nodes=70,
            positive_nodes=44,
        ),
    )
    assert pde_train.shape == (3,)
    assert pde_holdout.shape == (2,)
    assert np.all(np.isfinite(pde_train))
    assert np.all(np.isfinite(pde_holdout))
