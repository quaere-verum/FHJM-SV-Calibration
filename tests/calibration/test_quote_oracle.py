from __future__ import annotations

import numpy as np

from fhjm_state_dependence.calibration.calibration import build_instruments
from fhjm_state_dependence.calibration.model import (
    Curve,
    Schedule,
    StructuralParameters,
    SwapSpec,
    bachelier_call_price,
)
from fhjm_state_dependence.calibration.quote_oracle import (
    control_variate_multilevel_quote_oracle,
    multilevel_quote_oracle,
)


def test_multilevel_quote_oracle_is_finite_and_records_time_correction() -> None:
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
    train, holdout, diagnostics = multilevel_quote_oracle(
        instruments=instruments,
        curve=curve,
        structural=structural,
        schedule=schedule,
        coarse_steps_per_year=4,
        fine_steps_per_year=8,
        richardson_steps_per_year=None,
        base_paths=256,
        base_scrambles=2,
        correction_paths=256,
        correction_scrambles=2,
        seed=321,
    )
    assert np.all(np.isfinite(train.prices))
    assert np.all(np.isfinite(holdout.prices))
    assert diagnostics["maximum_train_normal_vol_se_bp"] >= 0.0
    assert diagnostics["maximum_train_time_correction_normal_vol_bp"] > 0.0
    assert np.asarray(diagnostics["base_train_price_replicates"]).shape == (2, 3)


def test_control_variate_oracle_returns_auditable_difference_replicates() -> None:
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
    instrument = instruments[0]
    frozen_train = bachelier_call_price(
        instrument.forward,
        instrument.train_strikes,
        instrument.swap.expiry,
        0.012,
    )
    frozen_holdout = bachelier_call_price(
        instrument.forward,
        instrument.holdout_strikes,
        instrument.swap.expiry,
        0.012,
    )
    train, holdout, diagnostics = control_variate_multilevel_quote_oracle(
        instruments=instruments,
        curve=curve,
        structural=structural,
        schedule=schedule,
        frozen_train_prices=frozen_train,
        frozen_holdout_prices=frozen_holdout,
        coarse_steps_per_year=4,
        richardson_steps_per_year=8,
        fine_steps_per_year=16,
        base_paths=256,
        base_scrambles=2,
        correction_paths=256,
        correction_scrambles=2,
        seed=456,
    )
    assert np.all(np.isfinite(train.prices))
    assert np.all(np.isfinite(holdout.prices))
    assert diagnostics["maximum_train_normal_vol_se_bp"] >= 0.0
    assert np.asarray(
        diagnostics["control_difference_train_price_replicates"]
    ).shape == (2, 3)
