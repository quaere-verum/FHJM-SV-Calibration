from __future__ import annotations

import numpy as np

from fhjm_state_dependence.transform.fourier import (
    FourierGrid,
    bachelier_call_price,
    characteristic_call_price_derivative,
    characteristic_call_prices,
)


def test_undamped_characteristic_inversion_recovers_gaussian_calls() -> None:
    forward = 0.025
    expiry = 5.0
    normal_volatility = 0.012
    standard_deviation = normal_volatility * np.sqrt(expiry)
    strikes = forward + standard_deviation * np.asarray([-2.0, -1.0, 0.0, 1.0, 2.0])
    _, phi, weights = FourierGrid(
        transformed_step=0.05,
        negative_nodes=70,
        positive_nodes=44,
    ).nodes()
    frequencies = phi.imag
    characteristic = np.exp(-0.5 * standard_deviation**2 * frequencies**2)
    numerical = characteristic_call_prices(
        forward=forward,
        strikes=strikes,
        characteristic_values=characteristic,
        frequencies=frequencies,
        weights=weights,
        minimum_frequency=1.0e-3,
    )
    expected = bachelier_call_price(
        forward,
        strikes,
        expiry,
        normal_volatility,
    )
    np.testing.assert_allclose(numerical, expected, atol=2.0e-9, rtol=0.0)

    zero_derivative = characteristic_call_price_derivative(
        forward=forward,
        strikes=strikes,
        derivative_mgf=np.zeros_like(characteristic, dtype=np.complex128),
        frequencies=frequencies,
        weights=weights,
        minimum_frequency=1.0e-3,
    )
    np.testing.assert_array_equal(zero_derivative, np.zeros_like(strikes))

    shift = 0.003
    shifted_derivative_mgf = 1j * frequencies * shift * characteristic
    shift_derivative = characteristic_call_price_derivative(
        forward=forward,
        strikes=strikes,
        derivative_mgf=shifted_derivative_mgf,
        frequencies=frequencies,
        weights=weights,
        minimum_frequency=1.0e-3,
        derivative_mean=shift,
    )
    expected_derivative = shift * np.asarray(
        [0.977249868, 0.841344746, 0.5, 0.158655254, 0.022750132]
    )
    np.testing.assert_allclose(
        shift_derivative,
        expected_derivative,
        atol=2.0e-9,
        rtol=0.0,
    )
