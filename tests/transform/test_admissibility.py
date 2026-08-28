from __future__ import annotations

import numpy as np

from fhjm_state_dependence.transform.admissibility import (
    audit_density_and_calls,
    invert_characteristic_density,
)


def test_characteristic_inversion_and_call_shape_for_gaussian_control():
    standard_deviation = 0.017
    frequencies = np.linspace(0.0, 500.0, 501)
    characteristic = np.exp(-0.5 * standard_deviation**2 * frequencies**2)
    increments = standard_deviation * np.linspace(-8.0, 8.0, 641)
    density = invert_characteristic_density(
        increments=increments,
        frequencies=frequencies,
        characteristic_values=characteristic,
    )
    exact = np.exp(-0.5 * (increments / standard_deviation) ** 2) / (
        standard_deviation * np.sqrt(2.0 * np.pi)
    )
    np.testing.assert_allclose(density, exact, rtol=0.0, atol=2.0e-13)

    forward = 0.025
    strikes = forward + standard_deviation * np.linspace(-7.5, 7.5, 301)
    diagnostics, _ = audit_density_and_calls(
        forward=forward,
        strikes=strikes,
        increments=increments,
        density=density,
    )
    assert abs(diagnostics.density_mass - 1.0) < 2.0e-14
    assert abs(diagnostics.density_mean) < 1.0e-16
    assert diagnostics.density_minimum >= -2.0e-13
    assert diagnostics.negative_density_mass < 1.0e-14
    assert diagnostics.call_minimum >= -2.0e-15
    assert diagnostics.maximum_call_increase <= 2.0e-15
    assert diagnostics.minimum_call_convexity >= -1.0e-9
    assert abs(diagnostics.deep_in_the_money_error) < 1.0e-15
    assert diagnostics.deep_out_of_the_money_value < 1.0e-15
