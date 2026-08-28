from __future__ import annotations

import numpy as np

from fhjm_state_dependence.transform.model import (
    Curve,
    Schedule,
    StructuralParameters,
    SwapSpec,
    prepare_coefficients,
)
from fhjm_state_dependence.transform.pde_oracle import (
    PDEOracleSettings,
    solve_pde_oracle,
)
from fhjm_state_dependence.transform.spectral_oracle import (
    SpectralSettings,
    _chebyshev_operators,
    estimate_log_vol_domain,
    solve_spectral_oracle,
)


def fixture():
    return prepare_coefficients(
        swap=SwapSpec("1Yx5Y", 1.0, 5.0),
        curve=Curve(0.025),
        structural=StructuralParameters(),
        schedule=Schedule(
            np.asarray([0.012]),
            np.asarray([-0.20]),
            np.asarray([0.30]),
            np.asarray([]),
        ),
        steps_per_year=12,
    )


def test_chebyshev_derivatives_and_neumann_elimination() -> None:
    operators = _chebyshev_operators(17, -2.0, 1.0, 0.0)
    interior = operators.grid[1:-1]
    # This polynomial has zero derivative at both endpoints.
    values = (interior + 2.0) ** 2 * (interior - 1.0) ** 2
    first_exact = 2.0 * (interior + 2.0) * (interior - 1.0) * (2.0 * interior + 1.0)
    np.testing.assert_allclose(
        operators.first_derivative @ values,
        first_exact,
        atol=2.0e-12,
        rtol=2.0e-12,
    )


def test_spectral_oracle_matches_refined_finite_difference_oracle() -> None:
    coefficients = fixture()
    phi = -0.5 + 5.0j
    spectral = solve_spectral_oracle(
        coefficients,
        phi,
        settings=SpectralSettings(-3.5, 1.7, 33, 48, "xy"),
    )
    finite_difference = solve_pde_oracle(
        coefficients,
        phi,
        settings=PDEOracleSettings(
            log_sigma_minimum=-3.5,
            log_sigma_maximum=1.7,
            spatial_points=241,
            time_steps_per_year=96,
            correction_mode="xy",
        ),
    )
    np.testing.assert_allclose(
        spectral.baseline_mgf,
        finite_difference.baseline_mgf,
        atol=2.0e-5,
        rtol=2.0e-5,
    )
    np.testing.assert_allclose(
        spectral.log_derivative,
        finite_difference.log_derivative,
        atol=3.0e-6,
        rtol=3.0e-3,
    )


def test_spectral_phi_zero_normalization() -> None:
    result = solve_spectral_oracle(
        fixture(),
        0.0j,
        settings=SpectralSettings(-3.5, 1.7, 25, 24, "xy"),
    )
    assert abs(result.baseline_mgf - 1.0) < 2.0e-12
    assert abs(result.derivative_mgf) < 2.0e-12


def test_empirical_domain_contains_quantiles_and_initial_state() -> None:
    domain = estimate_log_vol_domain(
        fixture(),
        paths=256,
        steps_per_year=8,
        quantile_probability=0.01,
        safety_margin=0.25,
        seed=123,
    )
    assert domain.log_sigma_minimum < domain.empirical_lower_quantile <= 0.0
    assert domain.log_sigma_maximum > domain.empirical_upper_quantile >= 0.0
