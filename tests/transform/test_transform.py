from __future__ import annotations

from dataclasses import replace

import numpy as np

from fhjm_state_dependence.transform.model import (
    Curve,
    Schedule,
    StructuralParameters,
    SwapSpec,
    prepare_coefficients,
)
from fhjm_state_dependence.transform.transform import (
    TransformSettings,
    _baseline_full_rhs,
    published_e1_rhs_closed_form,
    solve_transform,
)


def fixture():
    return prepare_coefficients(
        swap=SwapSpec("3Yx7Y", 3.0, 7.0),
        curve=Curve(0.025),
        structural=StructuralParameters(0.06, 0.25, 0.40, 1.0, 1.0),
        schedule=Schedule(np.asarray([0.012]), np.asarray([-0.20]), np.asarray([0.30]), np.asarray([])),
        steps_per_year=8,
    )


def test_e1_polynomial_expansion_matches_closed_form():
    rng = np.random.default_rng(7)
    for _ in range(20):
        affine = rng.normal(size=3) + 1j * rng.normal(size=3)
        phi = complex(rng.normal(), rng.normal())
        values = {
            "theta": 1.1,
            "loading_0": 0.014,
            "kappa0": -0.003,
            "kappa1": 0.5,
            "kappa2": 0.42,
            "beta": -0.2,
            "epsilon": 0.3,
        }
        expanded = _baseline_full_rhs(affine=affine, phi=phi, **values)[:3]
        closed = published_e1_rhs_closed_form(affine, phi=phi, **values)
        np.testing.assert_allclose(expanded, closed, rtol=2e-14, atol=2e-14)


def test_phi_zero_normalization_and_zero_correction():
    coefficients = fixture()
    result = solve_transform(coefficients, 0.0j, settings=TransformSettings(polynomial_degree=5))
    assert abs(result.baseline_log_mgf) < 1e-13
    assert abs(result.first_order_log_correction) < 1e-13
    assert abs(result.exponential_mgf - 1.0) < 1e-13


def test_mean_volatility_closure_is_squared_mean_not_second_moment():
    coefficients = fixture()
    theta = coefficients.theta
    for time in (0.0, 0.37, 1.41, coefficients.expiry):
        values = coefficients.at(time)
        notation_defined_centering_input = values["mean_sigma"] ** 2
        for shifted_volatility in (-0.3, 0.0, 0.4):
            residual_from_notation = (
                (theta + shifted_volatility) ** 2
                - notation_defined_centering_input
            )
            implemented_polynomial = np.polynomial.polynomial.polyval(
                shifted_volatility,
                [
                    theta**2 - values["mean_sigma"] ** 2,
                    2.0 * theta,
                    1.0,
                ],
            )
            np.testing.assert_allclose(
                residual_from_notation,
                implemented_polynomial,
                rtol=0.0,
                atol=5.0e-16,
            )


def test_zero_loading_slope_recovers_frozen_transform():
    coefficients = fixture()
    zero_slope = replace(
        coefficients,
        loading_x=np.zeros_like(coefficients.loading_x),
        loading_y=np.zeros_like(coefficients.loading_y),
    )
    result = solve_transform(
        zero_slope,
        -0.5 + 13.0j,
        settings=TransformSettings(polynomial_degree=5),
    )
    assert abs(result.first_order_log_correction) < 1.0e-13
    np.testing.assert_allclose(
        result.additive_mgf,
        np.exp(result.baseline_log_mgf),
        rtol=0.0,
        atol=1.0e-13,
    )


def test_conjugacy():
    coefficients = fixture()
    settings = TransformSettings(polynomial_degree=5)
    left = solve_transform(coefficients, -0.5 + 17.0j, settings=settings)
    right = solve_transform(coefficients, -0.5 - 17.0j, settings=settings)
    np.testing.assert_allclose(left.baseline_log_mgf, np.conj(right.baseline_log_mgf), rtol=2e-9, atol=2e-10)
    np.testing.assert_allclose(left.first_order_log_correction, np.conj(right.first_order_log_correction), rtol=2e-9, atol=2e-10)


def test_pde_oracle_matches_e1_correction_in_baseline_region():
    from fhjm_state_dependence.transform.pde_oracle import (
        PDEOracleSettings,
        solve_pde_oracle,
    )

    coefficients = fixture()
    phi = -0.5 + 5.0j
    pde = solve_pde_oracle(
        coefficients,
        phi,
        settings=PDEOracleSettings(spatial_points=81, time_steps_per_year=16),
    )
    transform = solve_transform(
        coefficients,
        phi,
        settings=TransformSettings(polynomial_degree=6, collect_diagnostics=False),
    )
    assert abs(transform.first_order_log_correction - pde.log_derivative) < 2.0e-6


def test_pathwise_transform_derivative_matches_central_difference():
    from fhjm_state_dependence.transform.monte_carlo import (
        simulate_path_functionals,
        sobol_normals,
    )

    coefficients = fixture()
    normals_rate, normals_orthogonal = sobol_normals(
        path_count=1024,
        step_count=coefficients.times.size - 1,
        seed=12345,
    )
    paths = simulate_path_functionals(
        coefficients,
        normal_rate=normals_rate,
        normal_orthogonal=normals_orthogonal,
    )
    phi = -0.5 + 11.0j
    weights = np.exp(-phi * paths.baseline_increment)
    analytic = np.mean(-phi * paths.first_order_increment * weights)
    delta = 1.0e-4
    plus = np.mean(
        np.exp(-phi * (paths.baseline_increment + delta * paths.first_order_increment))
    )
    minus = np.mean(
        np.exp(-phi * (paths.baseline_increment - delta * paths.first_order_increment))
    )
    finite_difference = (plus - minus) / (2.0 * delta)
    np.testing.assert_allclose(analytic, finite_difference, rtol=2.0e-8, atol=2.0e-11)
    analytic_second = np.mean(
        phi * phi * paths.first_order_increment**2 * weights
    )
    baseline = np.mean(weights)
    finite_difference_second = (plus - 2.0 * baseline + minus) / (delta * delta)
    np.testing.assert_allclose(
        analytic_second,
        finite_difference_second,
        rtol=2.0e-5,
        atol=2.0e-8,
    )


def test_fourier_inversion_recovers_gaussian_call_prices():
    from fhjm_state_dependence.transform.fourier import (
        FourierGrid,
        bachelier_call_price,
        fourier_call_prices,
        gaussian_mgf,
    )

    forward = 0.025
    expiry = 4.0
    normal_volatility = 0.008
    standard_deviation = normal_volatility * np.sqrt(expiry)
    strikes = forward + standard_deviation * np.linspace(-2.0, 2.0, 9)
    _, phi, weights = FourierGrid(
        transformed_step=0.05,
        negative_nodes=70,
        positive_nodes=40,
    ).nodes()
    numerical = fourier_call_prices(
        forward=forward,
        strikes=strikes,
        mgf_values=gaussian_mgf(phi, standard_deviation**2),
        phi=phi,
        weights=weights,
    )
    reference = bachelier_call_price(forward, strikes, expiry, normal_volatility)
    np.testing.assert_allclose(numerical, reference, rtol=0.0, atol=1.0e-8)


def test_correction_polynomial_rhs_matches_direct_pointwise_formula():
    from fhjm_state_dependence.transform.polynomial import derivative, evaluate
    from fhjm_state_dependence.transform.transform import _correction_full_rhs

    rng = np.random.default_rng(91)
    affine = rng.normal(size=3) + 1j * rng.normal(size=3)
    p0 = rng.normal(size=5) + 1j * rng.normal(size=5)
    px = rng.normal(size=5) + 1j * rng.normal(size=5)
    py = rng.normal(size=5) + 1j * rng.normal(size=5)
    phi = -0.4 + 7.0j
    theta = 1.1
    lam = 0.07
    values = {
        "alpha": 0.013,
        "beta": -0.19,
        "epsilon": 0.27,
        "mean_sigma": 0.96,
        "log_annuity_x": -3.2,
        "loading_0": 0.011,
        "loading_x": -0.025,
        "loading_y": 0.006,
        "kappa0": 0.004,
        "kappa1": 0.37,
        "kappa2": 0.43,
    }
    rhs0, rhsx, rhsy = _correction_full_rhs(
        affine=affine,
        p0=p0,
        px=px,
        py=py,
        phi=phi,
        path_values=values,
        rate_mean_reversion=lam,
        theta=theta,
        correction_mode="xy",
    )
    variance = values["beta"] ** 2 + values["epsilon"] ** 2
    for v in (-0.4, -0.1, 0.2, 0.6):
        sigma = theta + v
        sigma2 = sigma * sigma
        psi = evaluate(derivative(affine), v)
        b_v = values["kappa0"] - values["kappa1"] * v - values["kappa2"] * v * v
        chi_v = b_v + variance * sigma2 * psi - phi * values["beta"] * values["loading_0"] * sigma2

        def D(poly, *, sigma2=sigma2, chi_v=chi_v, v=v):
            return (
                0.5 * variance * sigma2 * evaluate(derivative(poly, 2), v)
                + chi_v * evaluate(derivative(poly), v)
            )

        common = sigma2 * (
            phi * phi * values["loading_0"] - phi * values["beta"] * psi
        )
        r_y = values["alpha"] ** 2 * (sigma2 - values["mean_sigma"] ** 2)
        r_x = values["log_annuity_x"] * r_y
        chi_x = (
            r_x
            + values["alpha"] * values["beta"] * sigma2 * psi
            - phi * values["alpha"] * values["loading_0"] * sigma2
        )
        expected_x = D(px) - lam * evaluate(px, v) + values["loading_x"] * common
        expected_y = (
            D(py)
            - 2.0 * lam * evaluate(py, v)
            + evaluate(px, v)
            + values["loading_y"] * common
        )
        expected_0 = (
            D(p0)
            + chi_x * evaluate(px, v)
            + r_y * evaluate(py, v)
            + values["alpha"] * values["beta"] * sigma2 * evaluate(derivative(px), v)
        )
        np.testing.assert_allclose(evaluate(rhsx, v), expected_x, rtol=3e-13, atol=3e-13)
        np.testing.assert_allclose(evaluate(rhsy, v), expected_y, rtol=3e-13, atol=3e-13)
        np.testing.assert_allclose(evaluate(rhs0, v), expected_0, rtol=3e-13, atol=3e-13)


def test_swap_loading_slopes_match_finite_differences():
    from fhjm_state_dependence.transform.model import swap_derivatives

    swap = SwapSpec("3Yx7Y", 3.0, 7.0)
    curve = Curve(0.025)
    structural = StructuralParameters(0.06, 0.25, 0.40, 1.0, 1.0)
    time = 1.25
    x = 0.004
    y = 0.0003
    step = 2.0e-6
    center = swap_derivatives(
        time=time,
        x=x,
        y=y,
        swap=swap,
        curve=curve,
        mean_reversion=structural.rate_mean_reversion,
    )
    plus_x = swap_derivatives(
        time=time,
        x=x + step,
        y=y,
        swap=swap,
        curve=curve,
        mean_reversion=structural.rate_mean_reversion,
    )
    minus_x = swap_derivatives(
        time=time,
        x=x - step,
        y=y,
        swap=swap,
        curve=curve,
        mean_reversion=structural.rate_mean_reversion,
    )
    plus_y = swap_derivatives(
        time=time,
        x=x,
        y=y + step,
        swap=swap,
        curve=curve,
        mean_reversion=structural.rate_mean_reversion,
    )
    minus_y = swap_derivatives(
        time=time,
        x=x,
        y=y - step,
        swap=swap,
        curve=curve,
        mean_reversion=structural.rate_mean_reversion,
    )
    fd_xx = (plus_x.swap_rate_x - minus_x.swap_rate_x) / (2.0 * step)
    fd_xy = (plus_y.swap_rate_x - minus_y.swap_rate_x) / (2.0 * step)
    np.testing.assert_allclose(center.swap_rate_xx, fd_xx, rtol=2.0e-7, atol=2.0e-9)
    np.testing.assert_allclose(center.swap_rate_xy, fd_xy, rtol=2.0e-7, atol=2.0e-9)
