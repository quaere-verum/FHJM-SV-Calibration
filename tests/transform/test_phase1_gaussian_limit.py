from __future__ import annotations

from dataclasses import replace

import numpy as np

from fhjm_state_dependence.transform.analytic_limits import (
    constant_coefficient_gaussian_limit,
    mean_reversion_kernel,
    time_dependent_gaussian_limit,
)
from fhjm_state_dependence.transform.model import (
    CoefficientPath,
    Curve,
    Schedule,
    StructuralParameters,
    SwapSpec,
    prepare_coefficients,
)
from fhjm_state_dependence.transform.transform import TransformSettings, solve_transform


def coefficient_path(
    *,
    times: np.ndarray,
    alpha: np.ndarray,
    loading_0: np.ndarray,
    loading_x: np.ndarray,
    mean_reversion: float,
    volatility: float = 1.15,
) -> CoefficientPath:
    zeros = np.zeros_like(times)
    sigma = np.full_like(times, volatility)
    return CoefficientPath(
        times=times,
        mean_x=zeros,
        mean_y=zeros,
        mean_sigma=sigma,
        alpha=alpha,
        beta=zeros,
        epsilon=zeros,
        log_annuity_x=zeros,
        loading_0=loading_0,
        loading_x=loading_x,
        loading_y=zeros,
        kappa0=zeros,
        kappa1=zeros,
        kappa2=zeros,
        rate_mean_reversion=mean_reversion,
        structural_kappa1=0.0,
        structural_kappa2=0.0,
        theta=volatility,
        initial_volatility=volatility,
    )


def strict_settings() -> TransformSettings:
    return TransformSettings(
        polynomial_degree=6,
        relative_tolerance=2.0e-11,
        absolute_tolerance=2.0e-13,
        # Resolve the interpolation knots explicitly enough that the independent
        # forward-time oracle and backward transform agree at stringent accuracy.
        maximum_step=0.0025,
        collect_diagnostics=False,
    )


def test_closed_form_gaussian_limit_exercises_sign_reversion_and_cross_variation():
    expiry = 2.3
    mean_reversion = 0.37
    volatility = 1.15
    alpha = 0.21
    loading_0 = 0.014
    loading_x = -0.065
    phi = -0.5 + 3.7j
    times = np.linspace(0.0, expiry, 65)
    coefficients = coefficient_path(
        times=times,
        alpha=np.full_like(times, alpha),
        loading_0=np.full_like(times, loading_0),
        loading_x=np.full_like(times, loading_x),
        mean_reversion=mean_reversion,
        volatility=volatility,
    )

    numerical = solve_transform(coefficients, phi, settings=strict_settings())
    analytic = constant_coefficient_gaussian_limit(
        phi=phi,
        expiry=expiry,
        mean_reversion=mean_reversion,
        baseline_diffusion=volatility * loading_0,
        loading_slope_diffusion=volatility * loading_x,
        state_diffusion=volatility * alpha,
    )
    np.testing.assert_allclose(
        numerical.baseline_log_mgf,
        analytic.baseline_log_mgf,
        rtol=3.0e-10,
        atol=3.0e-12,
    )
    np.testing.assert_allclose(
        numerical.first_order_log_correction,
        analytic.first_order_log_correction,
        rtol=3.0e-9,
        atol=3.0e-12,
    )
    assert analytic.cross_variation_integral < 0.0

    no_common_noise = constant_coefficient_gaussian_limit(
        phi=phi,
        expiry=expiry,
        mean_reversion=mean_reversion,
        baseline_diffusion=volatility * loading_0,
        loading_slope_diffusion=volatility * loading_x,
        state_diffusion=0.0,
    )
    assert no_common_noise.first_order_log_correction == 0.0j


def test_zero_mean_reversion_limit_is_continuous_and_matches_transform():
    expiry = 1.7
    volatility = 0.9
    alpha = 0.25
    loading_0 = 0.02
    loading_x = 0.08
    phi = 0.35 + 2.1j
    times = np.linspace(0.0, expiry, 49)
    coefficients = coefficient_path(
        times=times,
        alpha=np.full_like(times, alpha),
        loading_0=np.full_like(times, loading_0),
        loading_x=np.full_like(times, loading_x),
        mean_reversion=0.0,
        volatility=volatility,
    )
    analytic = constant_coefficient_gaussian_limit(
        phi=phi,
        expiry=expiry,
        mean_reversion=0.0,
        baseline_diffusion=volatility * loading_0,
        loading_slope_diffusion=volatility * loading_x,
        state_diffusion=volatility * alpha,
    )
    numerical = solve_transform(coefficients, phi, settings=strict_settings())
    np.testing.assert_allclose(
        numerical.first_order_log_correction,
        analytic.first_order_log_correction,
        rtol=3.0e-9,
        atol=3.0e-12,
    )
    assert mean_reversion_kernel(expiry, 0.0) == expiry * expiry / 2.0
    np.testing.assert_allclose(
        mean_reversion_kernel(expiry, 1.0e-8),
        expiry * expiry / 2.0,
        rtol=1.0e-8,
    )


def test_nonconstant_calendar_time_paths_are_reversed_inside_backward_ode():
    expiry = 2.0
    times = np.linspace(0.0, expiry, 81)
    scaled = times / expiry
    volatility = 1.1
    alpha = 0.13 + 0.17 * scaled**2
    loading_0 = 0.009 + 0.013 * scaled + 0.003 * np.sin(3.0 * np.pi * scaled)
    loading_x = -0.11 + 0.075 * scaled**3
    phi = -0.5 + 4.2j
    coefficients = coefficient_path(
        times=times,
        alpha=alpha,
        loading_0=loading_0,
        loading_x=loading_x,
        mean_reversion=0.43,
        volatility=volatility,
    )
    analytic = time_dependent_gaussian_limit(
        phi=phi,
        times=times,
        mean_reversion=coefficients.rate_mean_reversion,
        baseline_diffusion=volatility * loading_0,
        loading_slope_diffusion=volatility * loading_x,
        state_diffusion=volatility * alpha,
    )
    numerical = solve_transform(coefficients, phi, settings=strict_settings())
    np.testing.assert_allclose(
        numerical.baseline_log_mgf,
        analytic.baseline_log_mgf,
        rtol=2.0e-8,
        atol=2.0e-11,
    )
    np.testing.assert_allclose(
        numerical.first_order_log_correction,
        analytic.first_order_log_correction,
        rtol=3.0e-8,
        atol=3.0e-11,
    )

    # Reversing the arrays here makes the solver consume c(t), b(t), d(t) in
    # chronological tau order.  That is the exact error this test guards against.
    wrongly_ordered = replace(
        coefficients,
        alpha=coefficients.alpha[::-1].copy(),
        loading_0=coefficients.loading_0[::-1].copy(),
        loading_x=coefficients.loading_x[::-1].copy(),
    )
    wrong = solve_transform(wrongly_ordered, phi, settings=strict_settings())
    assert abs(wrong.first_order_log_correction - analytic.first_order_log_correction) > 1.0e-5


def test_asymmetric_bucket_schedule_is_consumed_in_calendar_time():
    """A chronological-tau bucket lookup must visibly reverse the schedule."""

    expiry = 2.0
    schedule = Schedule(
        alpha=np.asarray([0.008, 0.017, 0.011]),
        beta=np.asarray([-0.06, 0.14, -0.23]),
        epsilon=np.asarray([0.09, 0.24, 0.13]),
        knot_times=np.asarray([0.35, 1.25]),
    )
    coefficients = prepare_coefficients(
        swap=SwapSpec("2Yx5Y", expiry, 5.0),
        curve=Curve(0.025),
        structural=StructuralParameters(),
        schedule=schedule,
        steps_per_year=40,
    )
    tau = np.asarray([0.1, 0.8, 1.8])
    calendar_time = expiry - tau
    expected = (
        np.asarray([0.011, 0.017, 0.008]),
        np.asarray([-0.23, 0.14, -0.06]),
        np.asarray([0.13, 0.24, 0.09]),
    )
    wrong_order = schedule.values_at(tau)
    for name, expected_values, wrong_values in zip(
        ("alpha", "beta", "epsilon"),
        expected,
        wrong_order,
        strict=True,
    ):
        observed = np.asarray(
            [coefficients.at(time)[name] for time in calendar_time]
        )
        np.testing.assert_array_equal(observed, expected_values)
        assert not np.array_equal(observed, wrong_values)

    # Reversing every calendar-time path makes the ODE consume the paths in
    # chronological tau order. The resulting transform must differ materially.
    path_names = (
        "mean_x",
        "mean_y",
        "mean_sigma",
        "alpha",
        "beta",
        "epsilon",
        "log_annuity_x",
        "loading_0",
        "loading_x",
        "loading_y",
        "kappa0",
        "kappa1",
        "kappa2",
    )
    wrongly_ordered = replace(
        coefficients,
        **{
            name: getattr(coefficients, name)[::-1].copy()
            for name in path_names
        },
    )
    phi = -0.5 + 6.0j
    settings = TransformSettings(
        polynomial_degree=6,
        correction_mode="xy",
        relative_tolerance=2.0e-10,
        absolute_tolerance=2.0e-12,
        maximum_step=0.005,
        collect_diagnostics=False,
    )
    correct = solve_transform(coefficients, phi, settings=settings)
    wrong = solve_transform(wrongly_ordered, phi, settings=settings)
    assert abs(
        correct.first_order_log_correction - wrong.first_order_log_correction
    ) > 1.0e-5
