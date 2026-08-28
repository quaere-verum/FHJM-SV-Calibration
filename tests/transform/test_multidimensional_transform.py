from __future__ import annotations

import numpy as np

from fhjm_state_dependence.transform.analytic_limits import (
    time_dependent_multidimensional_gaussian_limit,
)
from fhjm_state_dependence.transform.model import (
    Curve,
    Schedule,
    StructuralParameters,
    SwapSpec,
    prepare_coefficients,
)
from fhjm_state_dependence.transform.multidimensional import (
    MultidimensionalCoefficientPath,
    MultidimensionalTransformSettings,
    from_scalar_coefficient_path,
    solve_multidimensional_transform,
    solve_multidimensional_transform_batch,
)
from fhjm_state_dependence.transform.transform import TransformSettings, solve_transform


def scalar_fixture():
    return prepare_coefficients(
        swap=SwapSpec("3Yx7Y", 3.0, 7.0),
        curve=Curve(0.025),
        structural=StructuralParameters(0.06, 0.25, 0.40, 1.0, 1.0),
        schedule=Schedule(
            np.asarray([0.012]),
            np.asarray([-0.20]),
            np.asarray([0.30]),
            np.asarray([]),
        ),
        steps_per_year=12,
    )


def test_matrix_reference_agrees_with_scalar_x_and_xy_systems():
    coefficients = scalar_fixture()
    arguments = (-0.5 + 3.0j, -0.5 + 11.0j, 0.2 - 4.0j)
    for include_y, mode in ((False, "x"), (True, "xy")):
        matrix_coefficients = from_scalar_coefficient_path(
            coefficients, include_y_loading=include_y
        )
        scalar_settings = TransformSettings(
            polynomial_degree=6,
            correction_mode=mode,
            relative_tolerance=2.0e-10,
            absolute_tolerance=2.0e-12,
            maximum_step=0.02,
            collect_diagnostics=False,
        )
        matrix_settings = MultidimensionalTransformSettings(
            polynomial_degree=6,
            relative_tolerance=2.0e-10,
            absolute_tolerance=2.0e-12,
            maximum_step=0.02,
        )
        for phi in arguments:
            scalar = solve_transform(coefficients, phi, settings=scalar_settings)
            matrix = solve_multidimensional_transform(
                matrix_coefficients, phi, settings=matrix_settings
            )
            np.testing.assert_allclose(
                matrix.baseline_log_mgf,
                scalar.baseline_log_mgf,
                rtol=1.0e-8,
                atol=1.0e-10,
            )
            np.testing.assert_allclose(
                matrix.first_order_log_correction,
                scalar.first_order_log_correction,
                # The scalar path interpolates primitive paths and forms the
                # centering products at evaluation time; the generic path
                # interpolates the already prepared drift polynomial.  Their
                # knot-refinement difference is far below pricing materiality.
                rtol=2.0e-6,
                atol=1.0e-11,
            )
            np.testing.assert_allclose(
                matrix.terminal_state_coefficients[0],
                scalar.terminal_px_coefficients,
                rtol=2.0e-6,
                atol=1.0e-11,
            )
            np.testing.assert_allclose(
                matrix.terminal_state_coefficients[1],
                scalar.terminal_py_coefficients,
                rtol=2.0e-6,
                atol=1.0e-11,
            )


def matrix_gaussian_fixture() -> MultidimensionalCoefficientPath:
    expiry = 1.8
    times = np.linspace(0.0, expiry, 73)
    scaled = times / expiry
    count = times.size
    state_dimension = 3
    brownian_dimension = 2
    drift = np.zeros((count, state_dimension, state_dimension))
    drift[:, 0, 0] = -0.22 - 0.08 * scaled
    drift[:, 0, 1] = 0.7 + 0.2 * scaled
    drift[:, 1, 1] = -0.47
    drift[:, 1, 2] = -0.15 + 0.05 * scaled
    drift[:, 2, 0] = 0.12 * scaled
    drift[:, 2, 2] = -0.31 - 0.04 * scaled

    diffusion = np.zeros((count, state_dimension, brownian_dimension))
    diffusion[:, 0, 0] = 0.18 + 0.03 * scaled
    diffusion[:, 0, 1] = -0.04 + 0.02 * scaled
    diffusion[:, 1, 0] = 0.07 * (1.0 - scaled)
    diffusion[:, 1, 1] = 0.16 + 0.01 * np.sin(2.0 * np.pi * scaled)
    diffusion[:, 2, 0] = -0.09 + 0.03 * scaled**2
    diffusion[:, 2, 1] = 0.05 + 0.04 * scaled

    swap_loading = np.column_stack(
        (
            0.012 + 0.004 * scaled + 0.001 * np.sin(3.0 * np.pi * scaled),
            -0.006 + 0.003 * scaled**2,
        )
    )
    jacobian = np.zeros((count, brownian_dimension, state_dimension))
    jacobian[:, 0, 0] = -0.08 + 0.02 * scaled
    jacobian[:, 0, 1] = 0.035 * (1.0 - scaled**2)
    jacobian[:, 0, 2] = -0.025 + 0.01 * scaled
    jacobian[:, 1, 0] = 0.045 * scaled
    jacobian[:, 1, 1] = -0.055 + 0.015 * scaled
    jacobian[:, 1, 2] = 0.03 + 0.012 * np.sin(np.pi * scaled)

    volatility = np.full(count, 1.07)
    zeros = np.zeros(count)
    return MultidimensionalCoefficientPath(
        times=times,
        mean_sigma=volatility,
        rate_drift_matrix=drift,
        state_drift_polynomial=np.zeros((count, state_dimension, 3)),
        rate_diffusion_matrix=diffusion,
        volatility_common_loading=np.zeros((count, brownian_dimension)),
        volatility_orthogonal_loading=np.zeros((count, 1)),
        swap_loading=swap_loading,
        swap_loading_jacobian=jacobian,
        kappa0=zeros,
        kappa1=zeros,
        kappa2=zeros,
        theta=volatility[0],
        initial_volatility=volatility[0],
        initial_state=np.zeros(state_dimension),
    )


def test_generic_n3_m2_reference_matches_independent_matrix_gaussian_oracle():
    coefficients = matrix_gaussian_fixture()
    phi = -0.5 + 5.4j
    analytic = time_dependent_multidimensional_gaussian_limit(
        phi=phi,
        times=coefficients.times,
        rate_drift_matrix=coefficients.rate_drift_matrix,
        rate_diffusion_matrix=coefficients.rate_diffusion_matrix,
        swap_loading=coefficients.swap_loading,
        swap_loading_jacobian=coefficients.swap_loading_jacobian,
        volatility=coefficients.mean_sigma,
    )
    numerical = solve_multidimensional_transform(
        coefficients,
        phi,
        settings=MultidimensionalTransformSettings(
            polynomial_degree=6,
            relative_tolerance=2.0e-11,
            absolute_tolerance=2.0e-13,
            maximum_step=0.0025,
        ),
    )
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
    assert abs(analytic.first_order_log_correction) > 1.0e-6


def test_matrix_batch_preserves_normalization_and_conjugacy():
    coefficients = matrix_gaussian_fixture()
    arguments = np.asarray([0.0j, -0.5 + 6.0j, -0.5 - 6.0j])
    results = solve_multidimensional_transform_batch(
        coefficients,
        arguments,
        settings=MultidimensionalTransformSettings(
            polynomial_degree=4,
            maximum_step=0.01,
        ),
    )
    assert abs(results[0].additive_mgf - 1.0) < 1.0e-13
    assert abs(results[0].first_order_log_correction) < 1.0e-13
    np.testing.assert_allclose(
        results[1].additive_mgf,
        np.conj(results[2].additive_mgf),
        rtol=2.0e-9,
        atol=2.0e-11,
    )
