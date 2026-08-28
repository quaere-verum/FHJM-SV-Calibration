from __future__ import annotations

import numpy as np

from fhjm_state_dependence.transform.batched_pde import (
    BatchedPDESettings,
    solve_baseline_pde_batch,
    solve_first_variation_pde_batch,
)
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


def fixture():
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
        steps_per_year=8,
    )


def test_batched_baseline_matches_scalar_sparse_oracle() -> None:
    coefficients = fixture()
    arguments = np.asarray([0.0j, -0.5 + 5.0j, -0.5 + 15.0j])
    settings = BatchedPDESettings(
        log_sigma_minimum=-3.5,
        log_sigma_maximum=1.7,
        spatial_points=81,
        time_steps_per_year=16,
    )
    batched = solve_baseline_pde_batch(coefficients, arguments, settings=settings)
    scalar = np.asarray(
        [
            solve_pde_oracle(
                coefficients,
                argument,
                settings=PDEOracleSettings(
                    log_sigma_minimum=settings.log_sigma_minimum,
                    log_sigma_maximum=settings.log_sigma_maximum,
                    spatial_points=settings.spatial_points,
                    time_steps_per_year=settings.time_steps_per_year,
                ),
            ).baseline_mgf
            for argument in arguments
        ]
    )
    np.testing.assert_allclose(batched.baseline_mgf, scalar, rtol=2.0e-12, atol=2.0e-12)
    assert abs(batched.baseline_mgf[0] - 1.0) < 1.0e-13


def test_batched_baseline_preserves_conjugacy() -> None:
    coefficients = fixture()
    result = solve_baseline_pde_batch(
        coefficients,
        np.asarray([-0.5 + 11.0j, -0.5 - 11.0j]),
        settings=BatchedPDESettings(spatial_points=81, time_steps_per_year=16),
    )
    np.testing.assert_allclose(
        result.baseline_mgf[0],
        np.conj(result.baseline_mgf[1]),
        rtol=2.0e-12,
        atol=2.0e-12,
    )


def test_batched_first_variation_matches_scalar_sparse_oracle() -> None:
    coefficients = fixture()
    arguments = np.asarray([0.0j, -0.5 + 5.0j, -0.5 + 15.0j])
    settings = BatchedPDESettings(
        log_sigma_minimum=-3.5,
        log_sigma_maximum=1.7,
        spatial_points=81,
        time_steps_per_year=16,
        correction_mode="xy",
    )
    batched = solve_first_variation_pde_batch(
        coefficients,
        arguments,
        settings=settings,
    )
    scalar_results = [
        solve_pde_oracle(
            coefficients,
            argument,
            settings=PDEOracleSettings(
                log_sigma_minimum=settings.log_sigma_minimum,
                log_sigma_maximum=settings.log_sigma_maximum,
                spatial_points=settings.spatial_points,
                time_steps_per_year=settings.time_steps_per_year,
                correction_mode=settings.correction_mode,
            ),
        )
        for argument in arguments
    ]
    np.testing.assert_allclose(
        batched.baseline_mgf,
        [result.baseline_mgf for result in scalar_results],
        rtol=3.0e-12,
        atol=3.0e-12,
    )
    np.testing.assert_allclose(
        batched.derivative_mgf,
        [result.derivative_mgf for result in scalar_results],
        rtol=3.0e-12,
        atol=3.0e-12,
    )
    assert abs(batched.derivative_mgf[0]) < 2.0e-13
