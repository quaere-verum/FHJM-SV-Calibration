from __future__ import annotations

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
    solve_transform_batch,
)
from fhjm_state_dependence.transform.vectorized import solve_transform_grid_rk4


def test_vectorized_rk4_matches_adaptive_oracle_in_both_loading_modes() -> None:
    coefficients = prepare_coefficients(
        swap=SwapSpec("2Yx5Y", 2.0, 5.0),
        curve=Curve(0.025),
        structural=StructuralParameters(0.06, 0.25, 0.40, 1.0, 1.0),
        schedule=Schedule(
            alpha=np.asarray([0.012, 0.014]),
            beta=np.asarray([-0.20, -0.14]),
            epsilon=np.asarray([0.30, 0.24]),
            knot_times=np.asarray([1.0]),
        ),
        steps_per_year=24,
    )
    phi = np.asarray([0.0, -0.5 + 0.5j, -0.5 + 5.0j, -0.5 + 15.0j])
    for mode in ("x", "xy"):
        adaptive = solve_transform_batch(
            coefficients,
            phi,
            settings=TransformSettings(
                polynomial_degree=6,
                correction_mode=mode,
                maximum_step=0.04,
                collect_diagnostics=False,
            ),
        )
        vectorized = solve_transform_grid_rk4(
            coefficients,
            phi,
            correction_mode=mode,
            polynomial_degree=6,
            steps_per_year=192,
        )
        np.testing.assert_allclose(
            vectorized.baseline_log_mgf,
            [value.baseline_log_mgf for value in adaptive],
            rtol=3.0e-7,
            atol=4.0e-10,
        )
        np.testing.assert_allclose(
            vectorized.first_order_log_correction,
            [value.first_order_log_correction for value in adaptive],
            rtol=4.0e-6,
            atol=3.0e-10,
        )


def test_vectorized_rk4_preserves_normalization_and_conjugacy() -> None:
    coefficients = prepare_coefficients(
        swap=SwapSpec("1Yx5Y", 1.0, 5.0),
        curve=Curve(0.025),
        structural=StructuralParameters(),
        schedule=Schedule(
            alpha=np.asarray([0.012]),
            beta=np.asarray([-0.20]),
            epsilon=np.asarray([0.30]),
            knot_times=np.asarray([]),
        ),
    )
    phi = np.asarray([0.0, -0.5 + 3.0j, -0.5 - 3.0j])
    result = solve_transform_grid_rk4(coefficients, phi)
    np.testing.assert_allclose(result.baseline_log_mgf[0], 0.0, atol=1.0e-14)
    np.testing.assert_allclose(result.first_order_log_correction[0], 0.0, atol=1.0e-14)
    np.testing.assert_allclose(
        result.baseline_log_mgf[2],
        np.conjugate(result.baseline_log_mgf[1]),
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        result.first_order_log_correction[2],
        np.conjugate(result.first_order_log_correction[1]),
        atol=1.0e-12,
    )
