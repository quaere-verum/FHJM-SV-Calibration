import numpy as np

from fhjm_state_dependence.calibration.model import Curve


def test_piecewise_linear_zero_curve_is_reproducible_and_admissible():
    curve = Curve(
        node_times=(0.0, 1.0, 5.0, 10.0),
        node_zero_rates=(0.018, 0.020, 0.024, 0.027),
    )
    maturities = np.asarray([0.0, 0.5, 1.0, 3.0, 10.0, 20.0])
    expected_zeros = np.asarray([0.018, 0.019, 0.020, 0.022, 0.027, 0.027])
    np.testing.assert_allclose(curve.zero_rate(maturities), expected_zeros)
    np.testing.assert_allclose(
        curve.discount(maturities),
        np.exp(-maturities * expected_zeros),
    )
    assert np.all(curve.discount(maturities) > 0.0)
    assert np.all(np.isfinite(curve.instantaneous_forward(maturities)))


def test_flat_curve_node_free_path_is_unchanged():
    maturities = np.linspace(0.0, 30.0, 61)
    curve = Curve(0.025)
    np.testing.assert_array_equal(
        curve.discount(maturities),
        np.exp(-0.025 * maturities),
    )


def test_invalid_curve_nodes_are_rejected():
    for times, rates in (
        ((1.0, 2.0), (0.02, 0.03)),
        ((0.0, 1.0), (0.02,)),
        ((0.0, 1.0, 1.0), (0.02, 0.03, 0.04)),
    ):
        try:
            Curve(node_times=times, node_zero_rates=rates)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid curve nodes were accepted")
