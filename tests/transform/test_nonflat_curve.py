import numpy as np

from fhjm_state_dependence.transform.model import Curve


def test_transform_curve_matches_piecewise_linear_zero_definition():
    curve = Curve(
        node_times=(0.0, 2.0, 10.0),
        node_zero_rates=(0.018, 0.0215, 0.027),
    )
    maturities = np.asarray([0.0, 1.0, 2.0, 6.0, 10.0, 20.0])
    expected = np.interp(
        maturities,
        np.asarray(curve.node_times),
        np.asarray(curve.node_zero_rates),
    )
    np.testing.assert_allclose(curve.zero_rate(maturities), expected)
    np.testing.assert_allclose(
        curve.discount(maturities),
        np.exp(-maturities * expected),
    )
