import numpy as np

from fhjm_state_dependence.calibration.calibration import (
    PanelPricer,
    ParameterCodec,
    _svd,
    build_instruments,
    calibrate,
)
from fhjm_state_dependence.calibration.model import (
    Curve,
    Schedule,
    StructuralParameters,
    SwapSpec,
    simulate_projected_swap_rate,
    sobol_normals,
    swap_quantities,
)


def test_swap_derivatives():
    c = Curve(0.025)
    s = SwapSpec("5x10", 5, 10)
    x = 0.01
    y = 0.0002
    h = 1e-5
    q = swap_quantities(
        time=2, x=np.asarray(x), y=np.asarray(y), swap=s, curve=c, mean_reversion=0.06
    )
    xp = swap_quantities(
        time=2,
        x=np.asarray(x + h),
        y=np.asarray(y),
        swap=s,
        curve=c,
        mean_reversion=0.06,
    )
    xm = swap_quantities(
        time=2,
        x=np.asarray(x - h),
        y=np.asarray(y),
        swap=s,
        curve=c,
        mean_reversion=0.06,
    )
    yp = swap_quantities(
        time=2,
        x=np.asarray(x),
        y=np.asarray(y + h),
        swap=s,
        curve=c,
        mean_reversion=0.06,
    )
    ym = swap_quantities(
        time=2,
        x=np.asarray(x),
        y=np.asarray(y - h),
        swap=s,
        curve=c,
        mean_reversion=0.06,
    )
    assert np.isclose(q.swap_rate_x, (xp.swap_rate - xm.swap_rate) / (2 * h), rtol=1e-7)
    assert np.isclose(
        q.swap_rate_xx, (xp.swap_rate_x - xm.swap_rate_x) / (2 * h), rtol=1e-6
    )
    assert np.isclose(
        q.swap_rate_xy, (yp.swap_rate_x - ym.swap_rate_x) / (2 * h), rtol=1e-6
    )


def test_loading_hessian_improves_local_taylor_approximation():
    c = Curve(0.025)
    st = StructuralParameters()
    s = SwapSpec("2x5", 2, 5)
    schedule = Schedule(
        np.array([0.012]), np.array([-0.2]), np.array([0.3]), np.array([])
    )
    times = np.linspace(0, 2, 17)
    from fhjm_state_dependence.calibration.model import deterministic_coefficient_path

    det = deterministic_coefficient_path(
        swap=s, curve=c, structural=st, schedule=schedule, times=times
    )
    i = 8
    dx = 2e-3
    dy = 1e-4
    exact = 0.012 * float(
        swap_quantities(
            time=times[i],
            x=np.asarray(det.mean_x[i] + dx),
            y=np.asarray(det.mean_y[i] + dy),
            swap=s,
            curve=c,
            mean_reversion=st.rate_mean_reversion,
        ).swap_rate_x
    )
    linear = det.loading[i] + det.loading_x[i] * dx + det.loading_y[i] * dy
    quadratic = linear + 0.5 * (
        det.loading_xx[i] * dx * dx
        + 2 * det.loading_xy[i] * dx * dy
        + det.loading_yy[i] * dy * dy
    )
    assert abs(quadratic - exact) < abs(linear - exact)


def test_loading_hessian_vector_matches_scaled_finite_differences():
    curve = Curve(0.025)
    structural = StructuralParameters()
    swap = SwapSpec("5x10", 5, 10)
    schedule = Schedule(
        np.array([0.012]),
        np.array([-0.2]),
        np.array([0.3]),
        np.array([]),
    )
    times = np.linspace(0.0, 5.0, 41)
    from fhjm_state_dependence.calibration.model import deterministic_coefficient_path

    coefficients = deterministic_coefficient_path(
        swap=swap,
        curve=curve,
        structural=structural,
        schedule=schedule,
        times=times,
    )
    cases = (
        (8, np.asarray([0.01, 0.001])),
        (24, np.asarray([0.01, 0.001])),
        (36, np.asarray([-0.008, 0.0015])),
    )
    for index, direction in cases:
        hessian_direction = (
            coefficients.loading_xx[index] * direction[0] ** 2
            + 2.0
            * coefficients.loading_xy[index]
            * direction[0]
            * direction[1]
            + coefficients.loading_yy[index] * direction[1] ** 2
        )

        def loading(
            step: float,
            *,
            index: int = index,
            direction: np.ndarray = direction,
        ) -> float:
            quantities = swap_quantities(
                time=times[index],
                x=np.asarray(coefficients.mean_x[index] + step * direction[0]),
                y=np.asarray(coefficients.mean_y[index] + step * direction[1]),
                swap=swap,
                curve=curve,
                mean_reversion=structural.rate_mean_reversion,
            )
            return float(schedule.alpha[0] * quantities.swap_rate_x)

        center = loading(0.0)
        step_sizes = (0.20, 0.10, 0.05)
        estimates = np.asarray(
            [
                (loading(step) - 2.0 * center + loading(-step)) / step**2
                for step in step_sizes
            ]
        )
        errors = np.abs(estimates - hessian_direction)
        assert errors[2] < errors[1] < errors[0]
        np.testing.assert_allclose(
            estimates[-1],
            hessian_direction,
            rtol=2.0e-4,
            atol=2.0e-12,
        )


def test_coefficient_energy_decomposition_retains_cross_term():
    curve = Curve(0.025)
    structural = StructuralParameters()
    swap = SwapSpec("1x5", 1, 5)
    schedule = Schedule(
        np.array([0.012]), np.array([-0.2]), np.array([0.3]), np.array([])
    )
    z0, z1 = sobol_normals(path_count=256, step_count=16, seed=31)
    simulation = simulate_projected_swap_rate(
        swap=swap,
        curve=curve,
        structural=structural,
        schedule=schedule,
        time_grid=np.linspace(0.0, 1.0, 17),
        normal_rate=z0,
        normal_orthogonal=z1,
        loading_mode="exact",
        collect_coefficient_statistics=True,
    )
    statistics = simulation.coefficient_statistics
    np.testing.assert_allclose(
        statistics["linear_increment_energy"],
        statistics["x_increment_energy"]
        + statistics["y_increment_energy"]
        + statistics["xy_increment_cross_energy"],
        rtol=2.0e-14,
        atol=1.0e-30,
    )
    assert statistics["exact_loading_energy"] > 0.0
    assert statistics["quadratic_error_energy"] < statistics["linear_xy_error_energy"]


def test_svd_reports_parameter_space_singular_vectors():
    jacobian = np.asarray(
        [
            [2.0, -1.0, 0.5],
            [0.5, 1.5, -0.25],
            [-1.0, 0.25, 1.0],
            [0.75, 0.5, 0.1],
        ]
    )
    singular_values, condition, rank, right_vectors = _svd(jacobian)
    np.testing.assert_allclose(
        right_vectors @ right_vectors.T,
        np.eye(3),
        atol=2.0e-15,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        [np.linalg.norm(jacobian @ vector) for vector in right_vectors],
        singular_values,
        atol=2.0e-15,
        rtol=2.0e-15,
    )
    assert rank == 3
    assert condition == singular_values[0] / singular_values[-1]


def test_linear_improves_small_synthetic_fit():
    c = Curve(0.025)
    st = StructuralParameters(0.06, 0.25, 0.4, 1, 1)
    truth = Schedule(np.array([0.012]), np.array([-0.2]), np.array([0.3]), np.array([]))
    swaps = (SwapSpec("1x5", 1, 5), SwapSpec("5x10", 5, 10))
    ins = build_instruments(
        swaps=swaps,
        curve=c,
        structural=st,
        true_schedule=truth,
        steps_per_year=4,
        train_paths=256,
        validation_paths=512,
        seed=17,
        train_moneyness=np.array([-1, 0, 1]),
        holdout_moneyness=np.array([-1.5, -0.5, 0.5, 1.5]),
    )
    pr = PanelPricer(ins, c, st)
    target = pr.surface(truth, "exact", "exact", "train", "train")
    codec = ParameterCodec(1)
    u = codec.encode(truth)
    a = calibrate(
        pricer=pr,
        target=target,
        codec=codec,
        knots=np.array([]),
        mode="constant",
        start=u,
        max_nfev=30,
    )
    b = calibrate(
        pricer=pr,
        target=target,
        codec=codec,
        knots=np.array([]),
        mode="linear_xy",
        start=u,
        max_nfev=30,
    )
    assert b.fit_rmse_bp < a.fit_rmse_bp
