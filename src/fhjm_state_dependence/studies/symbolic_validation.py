#!/usr/bin/env python3
"""Symbolically verify the exact and log-conjugated first-order reductions.

The script is independent of the numerical implementation.  It checks:

1. the exact equations for f0, gx, gy, g0 after collecting 1, xi and eta;
2. the equivalent equations for p0, px, py after conjugation by exp(A);
3. the absence of xi^2, xi*eta and eta^2 terms at first order.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import sympy as sp

from fhjm_state_dependence._project import project_root


def _zero_dict(values: dict[str, sp.Expr]) -> dict[str, sp.Expr]:
    return {name: sp.simplify(value) for name, value in values.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            project_root()
            / "outputs"
            / "run"
            / "raw"
            / "transform"
            / "symbolic_check.json"
        ),
    )
    args = parser.parse_args()
    v, xi, eta = sp.symbols("v xi eta")
    theta, lam = sp.symbols("theta lambda")
    alpha, beta, eps = sp.symbols("alpha beta epsilon")
    phi, a0, ax, ay = sp.symbols("phi a_0 a_x a_y")
    k0, k1, k2 = sp.symbols("kappa_0 kappa_1 kappa_2")

    rx = sp.Function("r_x")(v)
    ry = sp.Function("r_y")(v)
    sigma = theta + v
    nu2 = beta**2 + eps**2
    bv = k0 - k1 * v - k2 * v**2
    h = ax * xi + ay * eta

    def generator_zero(f: sp.Expr) -> sp.Expr:
        return (
            (eta - lam * xi + rx) * sp.diff(f, xi)
            + (-2 * lam * eta + ry) * sp.diff(f, eta)
            + bv * sp.diff(f, v)
            + sp.Rational(1, 2) * sigma**2 * (
                alpha**2 * sp.diff(f, xi, 2)
                + nu2 * sp.diff(f, v, 2)
                + 2 * alpha * beta * sp.diff(f, xi, v)
            )
            - phi * sigma**2 * a0 * (
                alpha * sp.diff(f, xi) + beta * sp.diff(f, v)
            )
            + sp.Rational(1, 2) * phi**2 * sigma**2 * a0**2 * f
        )

    def generator_one(f: sp.Expr) -> sp.Expr:
        return (
            -phi * sigma**2 * h * (
                alpha * sp.diff(f, xi) + beta * sp.diff(f, v)
            )
            + phi**2 * sigma**2 * a0 * h * f
        )

    # ------------------------------------------------------------------
    # Exact f1 = g0 + gx*xi + gy*eta system.
    # ------------------------------------------------------------------
    f0 = sp.Function("f_0")(v)
    g0 = sp.Function("g_0")(v)
    gx = sp.Function("g_x")(v)
    gy = sp.Function("g_y")(v)
    f1 = g0 + gx * xi + gy * eta
    exact_rhs = sp.expand(generator_zero(f1) + generator_one(f0))

    def Aop(g: sp.Expr) -> sp.Expr:
        return (
            sp.Rational(1, 2) * nu2 * sigma**2 * sp.diff(g, v, 2)
            + (bv - phi * beta * a0 * sigma**2) * sp.diff(g, v)
            + sp.Rational(1, 2) * phi**2 * a0**2 * sigma**2 * g
        )

    exact_expected_x = (
        Aop(gx)
        - lam * gx
        + ax * sigma**2 * (phi**2 * a0 * f0 - phi * beta * sp.diff(f0, v))
    )
    exact_expected_y = (
        Aop(gy)
        - 2 * lam * gy
        + gx
        + ay * sigma**2 * (phi**2 * a0 * f0 - phi * beta * sp.diff(f0, v))
    )
    exact_expected_0 = (
        Aop(g0)
        + (rx - phi * alpha * a0 * sigma**2) * gx
        + ry * gy
        + alpha * beta * sigma**2 * sp.diff(gx, v)
    )
    exact_residuals = _zero_dict(
        {
            "constant": exact_rhs.subs({xi: 0, eta: 0}) - exact_expected_0,
            "xi": sp.diff(exact_rhs, xi).subs({xi: 0, eta: 0}) - exact_expected_x,
            "eta": sp.diff(exact_rhs, eta).subs({xi: 0, eta: 0}) - exact_expected_y,
            "second_xi": sp.diff(exact_rhs, xi, 2),
            "mixed_xi_eta": sp.diff(exact_rhs, xi, eta),
            "second_eta": sp.diff(exact_rhs, eta, 2),
        }
    )

    # ------------------------------------------------------------------
    # Log-conjugated P = p0 + px*xi + py*eta system.
    # ------------------------------------------------------------------
    A = sp.Function("A")(v)
    p0 = sp.Function("p_0")(v)
    px = sp.Function("p_x")(v)
    py = sp.Function("p_y")(v)
    psi = sp.diff(A, v)
    P = p0 + px * xi + py * eta

    conjugated = (
        (eta - lam * xi + rx) * sp.diff(P, xi)
        + (-2 * lam * eta + ry) * sp.diff(P, eta)
        + (bv + nu2 * sigma**2 * psi - phi * beta * a0 * sigma**2)
        * sp.diff(P, v)
        + sp.Rational(1, 2) * alpha**2 * sigma**2 * sp.diff(P, xi, 2)
        + sp.Rational(1, 2) * nu2 * sigma**2 * sp.diff(P, v, 2)
        + alpha * beta * sigma**2 * sp.diff(P, xi, v)
        + (alpha * beta * sigma**2 * psi - phi * alpha * a0 * sigma**2)
        * sp.diff(P, xi)
    )
    source = sigma**2 * h * (phi**2 * a0 - phi * beta * psi)
    log_rhs = sp.expand(conjugated + source)

    chi_v = bv + nu2 * sigma**2 * psi - phi * beta * a0 * sigma**2

    def Dop(g: sp.Expr) -> sp.Expr:
        return (
            sp.Rational(1, 2) * nu2 * sigma**2 * sp.diff(g, v, 2)
            + chi_v * sp.diff(g, v)
        )

    log_expected_x = Dop(px) - lam * px + ax * sigma**2 * (
        phi**2 * a0 - phi * beta * psi
    )
    log_expected_y = Dop(py) - 2 * lam * py + px + ay * sigma**2 * (
        phi**2 * a0 - phi * beta * psi
    )
    log_expected_0 = (
        Dop(p0)
        + (rx + alpha * beta * sigma**2 * psi - phi * alpha * a0 * sigma**2) * px
        + ry * py
        + alpha * beta * sigma**2 * sp.diff(px, v)
    )
    log_residuals = _zero_dict(
        {
            "constant": log_rhs.subs({xi: 0, eta: 0}) - log_expected_0,
            "xi": sp.diff(log_rhs, xi).subs({xi: 0, eta: 0}) - log_expected_x,
            "eta": sp.diff(log_rhs, eta).subs({xi: 0, eta: 0}) - log_expected_y,
            "second_xi": sp.diff(log_rhs, xi, 2),
            "mixed_xi_eta": sp.diff(log_rhs, xi, eta),
            "second_eta": sp.diff(log_rhs, eta, 2),
        }
    )

    # ------------------------------------------------------------------
    # Representative n=2, m=2 check of the formal matrix proposition.
    # Symbolic dimensions cannot be variable, so this verifies every index
    # contraction in a nontrivial square case with fully generic entries.
    # ------------------------------------------------------------------
    z1, z2 = sp.symbols("z_1 z_2")
    z = sp.Matrix([z1, z2])
    K = sp.Matrix(2, 2, sp.symbols("K_11 K_12 K_21 K_22"))
    r = sp.Matrix(sp.symbols("r_1 r_2"))
    G = sp.Matrix(2, 2, sp.symbols("G_11 G_12 G_21 G_22"))
    beta_vector = sp.Matrix(sp.symbols("beta_1 beta_2"))
    epsilon_vector = sp.Matrix(sp.symbols("epsilon_1 epsilon_2"))
    a0_vector = sp.Matrix(sp.symbols("a01 a02"))
    loading_jacobian = sp.Matrix(2, 2, sp.symbols("H_11 H_12 H_21 H_22"))
    multi_nu2 = beta_vector.dot(beta_vector) + epsilon_vector.dot(epsilon_vector)
    multi_g = sp.Matrix([sp.Function("g_1")(v), sp.Function("g_2")(v)])
    multi_g0 = sp.Function("g_0_multi")(v)
    multi_f1 = multi_g0 + multi_g.dot(z)

    def multi_Aop(q: sp.Expr) -> sp.Expr:
        return (
            sp.Rational(1, 2) * multi_nu2 * sigma**2 * sp.diff(q, v, 2)
            + (bv - phi * sigma**2 * a0_vector.dot(beta_vector))
            * sp.diff(q, v)
            + sp.Rational(1, 2) * phi**2 * sigma**2 * a0_vector.dot(a0_vector) * q
        )

    state_gradient = sp.Matrix([sp.diff(multi_f1, z1), sp.diff(multi_f1, z2)])
    multi_rhs = (
        (K * z + r).dot(state_gradient)
        + bv * sp.diff(multi_f1, v)
        + sp.Rational(1, 2) * multi_nu2 * sigma**2 * sp.diff(multi_f1, v, 2)
        + sigma**2 * (G * beta_vector).dot(
            sp.Matrix([sp.diff(multi_f1, z1, v), sp.diff(multi_f1, z2, v)])
        )
        - phi
        * sigma**2
        * (
            (G * a0_vector).dot(state_gradient)
            + a0_vector.dot(beta_vector) * sp.diff(multi_f1, v)
        )
        + sp.Rational(1, 2)
        * phi**2
        * sigma**2
        * a0_vector.dot(a0_vector)
        * multi_f1
    )
    multi_source_vector = sigma**2 * loading_jacobian.T * (
        phi**2 * a0_vector * f0 - phi * beta_vector * sp.diff(f0, v)
    )
    multi_rhs = sp.expand(multi_rhs + z.dot(multi_source_vector))
    multi_expected_vector = sp.Matrix([multi_Aop(value) for value in multi_g]) + K.T * multi_g + multi_source_vector
    multi_expected_zero = (
        multi_Aop(multi_g0)
        + r.dot(multi_g)
        + sigma**2 * (G * beta_vector).dot(multi_g.diff(v))
        - phi * sigma**2 * (G * a0_vector).dot(multi_g)
    )
    multi_direct_residuals = _zero_dict(
        {
            "constant": multi_rhs.subs({z1: 0, z2: 0}) - multi_expected_zero,
            "z1": sp.diff(multi_rhs, z1).subs({z1: 0, z2: 0}) - multi_expected_vector[0],
            "z2": sp.diff(multi_rhs, z2).subs({z1: 0, z2: 0}) - multi_expected_vector[1],
            "z1_squared": sp.diff(multi_rhs, z1, 2),
            "z1_z2": sp.diff(multi_rhs, z1, z2),
            "z2_squared": sp.diff(multi_rhs, z2, 2),
        }
    )

    multi_p = sp.Matrix([sp.Function("p_1")(v), sp.Function("p_2")(v)])
    multi_p0 = sp.Function("p_0_multi")(v)
    multi_chi_v = bv + multi_nu2 * sigma**2 * psi - phi * sigma**2 * a0_vector.dot(beta_vector)

    def multi_Dop(q: sp.Expr) -> sp.Expr:
        return (
            sp.Rational(1, 2) * multi_nu2 * sigma**2 * sp.diff(q, v, 2)
            + multi_chi_v * sp.diff(q, v)
        )

    multi_log_source = sigma**2 * loading_jacobian.T * (
        phi**2 * a0_vector - phi * beta_vector * psi
    )
    multi_log_expected_vector = sp.Matrix([multi_Dop(value) for value in multi_p]) + K.T * multi_p + multi_log_source
    multi_log_expected_zero = (
        multi_Dop(multi_p0)
        + (r + sigma**2 * G * beta_vector * psi - phi * sigma**2 * G * a0_vector).dot(multi_p)
        + sigma**2 * (G * beta_vector).dot(multi_p.diff(v))
    )
    multi_P = multi_p0 + multi_p.dot(z)
    multi_log_rhs = (
        multi_Dop(multi_P)
        + (K * z + r).dot(multi_p)
        + sigma**2 * (G * beta_vector).dot(multi_p.diff(v))
        + sigma**2 * (G * beta_vector).dot(multi_p) * psi
        - phi * sigma**2 * (G * a0_vector).dot(multi_p)
        + z.dot(multi_log_source)
    )
    multi_log_residuals = _zero_dict(
        {
            "constant": multi_log_rhs.subs({z1: 0, z2: 0}) - multi_log_expected_zero,
            "z1": sp.diff(multi_log_rhs, z1) - multi_log_expected_vector[0],
            "z2": sp.diff(multi_log_rhs, z2) - multi_log_expected_vector[1],
            "z1_squared": sp.diff(multi_log_rhs, z1, 2),
            "z1_z2": sp.diff(multi_log_rhs, z1, z2),
            "z2_squared": sp.diff(multi_log_rhs, z2, 2),
        }
    )

    passed = all(
        value == 0
        for value in (
            *exact_residuals.values(),
            *log_residuals.values(),
            *multi_direct_residuals.values(),
            *multi_log_residuals.values(),
        )
    )
    payload = {
        "passed": bool(passed),
        "exact_f_system_residuals": {
            name: str(value) for name, value in exact_residuals.items()
        },
        "log_conjugated_system_residuals": {
            name: str(value) for name, value in log_residuals.items()
        },
        "multidimensional_direct_system_residuals": {
            name: str(value) for name, value in multi_direct_residuals.items()
        },
        "multidimensional_log_system_residuals": {
            name: str(value) for name, value in multi_log_residuals.items()
        },
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
