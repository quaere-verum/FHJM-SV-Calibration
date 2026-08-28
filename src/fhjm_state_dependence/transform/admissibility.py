"""Transform, density, and strike-shape admissibility diagnostics."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


@dataclass(frozen=True)
class AdmissibilityDiagnostics:
    density_mass: float
    density_mean: float
    density_minimum: float
    negative_density_mass: float
    call_minimum: float
    maximum_call_increase: float
    minimum_call_convexity: float
    deep_in_the_money_error: float
    deep_out_of_the_money_value: float

    def to_dict(self) -> dict[str, float]:
        return {key: float(value) for key, value in asdict(self).items()}


def invert_characteristic_density(
    *,
    increments: ArrayLike,
    frequencies: ArrayLike,
    characteristic_values: ArrayLike,
) -> FloatArray:
    """Invert a characteristic function sampled on a uniform positive grid.

    The convention is ``chi(u)=E[exp(i*u*X)]``.  Trapezoidal integration of
    ``Re(exp(-i*u*x)*chi(u))/pi`` is used over the supplied finite interval.
    The characteristic-function tail at the last frequency must be reported
    alongside the result so truncation ringing is not mistaken for a model
    defect.
    """

    x = np.asarray(increments, dtype=float)
    u = np.asarray(frequencies, dtype=float)
    chi = np.asarray(characteristic_values, dtype=np.complex128)
    if x.ndim != 1 or x.size < 3 or np.any(np.diff(x) <= 0.0):
        raise ValueError("increments must be a strictly increasing vector")
    if u.ndim != 1 or u.size < 3 or np.any(np.diff(u) <= 0.0):
        raise ValueError("frequencies must be a strictly increasing vector")
    if u[0] != 0.0:
        raise ValueError("frequencies must start at zero")
    if chi.shape != u.shape:
        raise ValueError("characteristic_values must align with frequencies")
    spacing = np.diff(u)
    if not np.allclose(spacing, spacing[0], rtol=2.0e-13, atol=2.0e-15):
        raise ValueError("frequencies must be uniform")
    weights = np.full_like(u, spacing[0])
    weights[[0, -1]] *= 0.5
    oscillatory = np.exp(-1j * u[:, None] * x[None, :]) * chi[:, None]
    return np.sum(weights[:, None] * np.real(oscillatory), axis=0) / np.pi


def call_prices_from_density(
    *, forward: float, strikes: ArrayLike, increments: ArrayLike, density: ArrayLike
) -> FloatArray:
    """Integrate normalized payer calls from an increment density."""

    strikes_array = np.asarray(strikes, dtype=float)
    x = np.asarray(increments, dtype=float)
    probability_density = np.asarray(density, dtype=float)
    if x.ndim != 1 or probability_density.shape != x.shape:
        raise ValueError("increments and density must be aligned vectors")
    payoff = np.maximum(float(forward) + x[:, None] - strikes_array[None, :], 0.0)
    return np.trapezoid(payoff * probability_density[:, None], x, axis=0)


def audit_density_and_calls(
    *,
    forward: float,
    strikes: ArrayLike,
    increments: ArrayLike,
    density: ArrayLike,
) -> tuple[AdmissibilityDiagnostics, FloatArray]:
    """Measure density and no-arbitrage diagnostics without clipping values."""

    strikes_array = np.asarray(strikes, dtype=float)
    x = np.asarray(increments, dtype=float)
    probability_density = np.asarray(density, dtype=float)
    if strikes_array.ndim != 1 or strikes_array.size < 3:
        raise ValueError("strikes must contain at least three values")
    strike_steps = np.diff(strikes_array)
    if np.any(strike_steps <= 0.0) or not np.allclose(
        strike_steps, strike_steps[0], rtol=2.0e-12, atol=2.0e-15
    ):
        raise ValueError("strikes must form a strictly increasing uniform grid")
    if probability_density.shape != x.shape:
        raise ValueError("density must align with increments")

    calls = call_prices_from_density(
        forward=forward,
        strikes=strikes_array,
        increments=x,
        density=probability_density,
    )
    first_difference = np.diff(calls)
    second_difference = np.diff(calls, n=2) / (strike_steps[0] ** 2)
    negative_part = np.minimum(probability_density, 0.0)
    diagnostics = AdmissibilityDiagnostics(
        density_mass=float(np.trapezoid(probability_density, x)),
        density_mean=float(np.trapezoid(x * probability_density, x)),
        density_minimum=float(np.min(probability_density)),
        negative_density_mass=float(-np.trapezoid(negative_part, x)),
        call_minimum=float(np.min(calls)),
        maximum_call_increase=float(np.max(first_difference)),
        minimum_call_convexity=float(np.min(second_difference)),
        deep_in_the_money_error=float(
            calls[0] - (float(forward) - float(strikes_array[0]))
        ),
        deep_out_of_the_money_value=float(calls[-1]),
    )
    return diagnostics, calls
