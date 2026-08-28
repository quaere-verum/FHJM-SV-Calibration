"""Transparent fixed double-exponential Fourier inversion for call prices."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr


@dataclass(frozen=True)
class FourierGrid:
    damping: float = 0.5
    transformed_step: float = 0.10
    negative_nodes: int = 35
    positive_nodes: int = 24

    def __post_init__(self) -> None:
        if not 0.0 < self.damping < 1.0:
            raise ValueError("damping must lie in (0,1).")
        if self.transformed_step <= 0.0:
            raise ValueError("transformed_step must be positive.")
        if self.negative_nodes < 2 or self.positive_nodes < 2:
            raise ValueError("Tail node counts must be at least two.")

    def nodes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        indices = np.arange(-self.negative_nodes, self.positive_nodes + 1)
        transformed = self.transformed_step * indices
        half_pi = 0.5 * np.pi
        frequency = np.exp(half_pi * np.sinh(transformed))
        jacobian = half_pi * np.cosh(transformed) * frequency
        phi = -self.damping + 1j * frequency
        weights = self.transformed_step * jacobian
        return transformed, phi.astype(np.complex128), weights


def fourier_call_prices(
    *,
    forward: float,
    strikes: np.ndarray,
    mgf_values: np.ndarray,
    phi: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    strikes = np.asarray(strikes, dtype=float)
    mgf = np.asarray(mgf_values, dtype=np.complex128)
    arguments = np.asarray(phi, dtype=np.complex128)
    quadrature_weights = np.asarray(weights, dtype=float)
    if mgf.shape != arguments.shape or quadrature_weights.shape != arguments.shape:
        raise ValueError("MGF values, arguments, and weights must align.")
    exponent = arguments[:, None] * (strikes[None, :] - float(forward))
    integrand = np.real(
        np.exp(exponent) * mgf[:, None] / (np.pi * arguments[:, None] ** 2)
    )
    return np.sum(quadrature_weights[:, None] * integrand, axis=0)


def characteristic_call_prices(
    *,
    forward: float,
    strikes: np.ndarray,
    characteristic_values: np.ndarray,
    frequencies: np.ndarray,
    weights: np.ndarray,
    minimum_frequency: float = 1.0e-3,
) -> np.ndarray:
    """Invert calls without a positive exponential-moment assumption.

    For ``X = S_T - S_0`` with zero mean, the identity

    ``E[(X-z)^+] = -z/2 + pi^-1 integral (1-Re[e^-iuz chi(u)])/u^2 du``

    uses only the characteristic function ``chi(u)=E[exp(iuX)]``.  Very small
    double-exponential nodes are omitted to avoid subtractive cancellation;
    callers must check sensitivity to ``minimum_frequency``.
    """

    arguments = np.asarray(frequencies, dtype=float)
    characteristic = np.asarray(characteristic_values, dtype=np.complex128)
    quadrature_weights = np.asarray(weights, dtype=float)
    if not (
        arguments.shape == characteristic.shape == quadrature_weights.shape
    ):
        raise ValueError("Characteristic values, frequencies, and weights must align")
    if minimum_frequency <= 0.0:
        raise ValueError("minimum_frequency must be positive")
    retained = arguments >= minimum_frequency
    if not np.any(retained):
        raise ValueError("No quadrature frequencies exceed minimum_frequency")
    frequency = arguments[retained]
    strike_offset = np.asarray(strikes, dtype=float) - float(forward)
    phase = np.exp(-1j * frequency[:, None] * strike_offset[None, :])
    integrand = (
        1.0 - np.real(phase * characteristic[retained, None])
    ) / frequency[:, None] ** 2
    low_frequency = np.sum(quadrature_weights[~retained]) * integrand[0] / np.pi
    universal_tail = _double_exponential_universal_tail(arguments) / np.pi
    return -0.5 * strike_offset + low_frequency + universal_tail + np.sum(
        quadrature_weights[retained, None] * integrand,
        axis=0,
    ) / np.pi


def characteristic_call_price_derivative(
    *,
    forward: float,
    strikes: np.ndarray,
    derivative_mgf: np.ndarray,
    frequencies: np.ndarray,
    weights: np.ndarray,
    minimum_frequency: float = 1.0e-3,
    derivative_mean: float = 0.0,
) -> np.ndarray:
    """Invert the first variation from ``M1(-iu)`` on the real contour.

    ``derivative_mean`` is ``E[H]`` for ``X_gamma=X+gamma H``.  It is zero for
    the frozen-drift state-loading stochastic integral, but is explicit here so
    the inversion identity remains correct for general validation controls.
    """

    arguments = np.asarray(frequencies, dtype=float)
    derivative = np.asarray(derivative_mgf, dtype=np.complex128)
    quadrature_weights = np.asarray(weights, dtype=float)
    if not (arguments.shape == derivative.shape == quadrature_weights.shape):
        raise ValueError("Derivative values, frequencies, and weights must align")
    if minimum_frequency <= 0.0:
        raise ValueError("minimum_frequency must be positive")
    retained = arguments >= minimum_frequency
    if not np.any(retained):
        raise ValueError("No quadrature frequencies exceed minimum_frequency")
    frequency = arguments[retained]
    strike_offset = np.asarray(strikes, dtype=float) - float(forward)
    phase = np.exp(-1j * frequency[:, None] * strike_offset[None, :])
    integrand = np.imag(
        -1j * phase * derivative[retained, None]
    ) / frequency[:, None] ** 2
    low_frequency = np.sum(quadrature_weights[~retained]) * integrand[0] / np.pi
    return 0.5 * float(derivative_mean) + low_frequency + np.sum(
        quadrature_weights[retained, None] * integrand,
        axis=0,
    ) / np.pi


def _double_exponential_universal_tail(frequencies: np.ndarray) -> float:
    """Continue the DE trapezoid for the asymptotic call integrand ``1/u^2``."""

    arguments = np.asarray(frequencies, dtype=float)
    if arguments.ndim != 1 or arguments.size < 2 or np.any(arguments <= 0.0):
        raise ValueError("At least two positive frequencies are required")
    half_pi = 0.5 * np.pi
    transformed = np.arcsinh(np.log(arguments[-2:]) / half_pi)
    step = float(transformed[1] - transformed[0])
    if step <= 0.0:
        raise ValueError("Frequencies must be strictly increasing")
    tail = 0.0
    for extension in range(1, 101):
        node = transformed[1] + extension * step
        log_frequency = half_pi * np.sinh(node)
        log_term = np.log(step * half_pi * np.cosh(node)) - log_frequency
        term = float(np.exp(log_term))
        tail += term
        if term < 1.0e-16:
            return tail
    raise FloatingPointError("Universal DE tail did not converge")


def bachelier_call_price(
    forward: float, strikes: np.ndarray, expiry: float, normal_volatility: float
) -> np.ndarray:
    k = np.asarray(strikes, dtype=float)
    standard_deviation = max(normal_volatility * np.sqrt(expiry), 1.0e-16)
    d = (forward - k) / standard_deviation
    return (forward - k) * ndtr(d) + standard_deviation * np.exp(-0.5 * d * d) / np.sqrt(2.0 * np.pi)


def gaussian_mgf(phi: np.ndarray, variance: float) -> np.ndarray:
    return np.exp(0.5 * np.asarray(phi, dtype=np.complex128) ** 2 * variance)
