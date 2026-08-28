"""Small ascending-power polynomial utilities for complex ODE coefficients."""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

ComplexArray = NDArray[np.complex128]


def as_poly(values: object) -> ComplexArray:
    return np.asarray(values, dtype=np.complex128).reshape(-1)


def trim(values: ComplexArray, degree: int) -> ComplexArray:
    result = np.zeros(degree + 1, dtype=np.complex128)
    count = min(result.size, values.size)
    result[:count] = values[:count]
    return result


def add(*polynomials: ComplexArray) -> ComplexArray:
    size = max((p.size for p in polynomials), default=1)
    result = np.zeros(size, dtype=np.complex128)
    for polynomial in polynomials:
        result[: polynomial.size] += polynomial
    return result


def scale(polynomial: ComplexArray, scalar: complex) -> ComplexArray:
    return np.asarray(polynomial, dtype=np.complex128) * scalar


def multiply(left: ComplexArray, right: ComplexArray) -> ComplexArray:
    return np.convolve(
        np.asarray(left, dtype=np.complex128),
        np.asarray(right, dtype=np.complex128),
    )


def derivative(polynomial: ComplexArray, order: int = 1) -> ComplexArray:
    result = np.asarray(polynomial, dtype=np.complex128)
    for _ in range(order):
        if result.size <= 1:
            return np.zeros(1, dtype=np.complex128)
        result = np.arange(1, result.size, dtype=float) * result[1:]
    return np.asarray(result, dtype=np.complex128)


def evaluate(polynomial: ComplexArray, value: complex) -> complex:
    return complex(np.polynomial.polynomial.polyval(value, polynomial))


def tail_norm(polynomial: ComplexArray, degree: int) -> float:
    if polynomial.size <= degree + 1:
        return 0.0
    return float(np.linalg.norm(polynomial[degree + 1 :]))
