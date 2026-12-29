"""
Test Poly coefficients behavior.
"""

import numpy as np
import pytest

import galois


def test_exceptions():
    GF = galois.GF(7)
    p = galois.Poly([3, 0, 5, 2], field=GF)

    with pytest.raises(TypeError):
        p.coefficients(8.0)
    with pytest.raises(TypeError):
        p.coefficients(order=1)

    with pytest.raises(ValueError):
        p.coefficients(3)
    with pytest.raises(ValueError):
        p.coefficients(order="ascending")


def test_values():
    GF = galois.GF(7)
    p = galois.Poly([3, 0, 5, 2], field=GF)
    assert np.array_equal(p.coefficients(), p.coeffs)

    coeffs = p.coefficients()
    assert np.array_equal(coeffs, [3, 0, 5, 2])
    assert type(coeffs) is GF

    coeffs = p.coefficients(order="asc")
    assert np.array_equal(coeffs, [2, 5, 0, 3])
    assert type(coeffs) is GF

    coeffs = p.coefficients(6)
    assert np.array_equal(coeffs, [0, 0, 3, 0, 5, 2])
    assert type(coeffs) is GF

    coeffs = p.coefficients(6, order="asc")
    assert np.array_equal(coeffs, [2, 5, 0, 3, 0, 0])
    assert type(coeffs) is GF


def test_read_only():
    GF = galois.GF(7)
    coeffs = [5, 0, 0, 4, 2, 0, 3]
    p = galois.Poly(coeffs, field=GF)
    assert np.array_equal(p.coeffs, coeffs)
    p.coeffs[-1] = 0
    assert np.array_equal(p.coeffs, coeffs)

    coeffs = [1, 0, 0, 1, 1, 0, 1]
    p = galois.Poly(coeffs)
    assert np.array_equal(p.coeffs, coeffs)
    p.coeffs[-1] = 0
    assert np.array_equal(p.coeffs, coeffs)
