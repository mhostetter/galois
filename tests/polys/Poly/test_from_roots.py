"""
Test Poly from roots behavior.
"""

import numpy as np
import pytest

import galois

from ._helpers import FIELDS


def test_exceptions():
    GF = galois.GF(2**8)
    roots = [134, 212]
    multiplicities = [1, 2]

    with pytest.raises(TypeError):
        galois.Poly.Roots(134, field=GF)
    with pytest.raises(TypeError):
        galois.Poly.Roots(roots, field="invalid-type")
    with pytest.raises(TypeError):
        galois.Poly.Roots(roots, multiplicities=134, field=GF)

    with pytest.raises(ValueError):
        galois.Poly.Roots(roots, multiplicities=multiplicities + [1], field=GF)


@pytest.mark.parametrize("field", FIELDS)
def test_construction(field):
    a, b = field.Random(), field.Random()
    roots = [a, b]  # p(x) = (x - a)*(x - b)
    degree = 2
    degrees = [2, 1, 0]
    coeffs = [1, -a + -b, (-a) * (-b)]
    nonzero_degrees = [d for d, c in zip(degrees, coeffs) if c > 0]
    nonzero_coeffs = [c for d, c in zip(degrees, coeffs) if c > 0]
    integer = sum(int(c) * field.order**d for d, c in zip(degrees, coeffs))

    p = galois.Poly.Roots(roots, field=field)
    assert isinstance(p, galois.Poly)
    assert p.field is field
    assert p.degree == degree
    assert np.array_equal(p.nonzero_degrees, nonzero_degrees)
    assert np.array_equal(p.nonzero_coeffs, nonzero_coeffs)
    assert np.array_equal(p.degrees, degrees)
    assert np.array_equal(p.coeffs, coeffs)
    assert int(p) == integer

    p = galois.Poly.Roots(field(roots))
    assert isinstance(p, galois.Poly)
    assert p.field is field
    assert p.degree == degree
    assert np.array_equal(p.nonzero_degrees, nonzero_degrees)
    assert np.array_equal(p.nonzero_coeffs, nonzero_coeffs)
    assert np.array_equal(p.degrees, degrees)
    assert np.array_equal(p.coeffs, coeffs)
    assert int(p) == integer


@pytest.mark.parametrize("field", FIELDS)
def test_with_multiplicity(field):
    a = field.Random()
    roots = [a]  # p(x) = (x - a)*(x - a)
    multiplicities = [2]
    degree = 2
    degrees = [2, 1, 0]
    coeffs = [1, -a + -a, (-a) * (-a)]
    nonzero_degrees = [d for d, c in zip(degrees, coeffs) if c > 0]
    nonzero_coeffs = [c for d, c in zip(degrees, coeffs) if c > 0]
    integer = sum(int(c) * field.order**d for d, c in zip(degrees, coeffs))

    p = galois.Poly.Roots(roots, multiplicities=multiplicities, field=field)
    assert isinstance(p, galois.Poly)
    assert p.field is field
    assert p.degree == degree
    assert np.array_equal(p.nonzero_degrees, nonzero_degrees)
    assert np.array_equal(p.nonzero_coeffs, nonzero_coeffs)
    assert np.array_equal(p.degrees, degrees)
    assert np.array_equal(p.coeffs, coeffs)
    assert int(p) == integer

    p = galois.Poly.Roots(field(roots), multiplicities=multiplicities)
    assert isinstance(p, galois.Poly)
    assert p.field is field
    assert p.degree == degree
    assert np.array_equal(p.nonzero_degrees, nonzero_degrees)
    assert np.array_equal(p.nonzero_coeffs, nonzero_coeffs)
    assert np.array_equal(p.degrees, degrees)
    assert np.array_equal(p.coeffs, coeffs)
    assert int(p) == integer


def test_field_override():
    roots = [1, 0]
    p = galois.Poly.Roots(galois.GF2(roots))
    assert p.field == galois.GF2

    GF = galois.GF(2**8)
    p = galois.Poly.Roots(galois.GF2(roots), field=GF)
    assert p.field == GF
