"""
Test Poly from degrees behavior.
"""

import numpy as np
import pytest

import galois

from ._helpers import FIELDS


def test_exceptions():
    GF = galois.GF(3)
    degrees = [5, 3, 0]
    coeffs = [1, 2, 1]

    with pytest.raises(TypeError):
        galois.Poly.Degrees("invalid-type", coeffs=coeffs, field=GF)
    with pytest.raises(TypeError):
        galois.Poly.Degrees(degrees, coeffs="invalid-type", field=GF)
    with pytest.raises(TypeError):
        galois.Poly.Degrees(degrees, coeffs=coeffs, field=type(galois.Array))

    with pytest.raises(ValueError):
        galois.Poly.Degrees(np.atleast_2d(degrees), coeffs=coeffs, field=GF)
    with pytest.raises(ValueError):
        galois.Poly.Degrees([5, 1, 1, 0], coeffs=[1, 2, 2, 1], field=GF)
    with pytest.raises(ValueError):
        galois.Poly.Degrees([5, -3, 0], coeffs=coeffs, field=GF)
    with pytest.raises(ValueError):
        galois.Poly.Degrees(degrees, coeffs=np.atleast_2d(coeffs), field=GF)
    with pytest.raises(ValueError):
        galois.Poly.Degrees([7] + degrees, coeffs=coeffs, field=GF)


@pytest.mark.parametrize("field", FIELDS)
def test_construction(field):
    # Corresponds to p(x) = x^2 + 1
    degrees = [2, 0]
    coeffs = [1, 1]

    p = galois.Poly.Degrees(degrees, coeffs, field=field)
    assert isinstance(p, galois.Poly)
    assert p.field is field
    assert p.degree == 2
    assert np.array_equal(p.nonzero_degrees, [2, 0])
    assert np.array_equal(p.nonzero_coeffs, [1, 1])
    assert np.array_equal(p.degrees, [2, 1, 0])
    assert np.array_equal(p.coeffs, [1, 0, 1])
    assert int(p) == field.order**2 + 1
    assert str(p) == "x^2 + 1"

    p = galois.Poly.Degrees(degrees, field(coeffs))
    assert isinstance(p, galois.Poly)
    assert p.field is field
    assert p.degree == 2
    assert np.array_equal(p.nonzero_degrees, [2, 0])
    assert np.array_equal(p.nonzero_coeffs, [1, 1])
    assert np.array_equal(p.degrees, [2, 1, 0])
    assert np.array_equal(p.coeffs, [1, 0, 1])
    assert int(p) == field.order**2 + 1
    assert str(p) == "x^2 + 1"


@pytest.mark.parametrize("field", FIELDS)
def test_empty(field):
    p = galois.Poly.Degrees([], field=field)
    assert p == galois.Poly([0], field=field)
    assert p.field is field
    assert p.degree == 0
    assert np.array_equal(p.nonzero_degrees, [])
    assert np.array_equal(p.nonzero_coeffs, [])
    assert np.array_equal(p.degrees, [0])
    assert np.array_equal(p.coeffs, [0])
    assert int(p) == 0
    assert str(p) == "0"
