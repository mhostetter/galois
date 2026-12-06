"""
Test galois.primitive_poly().
"""

import pytest

import galois

from .test_vectors.luts.primitive_polys import PRIMITIVE_POLYS


def test_exceptions():
    with pytest.raises(TypeError):
        galois.primitive_poly(2.0, 3)
    with pytest.raises(TypeError):
        galois.primitive_poly(2, 3.0)
    with pytest.raises(TypeError):
        galois.primitive_poly(2, 3, terms=2.0)

    with pytest.raises(ValueError):
        galois.primitive_poly(2**2 * 3**2, 3)
    with pytest.raises(ValueError):
        galois.primitive_poly(2, 0)
    with pytest.raises(ValueError):
        galois.primitive_poly(2, 3, terms=6)
    with pytest.raises(ValueError):
        galois.primitive_poly(2, 3, terms="invalid-argument")
    with pytest.raises(ValueError):
        galois.primitive_poly(2, 3, method="invalid-argument")


@pytest.mark.parametrize("order,degree,polys", PRIMITIVE_POLYS)
def test_minimum(order, degree, polys):
    assert galois.primitive_poly(order, degree).coeffs.tolist() == polys[0]


@pytest.mark.parametrize("order,degree,polys", PRIMITIVE_POLYS)
def test_maximum(order, degree, polys):
    assert galois.primitive_poly(order, degree, method="max").coeffs.tolist() == polys[-1]


@pytest.mark.parametrize("order,degree,polys", PRIMITIVE_POLYS)
def test_random(order, degree, polys):
    assert galois.primitive_poly(order, degree, method="random").coeffs.tolist() in polys
