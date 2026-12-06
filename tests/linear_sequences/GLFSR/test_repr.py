"""
Test Galois LFSR the repr() representation.
"""

import pytest

import galois


def test_exceptions():
    lfsr = galois.GLFSR(galois.primitive_poly(7, 4).reverse())

    with pytest.raises(TypeError):
        lfsr.__repr__(None)


def test_repr():
    c = galois.primitive_poly(7, 4)
    lfsr = galois.GLFSR(c.reverse())
    assert repr(lfsr) == "<Galois LFSR: f(x) = 1 + x^2 + 3x^3 + 5x^4 over GF(7)>"
