"""
Test Fibonacci LFSR the repr() representation.
"""

import pytest

import galois


def test_exceptions():
    lfsr = galois.FLFSR(galois.primitive_poly(7, 4).reverse())

    with pytest.raises(TypeError):
        lfsr.__repr__(None)


def test_repr():
    c = galois.primitive_poly(7, 4)
    lfsr = galois.FLFSR(c.reverse())
    assert repr(lfsr) == "<Fibonacci LFSR: f(x) = 1 + x^2 + 3x^3 + 5x^4 over GF(7)>"
