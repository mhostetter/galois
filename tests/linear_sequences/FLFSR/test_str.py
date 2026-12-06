"""
Test Fibonacci LFSR the str() representation.
"""

import pytest

import galois


def test_exceptions():
    lfsr = galois.FLFSR(galois.primitive_poly(7, 4).reverse())

    with pytest.raises(TypeError):
        lfsr.__str__(None)


def test_str():
    c = galois.primitive_poly(7, 4)
    lfsr = galois.FLFSR(c.reverse())
    assert (
        str(lfsr)
        == "Fibonacci LFSR:\n  field: GF(7)\n  feedback_poly: 1 + x^2 + 3x^3 + 5x^4\n  characteristic_poly: x^4 + x^2 + 3x + 5\n  taps: [0 6 4 2]\n  order: 4\n  state: [1 1 1 1]\n  initial_state: [1 1 1 1]"
    )
