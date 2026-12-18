"""
Test Fibonacci LFSR to_galois_lfsr().
"""

import numpy as np
import pytest

import galois

from .._lfsr import CHARACTERISTIC_POLYS


def test_exceptions():
    lfsr = galois.FLFSR(galois.primitive_poly(7, 4).reverse())

    with pytest.raises(TypeError):
        lfsr.to_galois_lfsr(None)


@pytest.mark.parametrize("c", CHARACTERISTIC_POLYS)
def test_to_galois_lfsr(c):
    fibonacci_lfsr = galois.FLFSR(c.reverse(), state=[1, 2, 3, 4])
    fibonacci_lfsr.step(3)
    state = fibonacci_lfsr.state

    galois_lfsr = fibonacci_lfsr.to_galois_lfsr()

    assert np.array_equal(fibonacci_lfsr.state, state)
    assert galois_lfsr.feedback_poly == fibonacci_lfsr.feedback_poly

    y1 = fibonacci_lfsr.step(100)
    y2 = galois_lfsr.step(100)

    assert np.array_equal(y1, y2)


@pytest.mark.parametrize("order", [2, 3, 2**3, 3**3])
def test_to_galois_lfsr_primitive(order):
    c = galois.primitive_poly(order, 4)

    fibonacci_lfsr = galois.FLFSR(c.reverse())
    galois_lfsr = fibonacci_lfsr.to_galois_lfsr()

    y1 = fibonacci_lfsr.step(100)
    y2 = galois_lfsr.step(100)

    assert np.array_equal(y1, y2)


@pytest.mark.parametrize("order", [2, 3, 2**3, 3**3])
def test_to_galois_lfsr_reducible(order):
    GF = galois.GF(order)
    while True:
        coeffs = GF.Random(5)
        coeffs[0] = 1
        coeffs[-1] = GF.Random(low=1)
        c = galois.Poly(coeffs)
        if not c.is_irreducible():
            break

    fibonacci_lfsr = galois.FLFSR(c.reverse())
    galois_lfsr = fibonacci_lfsr.to_galois_lfsr()

    y1 = fibonacci_lfsr.step(100)
    y2 = galois_lfsr.step(100)

    assert np.array_equal(y1, y2)
