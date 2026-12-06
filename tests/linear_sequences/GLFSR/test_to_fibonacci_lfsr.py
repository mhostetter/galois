"""
Test Galois LFSR to_fibonacci_lfsr().
"""

import numpy as np
import pytest

import galois

from .._lfsr import CHARACTERISTIC_POLYS


def test_exceptions():
    lfsr = galois.GLFSR(galois.primitive_poly(7, 4).reverse())

    with pytest.raises(TypeError):
        lfsr.to_fibonacci_lfsr(None)


@pytest.mark.parametrize("c", CHARACTERISTIC_POLYS)
def test_to_fibonacci_lfsr(c):
    galois_lfsr = galois.GLFSR(c.reverse(), state=[1, 2, 3, 4])
    galois_lfsr.step(3)
    state = galois_lfsr.state

    fibonacci_lfsr = galois_lfsr.to_fibonacci_lfsr()

    assert np.array_equal(galois_lfsr.state, state)
    assert fibonacci_lfsr.feedback_poly == galois_lfsr.feedback_poly

    y1 = galois_lfsr.step(100)
    y2 = fibonacci_lfsr.step(100)

    assert np.array_equal(y1, y2)


@pytest.mark.xfail(raises=IndexError, strict=True, reason="A one-step output is scalar and cannot be reversed")
def test_to_fibonacci_lfsr_order_one():
    GF = galois.GF(7)
    c = galois.Poly([1, 2], field=GF)
    galois_lfsr = galois.GLFSR(c.reverse(), state=[3])

    fibonacci_lfsr = galois_lfsr.to_fibonacci_lfsr()

    assert np.array_equal(galois_lfsr.state, [3])
    assert np.array_equal(fibonacci_lfsr.step(8), galois_lfsr.step(8))
