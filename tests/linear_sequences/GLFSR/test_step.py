"""
Test Galois LFSR step().
"""

import numpy as np
import pytest

import galois

from .._lfsr import CHARACTERISTIC_POLYS


def test_exceptions():
    c = galois.primitive_poly(7, 4)
    lfsr = galois.GLFSR(c.reverse())

    with pytest.raises(TypeError):
        lfsr.step(10.0)


@pytest.mark.parametrize("c", CHARACTERISTIC_POLYS)
def test_step_zero(c):
    lfsr = galois.GLFSR(c.reverse())

    y = lfsr.step(0)
    assert y.size == 0
    assert type(y) is lfsr.field
    assert np.array_equal(lfsr.state, lfsr.initial_state)


@pytest.mark.parametrize("c", CHARACTERISTIC_POLYS)
def test_step_forwards_backwards(c):
    lfsr = galois.GLFSR(c.reverse())

    y_forward = lfsr.step(10)
    y_reverse = lfsr.step(-10)
    assert np.array_equal(y_forward, y_reverse[::-1])
    assert np.array_equal(lfsr.state, lfsr.initial_state)

    # Step forward and backward by 1 step
    assert lfsr.step(1) == lfsr.step(-1)
    assert lfsr.step(1) == lfsr.step(-1)
    assert lfsr.step(1) == lfsr.step(-1)
    assert np.array_equal(lfsr.state, lfsr.initial_state)


@pytest.mark.parametrize("c", CHARACTERISTIC_POLYS)
def test_step_backwards_forwards(c):
    lfsr = galois.GLFSR(c.reverse())

    y_reverse = lfsr.step(-10)
    y_forward = lfsr.step(10)
    assert np.array_equal(y_reverse, y_forward[::-1])
    assert np.array_equal(lfsr.state, lfsr.initial_state)

    # Step backward and forward by 1 step
    assert lfsr.step(-1) == lfsr.step(1)
    assert lfsr.step(-1) == lfsr.step(1)
    assert lfsr.step(-1) == lfsr.step(1)
    assert np.array_equal(lfsr.state, lfsr.initial_state)


@pytest.mark.parametrize("order", [2, 3])
def test_step_extension_field(order):
    c = galois.conway_poly(order, 4)
    lfsr = galois.GLFSR(c.reverse(), state=[1, 0, 0, 0])

    GF = galois.GF(order**4, irreducible_poly=c)
    alpha = GF.primitive_element

    for i in range(50):
        assert np.array_equal(lfsr.state[::-1], (alpha**i).vector())
        lfsr.step()


def test_step_over_extension_field():
    GF = galois.GF(2**3)
    c = galois.Poly([1, 2, 3], field=GF)
    x = galois.Poly("x", field=GF)
    state = galois.Poly([5, 4], field=GF)
    lfsr = galois.GLFSR(c.reverse(), state=[4, 5])

    for _ in range(10):
        quotient, state = divmod(x * state, c)
        assert lfsr.step() == quotient.coeffs[0]
        assert np.array_equal(lfsr.state, state.coefficients(c.degree, order="asc"))
