"""
Test Fibonacci LFSR construction and properties.
"""

import numpy as np
import pytest

import galois

from .._lfsr import CHARACTERISTIC_POLYS


def test_exceptions():
    c = galois.primitive_poly(7, 4)

    with pytest.raises(TypeError):
        galois.FLFSR(c.reverse().coeffs)
    with pytest.raises(TypeError):
        galois.FLFSR(c.reverse(), state=1)

    with pytest.raises(ValueError):
        f_coeffs = c.reverse().coeffs
        f_coeffs[-1] = 2  # Needs to be 1
        f = galois.Poly(f_coeffs)
        galois.FLFSR(f)
    with pytest.raises(ValueError):
        galois.FLFSR(c.reverse(), state=[1, 2, 3, 4, 5])


@pytest.mark.parametrize("c", CHARACTERISTIC_POLYS)
def test_initial_state(c):
    default_state = [1, 1, 1, 1]
    lfsr = galois.FLFSR(c.reverse())
    assert np.array_equal(lfsr.initial_state, default_state)
    assert np.array_equal(lfsr.state, default_state)

    state = [1, 2, 3, 4]
    lfsr = galois.FLFSR(c.reverse(), state=state)
    assert np.array_equal(lfsr.initial_state, state)
    assert np.array_equal(lfsr.state, state)


@pytest.mark.parametrize("c", CHARACTERISTIC_POLYS)
def test_feedback_and_characteristic_poly(c):
    f = c.reverse()
    lfsr = galois.FLFSR(f)
    assert lfsr.feedback_poly == f
    assert lfsr.characteristic_poly == c
    assert lfsr.feedback_poly == lfsr.characteristic_poly.reverse()


@pytest.mark.parametrize("c", CHARACTERISTIC_POLYS)
def test_state_snapshots(c):
    state = c.field([1, 2, 3, 4])
    lfsr = galois.FLFSR(c.reverse(), state=state)
    state[:] = 0
    lfsr.initial_state[:] = 0
    lfsr.state[:] = 0

    assert np.array_equal(lfsr.initial_state, [1, 2, 3, 4])
    assert np.array_equal(lfsr.state, [1, 2, 3, 4])

    lfsr.reset([4, 3, 2, 1])
    assert np.array_equal(lfsr.initial_state, [1, 2, 3, 4])
    lfsr.reset()
    lfsr.step()
    assert np.array_equal(lfsr.initial_state, [1, 2, 3, 4])
