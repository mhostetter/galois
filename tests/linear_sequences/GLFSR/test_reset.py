"""
Test Galois LFSR reset().
"""

import numpy as np
import pytest

import galois

from .._lfsr import CHARACTERISTIC_POLYS


def test_exceptions():
    c = galois.primitive_poly(7, 4)
    lfsr = galois.GLFSR(c.reverse())

    with pytest.raises(TypeError):
        lfsr.reset(1)

    with pytest.raises(ValueError, match="must have size"):
        lfsr.reset([1, 2, 3])


@pytest.mark.parametrize("c", CHARACTERISTIC_POLYS)
def test_reset_initial_state(c):
    lfsr = galois.GLFSR(c.reverse())

    assert np.array_equal(lfsr.state, lfsr.initial_state)
    lfsr.step(10)
    assert not np.array_equal(lfsr.state, lfsr.initial_state)
    lfsr.reset()
    assert np.array_equal(lfsr.state, lfsr.initial_state)


@pytest.mark.parametrize("c", CHARACTERISTIC_POLYS)
def test_reset_specific_state(c):
    c = galois.primitive_poly(7, 4)
    lfsr = galois.GLFSR(c.reverse())
    state = [1, 2, 3, 4]

    assert not np.array_equal(lfsr.state, state)
    lfsr.reset(state)
    assert np.array_equal(lfsr.state, state)
