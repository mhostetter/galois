"""
Tests for galois.lcm.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.lcm(1.0, 2, 3)
    with pytest.raises(TypeError):
        galois.lcm(1, 2.0, 3)
    with pytest.raises(TypeError):
        galois.lcm(1, 2, 3.0)

    with pytest.raises(ValueError):
        galois.lcm()


def test_known_values(lcm):
    X, Z = lcm["X"], lcm["Z"]
    for x, z in zip(X, Z):
        assert galois.lcm(*x) == z


def test_zero():
    assert galois.lcm(0, 4) == 0
    assert galois.lcm(0, 0) == 0
    assert galois.lcm(0, 0, 4) == 0
    assert galois.lcm(6, 0, 4) == 0
