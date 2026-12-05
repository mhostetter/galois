"""
Tests for galois.ilog.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.ilog(9.0, 2)
    with pytest.raises(TypeError):
        galois.ilog(9, 2.0)
    with pytest.raises(ValueError):
        galois.ilog(0, 2)
    with pytest.raises(ValueError):
        galois.ilog(-9, 2)
    with pytest.raises(ValueError):
        galois.ilog(9, 1)


def test_known_values(ilog):
    X, B, Z = ilog["X"], ilog["B"], ilog["Z"]
    for x, b, z in zip(X, B, Z):
        assert galois.ilog(x, b) == z

    assert galois.ilog(10, 10) == 1
