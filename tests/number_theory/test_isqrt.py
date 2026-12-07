"""
Tests for galois.isqrt.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.isqrt(3.0)

    with pytest.raises(ValueError):
        galois.isqrt(-3)


def test_known_values(isqrt):
    X, Z = isqrt["X"], isqrt["Z"]
    for x, z in zip(X, Z):
        assert galois.isqrt(x) == z
