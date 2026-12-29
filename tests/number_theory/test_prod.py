"""
Tests for galois.prod.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.prod(1, 2.0, 3)
    with pytest.raises(TypeError):
        galois.prod(1, 2, 3.0)

    with pytest.raises(ValueError):
        galois.prod()


def test_known_values(prod):
    X, Z = prod["X"], prod["Z"]
    for x, z in zip(X, Z):
        assert galois.prod(*x) == z
