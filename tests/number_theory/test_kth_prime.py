"""
Tests for galois.kth_prime.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.kth_prime(20.0)

    with pytest.raises(ValueError):
        galois.kth_prime(0)
    with pytest.raises(ValueError):
        galois.kth_prime(galois._prime.MAX_K + 1)


def test_known_values(kth_prime):
    X, Z = kth_prime["X"], kth_prime["Z"]
    for x, z in zip(X, Z):
        assert galois.kth_prime(x) == z
