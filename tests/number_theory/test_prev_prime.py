"""
Tests for galois.prev_prime.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.prev_prime(20.0)

    with pytest.raises(ValueError):
        galois.prev_prime(1)


def test_known_values(prev_prime):
    X, Z = prev_prime["X"], prev_prime["Z"]
    for x, z in zip(X, Z):
        assert galois.prev_prime(x) == z


def test_large():
    """
    https://github.com/mhostetter/galois/issues/529
    """
    assert galois.prev_prime(100000034) == 100000007
    assert galois.prev_prime(100000035) == 100000007
    assert galois.prev_prime(100000036) == 100000007
    assert galois.prev_prime(100000037) == 100000037
    assert galois.prev_prime(100000038) == 100000037
