"""
Tests for galois.next_prime.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.next_prime(20.0)


def test_known_values(next_prime):
    X, Z = next_prime["X"], next_prime["Z"]
    for x, z in zip(X, Z):
        assert galois.next_prime(x) == z


def test_large():
    """
    https://github.com/mhostetter/galois/issues/528
    """
    assert galois.next_prime(100000034) == 100000037
    assert galois.next_prime(100000035) == 100000037
    assert galois.next_prime(100000036) == 100000037
    assert galois.next_prime(100000037) == 100000039
    assert galois.next_prime(100000038) == 100000039
