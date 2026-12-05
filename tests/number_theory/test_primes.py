"""
Tests for galois.primes.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.primes(20.0)


def test_known_values(primes):
    X, Z = primes["X"], primes["Z"]
    for x, z in zip(X, Z):
        assert galois.primes(x) == z
