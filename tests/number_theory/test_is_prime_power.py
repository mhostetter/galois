"""
Tests for galois.is_prime_power.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.is_prime_power(13.0)


def test_known_values(is_prime_power):
    X, Z = is_prime_power["X"], is_prime_power["Z"]
    for x, z in zip(X, Z):
        assert galois.is_prime_power(x) == z


@pytest.mark.parametrize("n", [-1, 0, 1])
def test_below_two(n):
    assert not galois.is_prime_power(n)
