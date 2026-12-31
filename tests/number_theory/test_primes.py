"""
Tests for galois.primes.
"""

import pytest

import galois
from galois import _prime


def test_exceptions():
    with pytest.raises(TypeError):
        galois.primes(20.0)


def test_known_values(primes):
    X, Z = primes["X"], primes["Z"]
    for x, z in zip(X, Z):
        assert galois.primes(x) == z


def test_returns_a_copy(monkeypatch):
    # Restore the original lookup table after growing it.
    for name in ("PRIMES", "MAX_K", "MAX_N"):
        monkeypatch.setattr(_prime, name, getattr(_prime, name))
    n = _prime.MAX_N + 100
    for _ in range(2):  # The first call grows the lookup table and the second reads it
        galois.primes(n).clear()
    assert galois.primes(10) == [2, 3, 5, 7]
    assert galois.kth_prime(1) == 2
