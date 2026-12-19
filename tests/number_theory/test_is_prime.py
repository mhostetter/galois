"""
Tests for galois.is_prime.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.is_prime(13.0)


def test_known_values(is_prime):
    X, Z = is_prime["X"], is_prime["Z"]
    for x, z in zip(X, Z):
        assert galois.is_prime(x) == z


@pytest.mark.parametrize("n", [-1, 0, 1])
def test_below_two(n):
    assert not galois.is_prime(n)


def test_oeis_a000040():
    # https://oeis.org/A000040
    primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227, 229, 233, 239, 241, 251, 257, 263, 269, 271]  # fmt: skip
    n = list(range(1, primes[-1] + 1))
    is_prime = [False] * len(n)
    for prime in primes:
        is_prime[prime - 1] = True  # -1 for 1-indexed
    assert [galois.is_prime(ni) for ni in n] == is_prime


def test_strong_pseudoprime():
    n = 3_825_123_056_546_413_051
    assert galois.miller_rabin_primality_test(n, rounds=10)
    assert not galois.is_prime(n)
    assert galois.is_composite(n)
    assert galois.factors(n) == ([149491, 747451, 34233211], [1, 1, 1])


def test_first_strong_pseudoprime_to_13_bases(monkeypatch):
    n = 3_317_044_064_679_887_385_961_981
    assert galois.miller_rabin_primality_test(n, rounds=13)
    # Choose base 2 for nine rounds and the witness 43 for the last round.
    bases = iter([2] * 9 + [43])
    monkeypatch.setattr("secrets.randbelow", lambda limit: next(bases) - 2)
    assert not galois.is_prime(n)
