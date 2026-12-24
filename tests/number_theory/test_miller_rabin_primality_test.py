"""
Tests for galois.miller_rabin_primality_test.
"""

import random

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.miller_rabin_primality_test(13.0)
    with pytest.raises(TypeError):
        galois.miller_rabin_primality_test(13, a=2.0)
    with pytest.raises(TypeError):
        galois.miller_rabin_primality_test(13, rounds=1.0)

    with pytest.raises(ValueError):
        galois.miller_rabin_primality_test(4)
    with pytest.raises(ValueError):
        galois.miller_rabin_primality_test(1)
    with pytest.raises(ValueError):
        galois.miller_rabin_primality_test(13, a=12)
    with pytest.raises(ValueError):
        galois.miller_rabin_primality_test(13, rounds=0)


def test_known_values():
    primes = random.choices(galois.primes(10_000_000), k=10)
    assert [galois.miller_rabin_primality_test(p) for p in primes] == [True] * len(primes)


def test_strong_liars_and_witnesses():
    strong_liars = [9, 10, 12, 16, 17, 22, 29, 38, 53, 62, 69, 74, 75, 79, 81, 82]
    witnesses = [a for a in range(2, 90) if a not in strong_liars]
    assert [galois.miller_rabin_primality_test(91, a=a) for a in strong_liars] == [True] * len(strong_liars)
    assert [galois.miller_rabin_primality_test(91, a=a) for a in witnesses] == [False] * len(witnesses)


def test_no_strong_liars():
    witnesses = list(range(2, 104))
    assert [galois.miller_rabin_primality_test(105, a=a) for a in witnesses] == [False] * len(witnesses)


def test_oeis_a001262():
    # https://oeis.org/A001262
    pseudoprimes = [2047, 3277, 4033, 4681, 8321, 15841, 29341, 42799, 49141, 52633, 65281, 74665, 80581, 85489, 88357, 90751, 104653, 130561, 196093, 220729, 233017, 252601, 253241, 256999, 271951, 280601, 314821, 357761, 390937, 458989, 476971, 486737]  # fmt: skip
    assert [galois.miller_rabin_primality_test(p, a=2) for p in pseudoprimes] == [True] * len(pseudoprimes)
    assert [galois.miller_rabin_primality_test(p, a=3) for p in pseudoprimes] == [False] * len(pseudoprimes)


def test_rounds_use_distinct_bases():
    """
    Regression test: with default a=2, the second round should test base 3 (the next prime),
    not base 2 again.

    2047 = 23 * 89 is a strong pseudoprime to base 2 but base 3 is a witness.
    With rounds=2 and default a=2, the function should catch 2047 on the second round
    (testing base 3), but the bug causes it to test base 2 twice and miss it.
    """
    assert galois.miller_rabin_primality_test(2047, a=2, rounds=1)  # base 2 is a strong liar
    assert not galois.miller_rabin_primality_test(2047, a=3, rounds=1)  # base 3 is a witness
    assert not galois.miller_rabin_primality_test(2047, a=2, rounds=2)  # should use bases {2, 3}


def test_small_primes_with_many_rounds():
    primes = galois.primes(100)[2:]
    assert [galois.miller_rabin_primality_test(p, rounds=30) for p in primes] == [True] * len(primes)
