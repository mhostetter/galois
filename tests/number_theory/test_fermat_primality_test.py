"""
Tests for galois.fermat_primality_test.
"""

import random

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.fermat_primality_test(13.0)
    with pytest.raises(TypeError):
        galois.fermat_primality_test(13, a=2.0)
    with pytest.raises(TypeError):
        galois.fermat_primality_test(13, rounds=1.0)

    with pytest.raises(ValueError):
        galois.fermat_primality_test(4)
    with pytest.raises(ValueError):
        galois.fermat_primality_test(1)
    with pytest.raises(ValueError):
        galois.fermat_primality_test(13, a=12)
    with pytest.raises(ValueError):
        galois.fermat_primality_test(13, rounds=0)


def test_known_values():
    primes = random.choices(galois.primes(10_000_000), k=10)
    assert [galois.fermat_primality_test(p) for p in primes] == [True] * len(primes)


def test_oeis_a001567():
    # https://oeis.org/A001567
    pseudoprimes = [341, 561, 645, 1105, 1387, 1729, 1905, 2047, 2465, 2701, 2821, 3277, 4033, 4369, 4371, 4681, 5461, 6601, 7957, 8321, 8481, 8911, 10261, 10585, 11305, 12801, 13741, 13747, 13981, 14491, 15709, 15841, 16705, 18705, 18721, 19951, 23001, 23377, 25761, 29341]  # fmt: skip
    pseudoprimes = [p for p in pseudoprimes if p % 2 == 1]  # Only test odds
    assert [galois.fermat_primality_test(p, a=2) for p in pseudoprimes] == [True] * len(pseudoprimes)


def test_oeis_a005935():
    # https://oeis.org/A005935
    pseudoprimes = [91, 121, 286, 671, 703, 949, 1105, 1541, 1729, 1891, 2465, 2665, 2701, 2821, 3281, 3367, 3751, 4961, 5551, 6601, 7381, 8401, 8911, 10585, 11011, 12403, 14383, 15203, 15457, 15841, 16471, 16531, 18721, 19345, 23521, 24046, 24661, 24727, 28009, 29161]  # fmt: skip
    pseudoprimes = [p for p in pseudoprimes if p % 2 == 1]  # Only test odds
    assert [galois.fermat_primality_test(p, a=3) for p in pseudoprimes] == [True] * len(pseudoprimes)


def test_oeis_a005936():
    # https://oeis.org/A005936
    pseudoprimes = [4, 124, 217, 561, 781, 1541, 1729, 1891, 2821, 4123, 5461, 5611, 5662, 5731, 6601, 7449, 7813, 8029, 8911, 9881, 11041, 11476, 12801, 13021, 13333, 13981, 14981, 15751, 15841, 16297, 17767, 21361, 22791, 23653, 24211, 25327, 25351, 29341, 29539]  # fmt: skip
    pseudoprimes = [p for p in pseudoprimes if p % 2 == 1]  # Only test odds
    assert [galois.fermat_primality_test(p, a=5) for p in pseudoprimes] == [True] * len(pseudoprimes)


def test_smallest_odd_prime():
    assert galois.fermat_primality_test(3) is True


@pytest.mark.parametrize("n", [-3, 0, 1, 2, 4])
def test_invalid_n(n):
    with pytest.raises(ValueError, match="Argument 'n' must be odd"):
        galois.fermat_primality_test(n)
