"""
Tests for galois.mersenne_primes.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.mersenne_primes(10.0)

    with pytest.raises(ValueError):
        galois.mersenne_primes(0)
    with pytest.raises(ValueError):
        galois.mersenne_primes(-10)


def test_oeis_a000668():
    # https://oeis.org/A000668
    # Up to 128 bits
    primes = [3, 7, 31, 127, 8191, 131071, 524287, 2147483647, 2305843009213693951, 618970019642690137449562111, 162259276829213363391578010288127, 170141183460469231731687303715884105727]  # fmt: skip
    assert galois.mersenne_primes(128) == primes
