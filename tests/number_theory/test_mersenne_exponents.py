"""
Tests for galois.mersenne_exponents.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.mersenne_exponents(10.0)

    with pytest.raises(ValueError):
        galois.mersenne_exponents(0)
    with pytest.raises(ValueError):
        galois.mersenne_exponents(-10)


def test_oeis_a000043():
    # https://oeis.org/A000043
    # Up to 128 bits
    exponents = [2, 3, 5, 7, 13, 17, 19, 31, 61, 89, 107, 127]
    assert galois.mersenne_exponents(128) == exponents


def test_largest_known_exponent():
    # https://www.mersenne.org/primes/
    assert galois.mersenne_exponents()[-1] == 136279841


def test_returns_a_copy():
    exponents = galois.mersenne_exponents()
    exponents.append(0)
    assert galois.mersenne_exponents()[-1] == 136279841
