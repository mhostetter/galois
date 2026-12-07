"""
Tests for galois.are_coprime.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.are_coprime(3.0, 4, 5)
    with pytest.raises(TypeError):
        galois.are_coprime(3, 4.0, 5)
    with pytest.raises(TypeError):
        galois.are_coprime(3, 4, 5.0)

    with pytest.raises(ValueError):
        galois.are_coprime()


def test_known_values():
    assert galois.are_coprime(3, 4, 5)
    assert not galois.are_coprime(3, 5, 9, 11)
    assert not galois.are_coprime(2, 3, 7, 256)
