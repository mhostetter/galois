"""
Tests for galois.is_perfect_power.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.is_perfect_power(13.0)


def test_known_values(is_perfect_power):
    X, Z = is_perfect_power["X"], is_perfect_power["Z"]
    for x, z in zip(X, Z):
        assert galois.is_perfect_power(x) == z
