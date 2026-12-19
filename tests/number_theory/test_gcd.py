"""
Tests for galois.gcd.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.gcd(10.0, 12)
    with pytest.raises(TypeError):
        galois.gcd(10, 12.0)


def test_known_values(egcd):
    X, Y, D = egcd["X"], egcd["Y"], egcd["D"]
    for x, y, d in zip(X, Y, D):
        assert galois.gcd(x, y) == d
