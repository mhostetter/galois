"""
Tests for galois.egcd.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.egcd(10.0, 12)
    with pytest.raises(TypeError):
        galois.egcd(10, 12.0)


def test_known_values(egcd):
    X, Y, D, S, T = egcd["X"], egcd["Y"], egcd["D"], egcd["S"], egcd["T"]
    for x, y, d, s, t in zip(X, Y, D, S, T):
        assert galois.egcd(x, y) == (d, s, t)
