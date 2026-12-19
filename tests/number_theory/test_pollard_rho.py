"""
Tests for galois.pollard_rho.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.pollard_rho(15.0)
    with pytest.raises(TypeError):
        galois.pollard_rho(15, c=1.0)

    with pytest.raises(ValueError):
        galois.pollard_rho(1)
    with pytest.raises(ValueError):
        galois.pollard_rho(15, c=0)
    with pytest.raises(ValueError):
        galois.pollard_rho(15, c=-2)

    with pytest.raises(RuntimeError):
        galois.pollard_rho(3)


def test_small_factors():
    p = 1458757
    q = 1326001
    assert galois.pollard_rho(p * q) == p
    assert galois.pollard_rho(p * q, c=4) == q


def test_large_factors():
    p = 1598442007
    q = 1316659213
    assert galois.pollard_rho(p * q) == p
    assert galois.pollard_rho(p * q, c=3) == q


def test_large_factors_with_different_offsets():
    p = 1636344139
    q = 1476638609
    assert galois.pollard_rho(p * q) == q
    assert galois.pollard_rho(p * q, c=6) == p
