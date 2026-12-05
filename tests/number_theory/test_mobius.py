"""
Tests for galois.mobius.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.mobius(20.0)
    with pytest.raises(ValueError):
        galois.mobius(-1)


def test_oeis_a008683():
    # https://oeis.org/A008683
    N = list(range(1, 31))
    MU = [1, -1, -1, 0, -1, 1, -1, 0, 0, 1, -1, 0, -1, 1, 1, 0, -1, 0, -1, 0, 1, 1, -1, 0, 0, 1, 0, 0, -1, -1, -1, 0, 1, 1, 1, 0, -1, 1, 1, 0, -1, -1, -1, 0, 0, 1, -1, 0, 0, 0, 1, 0, -1, 0, 1, 0, 1, 1, -1, 0, -1, 1, 0, 0, 1, -1, -1, 0, 1, -1, -1, 0, -1, 1, 0, 0, 1, -1]  # fmt: skip
    for n, mu in zip(N, MU):
        assert galois.mobius(n) == mu
