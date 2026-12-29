"""
Tests for galois.is_powersmooth.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.is_powersmooth(10.0, 2)
    with pytest.raises(TypeError):
        galois.is_powersmooth(10, 2.0)

    with pytest.raises(ValueError):
        galois.is_powersmooth(10, 1)


def test_known_values(is_powersmooth):
    N, B, Z = is_powersmooth["N"], is_powersmooth["B"], is_powersmooth["Z"]
    for n, b, z in zip(N, B, Z):
        assert galois.is_powersmooth(n, b) == z
