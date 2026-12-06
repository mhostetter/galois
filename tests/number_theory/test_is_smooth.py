"""
Tests for galois.is_smooth.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.is_smooth(10.0, 2)
    with pytest.raises(TypeError):
        galois.is_smooth(10, 2.0)

    with pytest.raises(ValueError):
        galois.is_smooth(10, 1)


def test_known_values(is_smooth):
    N, B, Z = is_smooth["N"], is_smooth["B"], is_smooth["Z"]
    for n, b, z in zip(N, B, Z):
        assert galois.is_smooth(n, b) == z
