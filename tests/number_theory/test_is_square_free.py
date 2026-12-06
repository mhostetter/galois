"""
Tests for galois.is_square_free.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.is_square_free(13.0)


def test_known_values(is_square_free):
    X, Z = is_square_free["X"], is_square_free["Z"]
    for x, z in zip(X, Z):
        assert galois.is_square_free(x) == z


@pytest.mark.parametrize("n, expected", [(-30, True), (-12, False), (0, False), (1, True)])
def test_negative_and_unit_values(n, expected):
    assert galois.is_square_free(n) is expected
