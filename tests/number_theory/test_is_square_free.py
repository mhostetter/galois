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
