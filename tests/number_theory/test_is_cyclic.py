"""
Tests for galois.is_cyclic.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.is_cyclic(20.0)

    with pytest.raises(ValueError):
        galois.is_cyclic(-1)


def test_known_values(is_cyclic):
    X, Z = is_cyclic["X"], is_cyclic["Z"]
    for x, z in zip(X, Z):
        assert galois.is_cyclic(x) == z
