"""
Tests for galois.is_primitive_root.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.is_primitive_root(3.0, 13)
    with pytest.raises(TypeError):
        galois.is_primitive_root(3, 13.0)
    with pytest.raises(ValueError):
        galois.is_primitive_root(3, 0)
    with pytest.raises(ValueError):
        galois.is_primitive_root(15, 13)


def test_known_values():
    n = 7
    roots = [3, 5]
    for g in range(1, 7):
        if g in roots:
            assert galois.is_primitive_root(g, n)
        else:
            assert not galois.is_primitive_root(g, n)
