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
    with pytest.raises(ValueError):
        galois.is_primitive_root(0, 7)


def test_known_values():
    n = 7
    roots = [3, 5]
    for g in range(1, 7):
        if g in roots:
            assert galois.is_primitive_root(g, n)
        else:
            assert not galois.is_primitive_root(g, n)


@pytest.mark.parametrize(
    "g, n, expected",
    [(1, 2, True), (3, 14, True), (5, 14, True), (2, 14, False), (3, 8, False), (5, 8, False)],
)
def test_composite_moduli(g, n, expected):
    assert galois.is_primitive_root(g, n) is expected
