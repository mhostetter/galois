"""
Tests for galois.is_composite.
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.is_composite(13.0)


def test_oeis_a002808():
    # https://oeis.org/A002808
    composites = [4, 6, 8, 9, 10, 12, 14, 15, 16, 18, 20, 21, 22, 24, 25, 26, 27, 28, 30, 32, 33, 34, 35, 36, 38, 39, 40, 42, 44, 45, 46, 48, 49, 50, 51, 52, 54, 55, 56, 57, 58, 60, 62, 63, 64, 65, 66, 68, 69, 70, 72, 74, 75, 76, 77, 78, 80, 81, 82, 84, 85, 86, 87, 88]  # fmt: skip
    n = list(range(1, composites[-1] + 1))
    is_composite = [False] * len(n)
    for composite in composites:
        is_composite[composite - 1] = True  # -1 for 1-indexed
    assert [galois.is_composite(ni) for ni in n] == is_composite
