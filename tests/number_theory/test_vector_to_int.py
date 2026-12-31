"""
Tests for galois.vector_to_int.
"""

import random

import numpy as np
import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.vector_to_int([1, 0, 2], 3.0)
    with pytest.raises(TypeError):
        galois.vector_to_int([1.0, 0.0, 2.0], 3)
    with pytest.raises(TypeError):
        galois.vector_to_int(np.array([1, 0.5, 2], dtype=object), 3)

    with pytest.raises(ValueError):
        galois.vector_to_int([1, 0, 2], 1)
    with pytest.raises(ValueError):
        galois.vector_to_int([], 3)
    with pytest.raises(ValueError):
        galois.vector_to_int([[1, 0], [2, 1]], 3)
    with pytest.raises(ValueError):
        galois.vector_to_int([1, 0, 3], 3)
    with pytest.raises(ValueError):
        galois.vector_to_int([1, 0, -1], 3)
    with pytest.raises(ValueError):
        galois.vector_to_int([1, 0, 2], 3, order="ascending")


def test_known_values():
    assert galois.vector_to_int([0], 2) == 0
    assert galois.vector_to_int([1, 0, 1, 0], 2) == 10
    assert galois.vector_to_int([1, 2, 0, 0, 2, 0, 1], 3) == 1234
    assert galois.vector_to_int([1, 2, 3, 4], 10) == 1234
    assert galois.vector_to_int([15, 15], 16) == 255


def test_order_and_leading_zeros():
    assert galois.vector_to_int([0, 0, 0], 3) == 0
    assert galois.vector_to_int([0, 0, 1, 2, 3, 4], 10) == 1234
    assert galois.vector_to_int([4, 3, 2, 1], 10, order="asc") == 1234
    assert galois.vector_to_int([4, 3, 2, 1, 0, 0], 10, order="asc") == 1234


def test_input_types():
    assert galois.vector_to_int((1, 2, 3, 4), 10) == 1234
    assert galois.vector_to_int(np.array([1, 2, 3, 4], dtype=np.uint8), 10) == 1234
    assert galois.vector_to_int(galois.GF(11)([1, 2, 3, 4]), 11) == 1610

    n = galois.vector_to_int(np.array([1, 2, 3, 4], dtype=np.uint8), 10)
    assert type(n) is int


def test_no_overflow():
    v = np.full(100, 250, dtype=np.uint8)
    assert galois.vector_to_int(v, 251) == 250 * (251**100 - 1) // 250

    q = 2**64 + 13
    assert galois.vector_to_int([1, 0, 5], q) == q**2 + 5


def test_round_trip():
    random.seed(0)
    for q in [2, 3, 5, 10, 16, 257, 2**64 + 13]:
        for order in ["desc", "asc"]:
            for _ in range(20):
                n = random.randint(0, 10**40)
                v = galois.int_to_vector(n, q, order=order)
                assert galois.vector_to_int(v, q, order=order) == n

                size = v.size + random.randint(0, 5)
                v = galois.int_to_vector(n, q, size=size, order=order)
                assert v.size == size
                assert galois.vector_to_int(v, q, order=order) == n


def test_matches_poly_integer():
    random.seed(1)
    for q in [2, 3, 2**4, 3**3, 31, 7**2]:
        GF = galois.GF(q)
        for _ in range(20):
            coeffs = [random.randint(1, q - 1)] + [random.randint(0, q - 1) for _ in range(10)]
            assert galois.vector_to_int(coeffs, q) == int(galois.Poly(coeffs, field=GF))
