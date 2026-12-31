"""
Tests for galois.int_to_vector.
"""

import random

import numpy as np
import pytest

import galois


def test_exceptions():
    with pytest.raises(TypeError):
        galois.int_to_vector(10.0, 3)
    with pytest.raises(TypeError):
        galois.int_to_vector(10, 3.0)
    with pytest.raises(TypeError):
        galois.int_to_vector(10, 3, size=4.0)

    with pytest.raises(ValueError):
        galois.int_to_vector(-1, 3)
    with pytest.raises(ValueError):
        galois.int_to_vector(10, 1)
    with pytest.raises(ValueError):
        galois.int_to_vector(10, 3, size=2)
    with pytest.raises(ValueError):
        galois.int_to_vector(10, 3, order="ascending")


def test_known_values():
    assert np.array_equal(galois.int_to_vector(0, 2), [0])
    assert np.array_equal(galois.int_to_vector(1, 2), [1])
    assert np.array_equal(galois.int_to_vector(10, 2), [1, 0, 1, 0])
    assert np.array_equal(galois.int_to_vector(1234, 3), [1, 2, 0, 0, 2, 0, 1])
    assert np.array_equal(galois.int_to_vector(1234, 10), [1, 2, 3, 4])
    assert np.array_equal(galois.int_to_vector(255, 16), [15, 15])
    assert np.array_equal(galois.int_to_vector(256, 16), [1, 0, 0])


def test_size_and_order():
    assert np.array_equal(galois.int_to_vector(0, 3, size=3), [0, 0, 0])
    assert np.array_equal(galois.int_to_vector(1234, 10, size=4), [1, 2, 3, 4])
    assert np.array_equal(galois.int_to_vector(1234, 10, size=6), [0, 0, 1, 2, 3, 4])
    assert np.array_equal(galois.int_to_vector(1234, 10, order="asc"), [4, 3, 2, 1])
    assert np.array_equal(galois.int_to_vector(1234, 10, size=6, order="asc"), [4, 3, 2, 1, 0, 0])


def test_output_type():
    v = galois.int_to_vector(1234, 3)
    assert type(v) is np.ndarray
    assert v.dtype == np.int64

    q = 2**64 + 13
    v = galois.int_to_vector(q**2 + 5, q)
    assert v.dtype == np.object_
    assert v.tolist() == [1, 0, 5]


def test_number_of_digits():
    random.seed(0)
    for q in [2, 3, 5, 10, 16, 257]:
        for _ in range(20):
            n = random.randint(1, 10**30)
            assert galois.int_to_vector(n, q).size == galois.ilog(n, q) + 1


def test_matches_poly_coefficients():
    random.seed(1)
    for q in [2, 3, 2**4, 3**3, 31, 7**2]:
        GF = galois.GF(q)
        for _ in range(20):
            n = random.randint(0, q**12)
            assert np.array_equal(galois.int_to_vector(n, q), galois.Poly(n, field=GF).coeffs)


def test_matches_field_vector():
    GF = galois.GF(3**5)
    x = GF.Random(20, seed=2)
    for xi, vi in zip(x, x.vector()):
        assert np.array_equal(galois.int_to_vector(int(xi), 3, size=5), vi)
