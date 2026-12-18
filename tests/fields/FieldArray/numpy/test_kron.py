"""
Test numpy.kron().
"""

import random

import numpy as np
import pytest

import galois

from ...conftest import array_equal


def test_exceptions():
    with pytest.raises(TypeError):
        a = galois.GF(2**4).Random((2, 2))
        b = galois.GF(2**5).Random((2, 2))
        np.kron(a, b)


def test_scalar(field):
    dtype = random.choice(field.dtypes)
    a = field.Random((2, 3), dtype=dtype)
    b = field.Random(dtype=dtype)

    c = np.kron(a, b)
    assert c.shape == a.shape
    assert type(c) is field
    assert c.dtype == dtype
    assert array_equal(c, a * b)


def test_vectors(field):
    dtype = random.choice(field.dtypes)
    a = field.Random((2, 3), dtype=dtype)
    b = field.Random((2,), dtype=dtype)

    c = np.kron(a, b)
    assert c.shape == (2, 6)
    assert type(c) is field
    assert c.dtype == dtype
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            assert c[i, 2 * j] == a[i, j] * b[0]
            assert c[i, 2 * j + 1] == a[i, j] * b[1]


def test_nd_nd(field):
    dtype = random.choice(field.dtypes)
    a = field.Random((2, 2, 2), dtype=dtype)
    b = field.Random((2, 2), dtype=dtype)

    c = np.kron(a, b)
    assert c.shape == (2, 4, 4)
    assert type(c) is field
    assert c.dtype == dtype
    for i in range(2):
        for j in range(4):
            for k in range(4):
                assert c[i, j, k] == a[i, j // 2, k // 2] * b[j % 2, k % 2]
