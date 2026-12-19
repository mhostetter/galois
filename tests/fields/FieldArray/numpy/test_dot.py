"""
Test numpy.dot().
"""

import random

import numpy as np
import pytest

import galois

from ...conftest import array_equal


def test_exceptions():
    with pytest.raises(TypeError):
        a = galois.GF(2**4).Random(5)
        b = galois.GF(2**5).Random(5)
        np.dot(a, b)


def test_scalar(field):
    dtype = random.choice(field.dtypes)
    a = field.Random((3, 3), dtype=dtype)
    b = field.Random(dtype=dtype)

    c = np.dot(a, b)
    assert type(c) is field
    assert c.dtype == dtype
    assert array_equal(c, a * b)

    c = a.dot(b)
    assert type(c) is field
    assert c.dtype == dtype
    assert array_equal(c, a * b)


def test_vector_vector(field):
    dtype = random.choice(field.dtypes)
    a = field.Random(3, dtype=dtype)
    b = field.Random(3, dtype=dtype)

    c = np.dot(a, b)
    assert type(c) is field
    assert c.dtype == dtype
    assert array_equal(c, np.sum(a * b))

    c = a.dot(b)
    assert type(c) is field
    assert c.dtype == dtype
    assert array_equal(c, np.sum(a * b))


def test_matrix_matrix(field):
    dtype = random.choice(field.dtypes)
    A = field.Random((3, 3), dtype=dtype)
    B = field.Random((3, 3), dtype=dtype)

    C = np.dot(A, B)
    assert type(C) is field
    assert C.dtype == dtype
    assert array_equal(C, A @ B)

    C = A.dot(B)
    assert type(C) is field
    assert C.dtype == dtype
    assert array_equal(C, A @ B)


def test_tensor_vector(field):
    dtype = random.choice(field.dtypes)
    A = field.Random((3, 4, 5), dtype=dtype)
    b = field.Random(5, dtype=dtype)

    C = np.dot(A, b)
    assert type(C) is field
    assert C.dtype == dtype
    assert array_equal(C, np.sum(A * b, axis=-1))

    C = A.dot(b)
    assert type(C) is field
    assert C.dtype == dtype
    assert array_equal(C, np.sum(A * b, axis=-1))


@pytest.mark.parametrize("shapes", [((3,), (3, 4)), ((2, 3, 4), (5, 4, 6)), ((2, 0), (3, 0, 4)), ((0,), (0,))])
def test_extension_contractions(shapes):
    GF = galois.GF(9)
    a, b = [GF.Random(shape, seed=i) for i, shape in enumerate(shapes)]
    expected = GF.Zeros(np.dot(a.view(np.ndarray), b.view(np.ndarray)).shape)
    for idx in np.ndindex(expected.shape):
        for k in range(a.shape[-1]):
            left = idx[: a.ndim - 1] + (k,)
            right = idx[a.ndim - 1 : -1] + (k,) + idx[-1:] if b.ndim > 1 else (k,)
            expected[idx] += a[left] * b[right]
    assert np.array_equal(np.dot(a, b), expected)
    assert np.array_equal(a.dot(b), expected)


def test_no_broadcast_of_contracted_axis():
    GF = galois.GF(8)
    with pytest.raises(ValueError):
        np.dot(GF.Ones(3), GF.Ones(1))
