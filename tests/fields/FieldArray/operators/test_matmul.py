"""
Test matrix multiplication.
"""

import random

import numpy as np
import pytest

from ...conftest import array_equal


def test_exceptions(field):
    dtype = random.choice(field.dtypes)
    A = field.Random((3, 3), dtype=dtype)
    B = field.Random(dtype=dtype)
    with pytest.raises(ValueError):
        A @ B
    with pytest.raises(ValueError):
        np.matmul(A, B)


def test_1d_1d(field):
    dtype = random.choice(field.dtypes)
    A = field.Random(3, dtype=dtype)
    B = field.Random(3, dtype=dtype)
    C = A @ B
    assert C == np.sum(A * B)
    assert C.shape == ()
    assert type(C) is field
    assert C.dtype == dtype
    assert array_equal(A @ B, np.matmul(A, B))


def test_2d_1d(field):
    dtype = random.choice(field.dtypes)
    A = field.Random((3, 4), dtype=dtype)
    B = field.Random(4, dtype=dtype)
    C = A @ B
    assert C[0] == np.sum(A[0, :] * B)  # Spot check
    assert C.shape == (3,)
    assert type(C) is field
    assert C.dtype == dtype
    assert array_equal(A @ B, np.matmul(A, B))


def test_1d_2d(field):
    dtype = random.choice(field.dtypes)
    A = field.Random(4, dtype=dtype)
    B = field.Random((4, 3), dtype=dtype)
    C = A @ B
    assert C[0] == np.sum(A * B[:, 0])  # Spot check
    assert C.shape == (3,)
    assert type(C) is field
    assert C.dtype == dtype
    assert array_equal(A @ B, np.matmul(A, B))


def test_2d_2d(field):
    dtype = random.choice(field.dtypes)
    A = field.Random((3, 4), dtype=dtype)
    B = field.Random((4, 3), dtype=dtype)
    C = A @ B
    assert C[0, 0] == np.sum(A[0, :] * B[:, 0])  # Spot check
    assert C.shape == (3, 3)
    assert type(C) is field
    assert C.dtype == dtype
    assert array_equal(A @ B, np.matmul(A, B))


def test_nd_2d(field):
    dtype = random.choice(field.dtypes)
    A = field.Random((2, 3, 4), dtype=dtype)
    B = field.Random((4, 3), dtype=dtype)
    C = A @ B
    assert array_equal(C[0, 0, 0], np.sum(A[0, 0, :] * B[:, 0]))  # Spot check
    assert C.shape == (2, 3, 3)
    assert type(C) is field
    assert array_equal(A @ B, np.matmul(A, B))


def test_nd_nd(field):
    dtype = random.choice(field.dtypes)
    A = field.Random((2, 3, 4), dtype=dtype)
    B = field.Random((2, 4, 3), dtype=dtype)
    C = A @ B
    assert array_equal(C[0, 0, 0], np.sum(A[0, 0, :] * B[0, :, 0]))  # Spot check
    assert C.shape == (2, 3, 3)
    assert type(C) is field
    assert array_equal(A @ B, np.matmul(A, B))


def test_vectors(field_matrix_multiply):
    GF, X, Y, Z = (
        field_matrix_multiply["GF"],
        field_matrix_multiply["X"],
        field_matrix_multiply["Y"],
        field_matrix_multiply["Z"],
    )
    for x, y, z_truth in zip(X, Y, Z):
        dtype = random.choice(GF.dtypes)
        x = x.astype(dtype)
        y = y.astype(dtype)
        z = x @ y
        assert np.array_equal(z, z_truth)
        assert type(z) is GF
