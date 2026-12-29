"""
Test numpy.linalg.inv().
"""

import random

import numpy as np
import pytest

import galois


def test_exceptions():
    GF = galois.GF(2**8)
    with pytest.raises(np.linalg.LinAlgError):
        A = GF.Random(5)
        np.linalg.inv(A)
    with pytest.raises(np.linalg.LinAlgError):
        A = GF.Random((2, 2, 3))
        np.linalg.inv(A)


def test_vectors(field_matrix_inverse):
    GF, X, Z = field_matrix_inverse["GF"], field_matrix_inverse["X"], field_matrix_inverse["Z"]
    for x, z_truth in zip(X, Z):
        dtype = random.choice(GF.dtypes)
        x = x.astype(dtype)
        z = np.linalg.inv(x)
        assert np.array_equal(z, z_truth)
        assert type(z) is GF


@pytest.mark.parametrize("order", [7, 8, 2**65])
def test_inverse_stack(order):
    GF = galois.GF(order)
    A = GF([[[[1, 3], [0, 1]], [[0, 1], [1, 2]]]])
    X = np.linalg.inv(A)
    assert type(X) is GF and X.shape == A.shape and X.dtype == A.dtype
    assert np.array_equal(A @ X, np.broadcast_to(GF.Identity(2), A.shape))
    if A.dtype != object:
        assert np.array_equal(np.linalg.matrix_power(A, -1), X)
    A[0, 1] = 0
    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.inv(A)


@pytest.mark.parametrize("shape", [(0, 2, 2), (3, 0, 0)])
def test_empty_inverse(shape):
    assert np.linalg.inv(galois.GF(7).Zeros(shape)).shape == shape
