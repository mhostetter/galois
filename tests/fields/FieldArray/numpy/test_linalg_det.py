"""
Test numpy.linalg.det().
"""

import random

import numpy as np
import pytest

import galois


def test_exceptions():
    GF = galois.GF(2**8)
    with pytest.raises(np.linalg.LinAlgError):
        A = GF.Random(5)
        np.linalg.det(A)
    with pytest.raises(np.linalg.LinAlgError):
        A = GF.Random((2, 2, 3))
        np.linalg.det(A)


def test_vectors(field_matrix_determinant):
    GF, X, Z = field_matrix_determinant["GF"], field_matrix_determinant["X"], field_matrix_determinant["Z"]
    for x, z_truth in zip(X, Z):
        dtype = random.choice(GF.dtypes)
        x = x.astype(dtype)
        z = np.linalg.det(x)
        assert z == z_truth
        assert type(z) is GF


@pytest.mark.parametrize("order", [7, 8, 9, 2**65])
@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 6])
def test_stacked_determinants(order, n):
    GF = galois.GF(order)
    A = GF.Zeros((2, 3, n, n))
    A[...] = GF.Identity(n)
    expected = GF.Ones((2, 3))
    if n:
        A[0, 0, 0] = 0
        expected[0, 0] = 0
        A[1, 0, 0, 0] = 3
        expected[1, 0] = 3
    if n > 1:
        A[1, 1, [0, 1]] = A[1, 1, [1, 0]]
        expected[1, 1] = -GF(1)
    det = np.linalg.det(A)
    assert type(det) is GF and np.array_equal(det, expected)
    assert np.linalg.det(A[1, 1]) == expected[1, 1]
    assert np.linalg.det(A[:0]).shape == (0, 3)
