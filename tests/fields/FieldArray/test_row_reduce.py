"""
Test FieldArray.row_reduce().
"""

import random

import numpy as np
import pytest

import galois


def test_exceptions():
    GF = galois.GF(2**8)
    with pytest.raises(ValueError):
        GF.Identity(2).row_reduce(ncols=3)
    with pytest.raises(ValueError):
        A = GF.Random(5)
        A.row_reduce()
    with pytest.raises(ValueError):
        A = GF(1)
        A.row_reduce()


def test_vectors(field_row_reduce):
    GF, X, Z = field_row_reduce["GF"], field_row_reduce["X"], field_row_reduce["Z"]
    for x, z_truth in zip(X, Z):
        dtype = random.choice(GF.dtypes)
        x = x.astype(dtype)
        z = x.row_reduce()
        assert np.array_equal(z, z_truth)
        assert type(z) is GF


def test_eye_right():
    GF = galois.GF(2)
    H = GF([[1, 0, 1, 0, 1, 0, 1, 0], [0, 1, 1, 0, 0, 1, 1, 0], [0, 0, 0, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1, 1, 1]])
    H_rre = H.row_reduce(eye="right")
    assert type(H_rre) is GF
    assert np.array_equal(
        H_rre, [[0, 1, 1, 1, 1, 0, 0, 0], [1, 0, 1, 1, 0, 1, 0, 0], [1, 1, 0, 1, 0, 0, 1, 0], [1, 1, 1, 0, 0, 0, 0, 1]]
    )


@pytest.mark.parametrize("order", [2, 7, 8, 2**65])
@pytest.mark.parametrize("eye, ncols", [("left", None), ("right", 2)])
def test_stacks(order, eye, ncols):
    GF = galois.GF(order)
    A = GF.Random((2, 3, 3, 5), seed=538)
    A[0, 0] = 0
    A[0, 1, :, :2] = 0
    A[1, 0, 1:] = A[1, 0, 0]
    original = A.copy()
    R = A.row_reduce(eye=eye, ncols=ncols)
    ranks = np.linalg.matrix_rank(A)
    assert type(R) is GF and R.dtype == A.dtype and R.shape == A.shape
    assert ranks.shape == A.shape[:-2]
    assert np.array_equal(A, original)
    for idx in np.ndindex(ranks.shape):
        assert np.array_equal(R[idx], A[idx].row_reduce(eye=eye, ncols=ncols))
        assert ranks[idx] == np.linalg.matrix_rank(A[idx])


@pytest.mark.parametrize("shape", [(0, 2, 3), (2, 0, 3), (2, 3, 0)])
def test_empty_stacks(shape):
    A = galois.GF(2).Zeros(shape)
    assert A.row_reduce().shape == shape
    assert np.array_equal(np.linalg.matrix_rank(A), np.zeros(shape[:-2]))


@pytest.mark.parametrize("values", [0, 3, [], [0, 0], [0, 3]])
def test_scalar_vector_rank(values):
    A = galois.GF(7)(values)
    assert np.linalg.matrix_rank(A) == np.linalg.matrix_rank(A.view(np.ndarray))


@pytest.mark.parametrize("order", [2, 7, 8, 2**65])
@pytest.mark.parametrize("shape", [(3, 5), (6, 3), (0, 4), (3, 0)])
def test_rank_matches_rref(order, shape):
    GF = galois.GF(order)
    A = GF.Random((4, *shape), seed=538) if 0 not in shape else GF.Zeros((4, *shape))
    A[0] = 0
    A[1, :, :1] = 0
    A[2, 1:] = A[2, :1]
    expected = np.count_nonzero(np.any(A.row_reduce() != 0, axis=-1), axis=-1)
    assert np.array_equal(np.linalg.matrix_rank(A), expected)
    for matrix, rank in zip(A, expected):
        assert np.linalg.matrix_rank(matrix) == rank
