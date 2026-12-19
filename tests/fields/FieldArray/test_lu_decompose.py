"""
Test FieldArray.lu_decompose().
"""

import random

import numpy as np
import pytest

import galois


def test_exceptions():
    GF = galois.GF(2**8)
    with pytest.raises(ValueError):
        A = GF.Random(5)
        A.lu_decompose()
    with pytest.raises(ValueError):
        A = GF(1)
        A.lu_decompose()


def test_vectors(field_lu_decompose):
    GF, X, L, U = field_lu_decompose["GF"], field_lu_decompose["X"], field_lu_decompose["L"], field_lu_decompose["U"]
    for x, l_truth, u_truth in zip(X, L, U):
        dtype = random.choice(GF.dtypes)
        x = x.astype(dtype)
        l, u = x.lu_decompose()
        assert np.array_equal(l, l_truth)
        assert np.array_equal(u, u_truth)
        assert type(l) is GF
        assert type(u) is GF


def test_tall_matrices():
    # Found by comparing L @ U against A for random non-square matrices; more rows than columns + 1 raised IndexError
    GF = galois.GF(5)
    for A in [
        GF([[1], [2], [3]]),
        GF([[0], [0], [0]]),
        GF([[1, 2], [2, 1], [3, 1], [4, 4]]),
        GF([[1, 0], [1, 0], [1, 0], [0, 0]]),
    ]:
        L, U = A.lu_decompose()
        assert L.shape == (A.shape[0], A.shape[0])
        assert U.shape == A.shape
        assert np.array_equal(L @ U, A)
        assert np.array_equal(L, np.tril(L))
        assert np.array_equal(U, np.triu(U))


@pytest.mark.parametrize("order", [7, 8, 2**65])
def test_stacked_lu(order):
    GF = galois.GF(order)
    A = GF([[[1, 2], [2, 1], [0, 0]], [[0, 1], [0, 1], [0, 1]]])
    L, U = A.lu_decompose()
    assert L.shape == (2, 3, 3) and U.shape == A.shape
    assert np.array_equal(L @ U, A)
    A[1, 1, 0] = 1
    with pytest.raises(ValueError):
        A.lu_decompose()
