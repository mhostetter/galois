"""
Test FieldArray.plu_decompose().
"""

import random

import numpy as np
import pytest

import galois


def test_exceptions():
    GF = galois.GF(2**8)
    with pytest.raises(ValueError):
        A = GF.Random(5)
        A.plu_decompose()
    with pytest.raises(ValueError):
        A = GF(1)
        A.plu_decompose()


def test_vectors(field_plu_decompose):
    GF, X, P, L, U = (
        field_plu_decompose["GF"],
        field_plu_decompose["X"],
        field_plu_decompose["P"],
        field_plu_decompose["L"],
        field_plu_decompose["U"],
    )
    for x, p_truth, l_truth, u_truth in zip(X, P, L, U):
        dtype = random.choice(GF.dtypes)
        x = x.astype(dtype)
        p, l, u = x.plu_decompose()
        assert np.array_equal(p, p_truth)
        assert np.array_equal(l, l_truth)
        assert np.array_equal(u, u_truth)
        assert type(p) is GF
        assert type(l) is GF
        assert type(u) is GF


def test_tall_matrix():
    """
    See https://github.com/mhostetter/galois/issues/476.
    """
    GF = galois.GF(2)
    A = GF(
        [
            [1, 0, 0, 0, 0, 1],
            [1, 1, 1, 1, 0, 1],
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1],
        ]
    )
    P, L, U = A.plu_decompose()
    PLU = P @ L @ U
    assert np.array_equal(A, PLU)


@pytest.mark.parametrize("order", [7, 8, 2**65])
@pytest.mark.parametrize("shape", [(4, 1), (0, 0), (3, 0), (0, 3), (0, 2, 3), (2, 3, 5, 3), (3, 2, 5)])
def test_rectangular_plu(order, shape):
    GF = galois.GF(order)
    A = GF.Zeros(shape) if 0 in shape else GF.Random(shape, seed=538)
    original = A.copy()
    P, L, U = A.plu_decompose()
    assert np.array_equal(A, original)
    assert all(type(x) is GF and x.dtype == A.dtype for x in (P, L, U))
    assert np.all(L.diagonal(axis1=-2, axis2=-1) == 1)
    assert np.array_equal(np.tril(L), L)
    assert np.array_equal(np.triu(U), U)
    assert np.array_equal(P @ L @ U, A)
