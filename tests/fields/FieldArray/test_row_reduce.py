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
        A = GF.Random(5)
        A.row_reduce()
    with pytest.raises(ValueError):
        A = GF.Random((2, 2, 2))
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
