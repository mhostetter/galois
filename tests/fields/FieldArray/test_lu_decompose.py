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
        A = GF.Random((2, 2, 2))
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
