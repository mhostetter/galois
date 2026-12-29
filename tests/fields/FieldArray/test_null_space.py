"""
Test FieldArray.null_space().
"""

import random

import numpy as np
import pytest

import galois


def test_exceptions():
    GF = galois.GF(2**8)
    with pytest.raises(ValueError):
        A = GF.Random(5)
        A.null_space()
    with pytest.raises(ValueError):
        A = GF.Random((2, 2, 2))
        A.null_space()


def test_vectors(field_null_space):
    GF, X, Z = field_null_space["GF"], field_null_space["X"], field_null_space["Z"]
    for x, z_truth in zip(X, Z):
        dtype = random.choice(GF.dtypes)
        x = x.astype(dtype)
        z = x.null_space()
        assert np.array_equal(z, z_truth)
        assert type(z) is GF
