"""
Test FieldArray.left_null_space().
"""

import random

import numpy as np
import pytest

import galois


def test_exceptions():
    GF = galois.GF(2**8)
    with pytest.raises(ValueError):
        A = GF.Random(5)
        A.left_null_space()
    with pytest.raises(ValueError):
        A = GF.Random((2, 2, 2))
        A.left_null_space()


def test_vectors(field_left_null_space):
    GF, X, Z = field_left_null_space["GF"], field_left_null_space["X"], field_left_null_space["Z"]
    for x, z_truth in zip(X, Z):
        dtype = random.choice(GF.dtypes)
        x = x.astype(dtype)
        z = x.left_null_space()
        assert np.array_equal(z, z_truth)
        assert type(z) is GF
