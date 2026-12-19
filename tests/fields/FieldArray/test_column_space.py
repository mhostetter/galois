"""
Test FieldArray.column_space().
"""

import random

import numpy as np
import pytest

import galois


def test_exceptions():
    GF = galois.GF(2**8)
    with pytest.raises(ValueError):
        A = GF.Random(5)
        A.column_space()
    with pytest.raises(ValueError):
        A = GF.Random((2, 2, 2))
        A.column_space()


def test_vectors(field_column_space):
    GF, X, Z = field_column_space["GF"], field_column_space["X"], field_column_space["Z"]
    for x, z_truth in zip(X, Z):
        dtype = random.choice(GF.dtypes)
        x = x.astype(dtype)
        z = x.column_space()
        assert np.array_equal(z, z_truth)
        assert type(z) is GF
