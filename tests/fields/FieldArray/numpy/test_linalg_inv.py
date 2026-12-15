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
        A = GF.Random((2, 2, 2))
        np.linalg.inv(A)


def test_vectors(field_matrix_inverse):
    GF, X, Z = field_matrix_inverse["GF"], field_matrix_inverse["X"], field_matrix_inverse["Z"]
    for x, z_truth in zip(X, Z):
        dtype = random.choice(GF.dtypes)
        x = x.astype(dtype)
        z = np.linalg.inv(x)
        assert np.array_equal(z, z_truth)
        assert type(z) is GF
