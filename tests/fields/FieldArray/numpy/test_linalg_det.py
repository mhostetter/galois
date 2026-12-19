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
        A = GF.Random((2, 2, 2))
        np.linalg.det(A)


def test_vectors(field_matrix_determinant):
    GF, X, Z = field_matrix_determinant["GF"], field_matrix_determinant["X"], field_matrix_determinant["Z"]
    for x, z_truth in zip(X, Z):
        dtype = random.choice(GF.dtypes)
        x = x.astype(dtype)
        z = np.linalg.det(x)
        assert z == z_truth
        assert type(z) is GF
