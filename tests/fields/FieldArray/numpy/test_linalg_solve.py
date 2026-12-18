"""
Test numpy.linalg.solve().
"""

import random

import numpy as np
import pytest

import galois


def test_exceptions():
    GF = galois.GF(2**8)
    with pytest.raises(TypeError):
        A = galois.GF(2**4).Random((3, 3))
        b = galois.GF(2**5).Random(3)
        np.linalg.solve(A, b)

    with pytest.raises(np.linalg.LinAlgError):
        A = GF.Random((2, 3))
        b = GF.Random(3)
        np.linalg.solve(A, b)
    with pytest.raises(np.linalg.LinAlgError):
        A = GF.Random((2, 2))
        b = GF.Random((2, 2, 2))
        np.linalg.solve(A, b)
    with pytest.raises(np.linalg.LinAlgError):
        A = GF.Random((2, 2))
        b = GF.Random()
        np.linalg.solve(A, b)
    with pytest.raises(np.linalg.LinAlgError):
        A = GF.Random((2, 2))
        b = GF.Random(3)
        np.linalg.solve(A, b)


def test_vectors(field_matrix_solve):
    GF, X, Y, Z = field_matrix_solve["GF"], field_matrix_solve["X"], field_matrix_solve["Y"], field_matrix_solve["Z"]
    # np.linalg.solve(x, y) = z corresponds to x @ z = y
    for x, y, z_truth in zip(X, Y, Z):
        dtype = random.choice(GF.dtypes)
        x = x.astype(dtype)
        y = y.astype(dtype)
        z = np.linalg.solve(x, y)
        assert np.array_equal(z, z_truth)
        assert type(z) is GF
