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
    for shape in [(), (3,), (2, 3, 1)]:
        with pytest.raises(ValueError):
            np.linalg.solve(GF.Identity(2), GF.Zeros(shape))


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


@pytest.mark.parametrize("order", [7, 8, 2**65])
def test_broadcast_systems(order):
    GF = galois.GF(order)
    A = GF([[[[1, 2], [0, 1]]], [[[0, 1], [1, 2]]]])
    B = GF.Random((1, 3, 2, 4), seed=538)
    X = np.linalg.solve(A, B)
    assert type(X) is GF and X.shape == (2, 3, 2, 4)
    assert np.array_equal(A @ X, np.broadcast_to(B, X.shape))
    v = GF([1, 3])
    b = v if np.lib.NumpyVersion(np.__version__) >= "2.0.0" else v.reshape(1, 1, 2)
    x = np.linalg.solve(A, b)
    assert x.shape == (2, 1, 2)
    assert np.array_equal((A @ x[..., None])[..., 0], np.broadcast_to(v, x.shape))
    A[1] = 0
    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.solve(A, B)


def test_empty_systems():
    GF = galois.GF(7)
    assert np.linalg.solve(GF.Zeros((0, 0)), GF.Zeros(0)).shape == (0,)
    assert np.linalg.solve(GF.Identity(2), GF.Zeros((2, 0))).shape == (2, 0)
