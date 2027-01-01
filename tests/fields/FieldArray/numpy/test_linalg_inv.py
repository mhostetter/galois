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
        A = GF.Random((2, 2, 3))
        np.linalg.inv(A)


def test_vectors(field_matrix_inverse):
    GF, X, Z = field_matrix_inverse["GF"], field_matrix_inverse["X"], field_matrix_inverse["Z"]
    for x, z_truth in zip(X, Z):
        dtype = random.choice(GF.dtypes)
        x = x.astype(dtype)
        z = np.linalg.inv(x)
        assert np.array_equal(z, z_truth)
        assert type(z) is GF


@pytest.mark.parametrize("order", [7, 8, 2**65])
def test_inverse_stack(order):
    GF = galois.GF(order)
    A = GF([[[[1, 3], [0, 1]], [[0, 1], [1, 2]]]])
    X = np.linalg.inv(A)
    assert type(X) is GF and X.shape == A.shape and X.dtype == A.dtype
    assert np.array_equal(A @ X, np.broadcast_to(GF.Identity(2), A.shape))
    if A.dtype != object:
        assert np.array_equal(np.linalg.matrix_power(A, -1), X)
    A[0, 1] = 0
    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.inv(A)


@pytest.mark.parametrize("shape", [(0, 2, 2), (3, 0, 0)])
def test_empty_inverse(shape):
    assert np.linalg.inv(galois.GF(7).Zeros(shape)).shape == shape


@pytest.fixture(params=["jit-calculate", "python-calculate"])
def gf2(request):
    GF = galois.GF(2)
    GF.compile(request.param)
    yield GF
    GF.compile("auto")


def random_invertible(GF, n):
    """Multiply random unit triangular matrices and permute the rows, so that pivoting is necessary."""
    rng = np.random.default_rng(n)
    lower = np.tril(rng.integers(0, 2, (n, n)), -1) + np.eye(n, dtype=int)
    upper = np.triu(rng.integers(0, 2, (n, n)), 1) + np.eye(n, dtype=int)
    return GF((lower @ upper % 2)[rng.permutation(n)])


# Rows are packed into bytes and padded to 64-bit words
GF2_SIZES = [1, 2, 7, 8, 9, 63, 64, 65, 127, 128, 129]


@pytest.mark.parametrize("n", GF2_SIZES)
def test_gf2_inverse(gf2, n):
    A = random_invertible(gf2, n)
    original = A.copy()
    X = np.linalg.inv(A)
    assert type(X) is gf2 and X.dtype == A.dtype
    assert np.array_equal(A @ X, gf2.Identity(n))
    assert np.array_equal(X @ A, gf2.Identity(n))
    assert np.array_equal(A, original)


@pytest.mark.parametrize("n", GF2_SIZES)
def test_gf2_singular(gf2, n):
    A = random_invertible(gf2, n)
    A[-1] = A[0] if n > 1 else 0
    with pytest.raises(np.linalg.LinAlgError, match="Singular"):
        np.linalg.inv(A)


def test_gf2_inverse_stack(gf2):
    n = 65
    A = gf2([[random_invertible(gf2, n), gf2.Identity(n), random_invertible(gf2, n).T]])
    X = np.linalg.inv(A)
    assert type(X) is gf2 and X.shape == A.shape
    assert np.array_equal(A @ X, np.broadcast_to(gf2.Identity(n), A.shape))
    A[0, -1, :, 0] = 0
    with pytest.raises(np.linalg.LinAlgError, match="Singular"):
        np.linalg.inv(A)


@pytest.mark.parametrize("dtype", galois.GF2.dtypes)
def test_gf2_inverse_layouts(dtype):
    A = random_invertible(galois.GF2, 65).astype(dtype)
    padded = galois.GF2.Ones((130, 130), dtype=dtype)
    padded[::2, ::2] = A
    for view in (A, A.T, A[::-1], padded[::2, ::2]):
        X = np.linalg.inv(view)
        assert X.dtype == dtype
        assert np.array_equal(view @ X, galois.GF2.Identity(65))


@pytest.mark.parametrize("shape", [(0, 0), (0, 2, 2), (3, 0, 0)])
def test_gf2_empty_inverse(gf2, shape):
    X = np.linalg.inv(gf2.Zeros(shape))
    assert type(X) is gf2 and X.shape == shape


@pytest.mark.parametrize("shape", [(3,), (8, 9), (9, 8), (2, 8, 9)])
def test_gf2_not_square(shape):
    with pytest.raises(np.linalg.LinAlgError, match="square"):
        np.linalg.inv(galois.GF2.Ones(shape))
