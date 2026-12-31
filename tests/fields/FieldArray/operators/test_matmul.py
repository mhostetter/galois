"""
Test matrix multiplication.
"""

import random

import numpy as np
import pytest

import galois

from ...conftest import array_equal


def test_exceptions(field):
    dtype = random.choice(field.dtypes)
    A = field.Random((3, 3), dtype=dtype)
    B = field.Random(dtype=dtype)
    with pytest.raises(ValueError):
        A @ B
    with pytest.raises(ValueError):
        np.matmul(A, B)


def test_1d_1d(field):
    dtype = random.choice(field.dtypes)
    A = field.Random(3, dtype=dtype)
    B = field.Random(3, dtype=dtype)
    C = A @ B
    assert C == np.sum(A * B)
    assert C.shape == ()
    assert type(C) is field
    assert C.dtype == dtype
    assert array_equal(A @ B, np.matmul(A, B))


def test_2d_1d(field):
    dtype = random.choice(field.dtypes)
    A = field.Random((3, 4), dtype=dtype)
    B = field.Random(4, dtype=dtype)
    C = A @ B
    assert C[0] == np.sum(A[0, :] * B)  # Spot check
    assert C.shape == (3,)
    assert type(C) is field
    assert C.dtype == dtype
    assert array_equal(A @ B, np.matmul(A, B))


def test_1d_2d(field):
    dtype = random.choice(field.dtypes)
    A = field.Random(4, dtype=dtype)
    B = field.Random((4, 3), dtype=dtype)
    C = A @ B
    assert C[0] == np.sum(A * B[:, 0])  # Spot check
    assert C.shape == (3,)
    assert type(C) is field
    assert C.dtype == dtype
    assert array_equal(A @ B, np.matmul(A, B))


def test_2d_2d(field):
    dtype = random.choice(field.dtypes)
    A = field.Random((3, 4), dtype=dtype)
    B = field.Random((4, 3), dtype=dtype)
    C = A @ B
    assert C[0, 0] == np.sum(A[0, :] * B[:, 0])  # Spot check
    assert C.shape == (3, 3)
    assert type(C) is field
    assert C.dtype == dtype
    assert array_equal(A @ B, np.matmul(A, B))


def test_nd_2d(field):
    dtype = random.choice(field.dtypes)
    A = field.Random((2, 3, 4), dtype=dtype)
    B = field.Random((4, 3), dtype=dtype)
    C = A @ B
    assert array_equal(C[0, 0, 0], np.sum(A[0, 0, :] * B[:, 0]))  # Spot check
    assert C.shape == (2, 3, 3)
    assert type(C) is field
    assert array_equal(A @ B, np.matmul(A, B))


def test_nd_nd(field):
    dtype = random.choice(field.dtypes)
    A = field.Random((2, 3, 4), dtype=dtype)
    B = field.Random((2, 4, 3), dtype=dtype)
    C = A @ B
    assert array_equal(C[0, 0, 0], np.sum(A[0, 0, :] * B[0, :, 0]))  # Spot check
    assert C.shape == (2, 3, 3)
    assert type(C) is field
    assert array_equal(A @ B, np.matmul(A, B))


def test_vectors(field_matrix_multiply):
    GF, X, Y, Z = (
        field_matrix_multiply["GF"],
        field_matrix_multiply["X"],
        field_matrix_multiply["Y"],
        field_matrix_multiply["Z"],
    )
    for x, y, z_truth in zip(X, Y, Z):
        dtype = random.choice(GF.dtypes)
        x = x.astype(dtype)
        y = y.astype(dtype)
        z = x @ y
        assert np.array_equal(z, z_truth)
        assert type(z) is GF


def integer_product(A, B):
    return A.view(np.ndarray).astype(np.int64) @ B.view(np.ndarray).astype(np.int64) % 2


@pytest.fixture
def packed_calls(monkeypatch):
    """Compile GF(2) and record the shapes multiplied by the packed kernel."""
    # Other tests can leave GF(2) in pure-Python mode, which doesn't use the kernel
    previous = galois.GF2.ufunc_mode
    galois.GF2.compile("auto")
    product = galois.GF2._matmul._product
    multiply = product._multiply
    calls = []

    def record(a, b):
        calls.append((a.shape, b.shape))
        return multiply(a, b)

    monkeypatch.setattr(product, "_multiply", record)
    yield calls
    galois.GF2.compile(previous)


# Rows are packed into bytes and padded to 64-bit words. Include sizes on both sides of each boundary. The rows of A and
# B are packed separately, so vary one size at a time.
@pytest.mark.parametrize(
    "inner, n",
    [(inner, 128) for inner in (1, 7, 8, 9, 63, 64, 65, 129)] + [(65, n) for n in (129, 135, 191, 192, 193)],
)
def test_gf2_packed(packed_calls, inner, n):
    m = -(-(2**19) // (inner * n))  # The fewest rows that use the kernel
    A = galois.GF2.Random((m, inner), seed=1)
    B = galois.GF2.Random((inner, n), seed=2)
    A_original, B_original = A.copy(), B.copy()
    C = A @ B
    assert packed_calls == [((m, inner), (inner, n))]
    assert type(C) is galois.GF2 and C.dtype == np.uint8
    assert C.flags.c_contiguous and C.flags.writeable
    assert np.array_equal(C, integer_product(A, B))
    assert np.array_equal(A, A_original) and np.array_equal(B, B_original)


@pytest.mark.parametrize(
    "shape_a, shape_b",
    [
        ((200, 200), (200, 127)),  # Too few columns
        ((63, 64), (64, 128)),  # Too few multiplications
        ((1000,), (1000, 1000)),
        ((1000, 1000), (1000,)),
        ((2, 130, 130), (130, 130)),
        ((130, 0), (0, 130)),
    ],
)
def test_gf2_not_packed(packed_calls, shape_a, shape_b):
    A = galois.GF2.Random(shape_a, seed=1)
    B = galois.GF2.Random(shape_b, seed=2)
    C = A @ B
    assert packed_calls == []
    assert type(C) is galois.GF2
    assert np.array_equal(C, integer_product(A, B))


def test_gf2_python_calculate(packed_calls):
    A = galois.GF2.Random((130, 130), seed=1)
    galois.GF2.compile("python-calculate")  # The fixture restores the mode
    C = A @ A
    assert packed_calls == []
    assert np.array_equal(C, integer_product(A, A))


@pytest.mark.parametrize("dtype_a", galois.GF2.dtypes)
@pytest.mark.parametrize("dtype_b", [np.uint8, np.int16, np.int64])
def test_gf2_packed_dtypes(packed_calls, dtype_a, dtype_b):
    # Smaller products use BLAS, so they show which data type to expect
    A = galois.GF2.Random((129, 129), seed=1, dtype=dtype_a)
    B = galois.GF2.Random((129, 129), seed=2, dtype=dtype_b)
    C = A @ B
    assert C.dtype == (A[:2, :2] @ B[:2, :2]).dtype
    assert np.array_equal(C, integer_product(A, B))
    assert np.matmul(A, B, dtype=np.int32).dtype == np.int32
    assert len(packed_calls) == 2


def test_gf2_packed_layouts(packed_calls):
    m, n = 65, 129
    A = galois.GF2.Random((m, n), seed=1)
    B = galois.GF2.Random((n, n), seed=2)
    padded = galois.GF2.Ones((2 * m, 2 * n))
    padded[::2, ::2] = A
    for a in (A, galois.GF2(np.asfortranarray(A)), A[::-1, ::-1], padded[::2, ::2]):
        for b in (B, B.T, B[::-1, ::-1]):
            assert np.array_equal(a @ b, integer_product(a, b))
    assert len(packed_calls) == 12


def test_gf2_packed_out(packed_calls):
    A = galois.GF2.Random((65, 129), seed=1)
    B = galois.GF2.Random((129, 129), seed=2)
    expected = integer_product(A, B)
    out = galois.GF2.Zeros((65, 129), dtype=np.int64)
    assert np.matmul(A, B, out=out) is out
    assert np.array_equal(out, expected)
    with pytest.raises(ValueError):
        np.matmul(A, B, out=galois.GF2.Zeros((129, 128)))
    # The output may overlap an input
    assert np.matmul(A, B, out=A) is A
    assert np.array_equal(A, expected)
    assert len(packed_calls) == 3


def test_gf2_packed_out_not_broadcast(packed_calls):
    # NumPy could broadcast a product with one row to more rows
    A = galois.GF2.Random((1, 4096), seed=1)
    B = galois.GF2.Random((4096, 128), seed=2)
    with pytest.raises(ValueError):
        np.matmul(A, B, out=galois.GF2.Zeros((2, 128)))
    assert len(packed_calls) == 1


def test_gf2_packed_out_casting(packed_calls):
    A = galois.GF2.Random((129, 129), seed=1, dtype=np.int64)
    out = galois.GF2.Zeros((129, 129), dtype=np.uint8)
    with pytest.raises(TypeError):
        np.matmul(A, A, out=out)
    assert np.matmul(A, A, out=out, casting="unsafe") is out
    assert np.array_equal(out, integer_product(A, A))
    assert len(packed_calls) == 2


def test_gf2_packed_shape_mismatch():
    with pytest.raises(ValueError):
        galois.GF2.Ones((130, 130)) @ galois.GF2.Ones((131, 130))
