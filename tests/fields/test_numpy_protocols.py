"""
Regression tests for NumPy protocol dispatch on field arrays.
"""

import numpy as np
import pytest

import galois


def test_field_operations():
    field = galois.GF(11)
    a, b = field([2, 3]), field([4, 5])
    matrix = field([[1, 2], [0, 1]])

    def check(result, expected):
        assert type(result) is field
        assert result.dtype == a.dtype
        assert result.shape == np.shape(expected)
        np.testing.assert_array_equal(np.asarray(result), expected)

    for result in (np.multiply(a, b), a * b):
        check(result, [8, 4])
    for result in (np.power(a, 2), a**2, np.square(a)):
        check(result, [4, 9])
    with pytest.raises(TypeError):
        a ** field(2)
    for result in (np.add.reduce(a), a.sum()):
        check(result, 5)
    for result in (np.dot(a, b), a.dot(b), np.inner(a, b), np.vdot(a, b)):
        check(result, 1)
    for result in (np.matmul(matrix, a), matrix @ a):
        check(result, [8, 3])
    check(np.outer(a, b), [[8, 10], [1, 4]])
    check(np.kron(a, b), [8, 10, 1, 4])
    check(np.convolve(a, b), [8, 0, 4])
    check(np.fft.fft(a), [5, 10])
    check(np.fft.ifft(field([5, 10])), [2, 3])
    check(np.linalg.det(matrix), 1)
    check(np.linalg.inv(matrix), [[1, 9], [0, 1]])
    check(np.linalg.solve(matrix, a), [7, 3])
    assert np.linalg.matrix_rank(matrix) == 2


@pytest.mark.parametrize("operation", [np.dot, galois.Array.dot, np.matmul])
def test_product_output(operation):
    field = galois.GF(11)
    a = field([[4]])
    for out in (field.Zeros((1, 1)), np.zeros_like(np.asarray(a))):
        assert operation(a, a, out=out) is out
        assert out.tolist() == [[5]]
    other = galois.GF(13).Ones((1, 1))
    with pytest.raises(TypeError):
        operation(a, a, out=other)
    assert other.tolist() == [[1]]


def test_native_dispatch():
    field = galois.GF(11)
    a = field([7, 8])
    for result, expected in [
        (np.concatenate((a, a)), [7, 8, 7, 8]),
        (np.broadcast_to(a, (2, 2)), [[7, 8], [7, 8]]),
        (np.trace(field([[7, 0], [0, 8]])), 4),
        (np.insert(a, 1, "3"), [7, 3, 8]),
    ]:
        assert type(result) is field
        assert result.dtype == a.dtype
        assert result.tolist() == expected
    assert type(np.copy(a)) is np.ndarray
    comparison = a == np.array([7, 0])
    assert type(comparison) is np.ndarray
    assert comparison.dtype == bool
    assert comparison.tolist() == [True, False]
    with pytest.raises(NotImplementedError):
        np.packbits(a)
    with pytest.raises(NotImplementedError):
        np.sin(a)


def test_foreign_array_function():
    sentinel = object()

    class Foreign:
        def __array_function__(self, func, types, args, kwargs):
            return sentinel

    assert np.stack((galois.GF2([1]), Foreign())) is sentinel
