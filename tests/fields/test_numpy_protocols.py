"""
Regression tests for NumPy protocol dispatch on field arrays.
"""

import numpy as np
import pytest

import galois
from galois._domains import _convolution
from galois._domains import _linalg as _domain_linalg
from galois._domains import _ufunc as _domain_ufunc
from galois._fields import _fft, _gf2_linalg
from galois._fields import _linalg as _field_linalg
from galois._fields import _ufunc as _field_ufunc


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


def test_insert_values():
    field = galois.GF(9)
    a = field([0, 1])
    for result in (np.insert(a, 1, "1"), np.insert(a, 1, values="1"), np.insert(a, obj=1, values=1)):
        assert type(result) is field
        assert result.tolist() == [0, 1, 1]

    options = {"obj": 1, "values": ["x"]}
    assert np.insert(a, **options).tolist() == [0, 3, 1]
    assert options == {"obj": 1, "values": ["x"]}
    assert a.tolist() == [0, 1]


def test_insert_invalid_arguments():
    a = galois.GF(9)([0, 1])
    with pytest.raises(ValueError):
        np.insert(a, 1, 9)
    with pytest.raises(ValueError):
        np.insert(a, obj=1, values=9)
    with pytest.raises(TypeError):
        np.insert(a, 1)
    with pytest.raises(TypeError):
        np.insert(a, 1, 1, values=1)


@pytest.mark.parametrize("operation", [np.stack, np.concatenate])
def test_foreign_array_function(operation):
    sentinel = object()

    class Foreign:
        def __array_function__(self, func, types, args, kwargs):
            return sentinel

    assert operation((galois.GF2([1]), Foreign())) is sentinel


def test_foreign_array_ufunc():
    sentinel = object()

    class Foreign:
        def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
            assert ufunc is np.bitwise_or
            assert method == "__call__"
            return sentinel

    assert np.bitwise_or(galois.GF2([1]), Foreign()) is sentinel


def test_domain_registration():
    fields = [galois.GF(order) for order in (2, 3, 7, 11, 13, 16, 256, 9, 3**5, 2**100)]
    assert fields[0] is galois.GF2
    for field in fields:
        ufuncs, functions = field._ufuncs, field._functions
        assert galois.GF(field.order) is field
        assert field._ufuncs is ufuncs and field._functions is functions
    fields.extend([galois.GF(16, primitive_element=4), galois.GF(16, irreducible_poly=25)])

    assert len({id(field._functions) for field in fields}) == len(fields)
    assert len({id(field._ufuncs) for field in fields}) == len(fields)
    for field in fields:
        assert {ufunc: type(op) for ufunc, op in field._ufuncs.items()} == {
            np.add: _domain_ufunc.Add,
            np.negative: _domain_ufunc.Negative,
            np.subtract: _domain_ufunc.Subtract,
            np.multiply: _domain_ufunc.Multiply,
            np.reciprocal: _domain_ufunc.Reciprocal,
            np.floor_divide: _domain_ufunc.Divide,
            np.true_divide: _domain_ufunc.Divide,
            np.divmod: _field_ufunc.Divmod,
            np.remainder: _field_ufunc.Remainder,
            np.power: _domain_ufunc.Power,
            np.square: _domain_ufunc.Square,
            np.log: _field_ufunc.Log,
            np.sqrt: _field_ufunc.Sqrt,
            np.matmul: _domain_ufunc.Matmul,
        }
        assert field._functions.keys() == {
            np.convolve,
            np.fft.fft,
            np.fft.ifft,
            np.dot,
            np.vdot,
            np.inner,
            np.outer,
            np.kron,
            np.linalg.det,
            np.linalg.matrix_rank,
            np.linalg.solve,
            np.linalg.inv,
        }
        assert field._matmul._product.domain is field
        matrix_product = _gf2_linalg.GF2MatrixProduct if field is galois.GF2 else _domain_linalg.MatrixProduct
        assert type(field._matmul._product) is matrix_product
        for operation, implementation in {
            np.convolve: _convolution.Convolve,
            np.fft.fft: _fft.FFT,
            np.fft.ifft: _fft.IFFT,
            np.dot: _domain_linalg.Dot,
            np.vdot: _domain_linalg.VDot,
            np.inner: _domain_linalg.Inner,
            np.outer: _domain_linalg.Outer,
            np.kron: _domain_linalg.Kron,
            np.linalg.det: _field_linalg.Determinant,
            np.linalg.matrix_rank: _field_linalg.MatrixRank,
            np.linalg.solve: _field_linalg.Solve,
            np.linalg.inv: _gf2_linalg.GF2Inverse if field is galois.GF2 else _field_linalg.Inverse,
        }.items():
            assert type(field._functions[operation]) is implementation
        assert field._native.domain is field
        assert field._ufuncs[np.divide] is field._divide
        assert field._ufuncs[np.mod] is field._remainder
        assert field._functions[np.fft.fft] is field._fft
        assert field._functions[np.fft.ifft] is field._ifft
        for operation in field._ufuncs.values():
            assert operation.domain is field
        for operation in field._functions.values():
            assert operation.domain is field
        assert field._ufuncs[np.multiply] is field._multiply
        assert field._ufuncs[np.floor_divide] is field._ufuncs[np.true_divide]
        assert field._functions[np.convolve] is field._convolve
        a = field([1, 1])
        assert type(a * a) is field
        assert np.convolve(a, a).tolist() == [1, 2 % field.characteristic, 1]


def test_registration_across_modes():
    field = galois.GF(11)
    previous = field.ufunc_mode
    functions, ufuncs = field._functions, field._ufuncs
    multiply, dot = ufuncs[np.multiply], functions[np.dot]
    a = field([7, 8])
    try:
        for mode in field.ufunc_modes:
            field.compile(mode)
            assert (a * a).tolist() == [5, 9]
            assert a.dot(a) == 3
            assert field._functions is functions and functions[np.dot] is dot
            assert field._ufuncs is ufuncs and ufuncs[np.multiply] is multiply
    finally:
        field.compile(previous)


@pytest.mark.parametrize("order", [2, 7, 257, 16, 27, 2**100, 36893488147419103183])
def test_product_arithmetic(order):
    field = galois.GF(order)
    modulus = order if field.is_prime_field else None
    assert field._convolve.modulus == modulus
    a = field([[field.characteristic if modulus is None else order - 1]])
    for operation in (np.dot, np.vdot, np.inner, np.outer, np.matmul):
        product = field._matmul._product if operation is np.matmul else field._functions[operation]
        assert product.modulus == modulus
        assert operation(a, a).item() == (a * a).item()
