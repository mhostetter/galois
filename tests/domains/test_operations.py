"""
Exercise shared NumPy dispatch with only a subset of the field operations.
"""

import numpy as np
import pytest

import galois
from galois._domains import _operations


@pytest.fixture
def restricted(monkeypatch):
    field = galois.GF(7)
    monkeypatch.setattr(field, "_ufuncs", {np.multiply: field._multiply})
    monkeypatch.setattr(field, "_functions", {})
    return field


def test_native_setup():
    class Domain:
        pass

    _operations.initialize_operations(Domain, {}, {})
    assert Domain._native.field is Domain
    assert not Domain._ufuncs and not Domain._functions


def test_policy_covers_fields():
    assert galois.GF2._ufuncs.keys() <= _operations.DOMAIN_UFUNCS
    assert galois.GF2._functions.keys() <= _operations.DOMAIN_FUNCTIONS


def test_restricted_dispatch(restricted):
    a = restricted([3, 4])
    for result, expected in [(a * a, [2, 2]), (a & a, [3, 4]), (np.concatenate((a, a)), [3, 4, 3, 4])]:
        assert type(result) is restricted
        assert result.tolist() == expected
    comparison = a == 3
    assert type(comparison) is np.ndarray
    assert comparison.tolist() == [True, False]


@pytest.mark.parametrize("operation", [np.sqrt, np.log, np.fft.fft, np.fft.ifft, np.linalg.inv, np.linalg.matrix_rank])
def test_unavailable_unary(restricted, operation):
    with pytest.raises(NotImplementedError, match=operation.__name__):
        operation(restricted.Identity(2))


@pytest.mark.parametrize("operation", [np.add, np.divide, np.mod, np.matmul, np.dot, galois.Array.dot, np.linalg.solve])
def test_unavailable_binary(restricted, operation):
    a = restricted.Identity(2)
    with pytest.raises(NotImplementedError, match=operation.__name__):
        operation(a, a)


def test_unavailable_writes(restricted):
    a = restricted([2, 3])
    out = restricted([5, 6])
    with pytest.raises(NotImplementedError):
        np.add(a, a, where=[True, False], out=out)
    with pytest.raises(NotImplementedError):
        np.add.reduce(a, out=out[:1].reshape(()))
    with pytest.raises(NotImplementedError):
        np.add.at(a, [0], a[:1])
    with pytest.raises(NotImplementedError):
        np.dot(a, a, out=out[:1].reshape(()))
    assert a.tolist() == [2, 3]
    assert out.tolist() == [5, 6]


def test_unavailable_operands(restricted):
    class Plain(np.ndarray):
        pass

    a = restricted([1])
    for other in (1, np.int64(1), np.array([1]), np.array([1]).view(Plain), galois.GF2([1])):
        with pytest.raises(NotImplementedError):
            np.add(a, other)
        with pytest.raises(NotImplementedError):
            np.convolve(a, other)


def test_foreign_dispatch(restricted):
    class Foreign:
        def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
            return ufunc

        def __array_function__(self, func, types, args, kwargs):
            return func

    a = restricted([1])
    other = Foreign()
    assert np.add(a, other) is np.add
    assert np.add(a, a, out=other) is np.add
    assert np.convolve(a, other) is np.convolve
    # Older NumPy versions do not dispatch on where.
    if np.add(np.ones(1), 1, where=other) is np.add:
        assert np.add(a, a, where=other) is np.add
