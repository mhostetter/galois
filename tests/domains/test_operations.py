"""
Exercise shared NumPy dispatch with only a subset of the field operations.
"""

import numpy as np
import pytest

import galois
from galois._domains import _linalg, _modular, _modular_linalg, _operations, _ufunc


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
    assert Domain._native.domain is Domain
    assert not Domain._ufuncs and not Domain._functions


def test_ufunc_without_field_metadata():
    class Domain(galois.Array, characteristic=12, order=12):
        pass

    Domain._name = "TestDomain"
    Domain._ufunc_modes = ["python-calculate"]
    Domain.compile("python-calculate")
    multiply = _ufunc.Multiply(Domain, calculate=_modular.multiply)
    _operations.initialize_operations(Domain, {np.multiply: multiply}, {})

    a = Domain._view(np.array([5, 8], dtype=np.uint8))
    result = np.multiply(a, a)
    assert type(result) is Domain
    assert result.dtype == a.dtype
    assert result.tolist() == [1, 4]

    out = np.array([9, 9], dtype=np.uint8)
    assert np.multiply(a, 15, where=[True, False], out=out) is out
    assert out.tolist() == [3, 9]

    with pytest.raises(NotImplementedError, match="on TestDomain arrays"):
        np.multiply(a, a, order="C")


@pytest.mark.parametrize("modulus", [12, None])
def test_products_without_field_metadata(modulus):
    class Domain(galois.Array, characteristic=12, order=12):
        @classmethod
        def _convert_array_like(cls, x, verify=True):
            # Generic vdot converts the initial value of the sum to a domain scalar.
            return x

    Domain._ufunc_modes = ["python-calculate"]
    Domain.compile("python-calculate")
    Domain._add = _ufunc.Add(Domain, calculate=_modular.add)
    Domain._multiply = _ufunc.Multiply(Domain, calculate=_modular.multiply)
    product = _linalg.MatrixProduct(Domain, modulus=modulus)
    _operations.initialize_operations(
        Domain,
        {np.add: Domain._add, np.multiply: Domain._multiply, np.matmul: _ufunc.Matmul(Domain, product=product)},
        {
            np.dot: _linalg.Dot(Domain, modulus=modulus),
            np.vdot: _linalg.VDot(Domain, modulus=modulus),
            np.inner: _linalg.Inner(Domain, modulus=modulus),
            np.outer: _linalg.Outer(Domain, modulus=modulus),
            np.kron: _linalg.Kron(Domain),
        },
    )

    x = np.array([[5, 8], [7, 11]], dtype=object)
    y = np.array([[4, 3], [2, 9]], dtype=object)
    a, b = Domain._view(x.astype(np.uint8)), Domain._view(y.astype(np.uint8))
    for operation in (np.dot, np.vdot, np.inner, np.outer, np.kron, np.matmul):
        result = operation(a, b)
        expected = operation(x, y) % 12
        assert type(result) is Domain
        assert result.dtype == a.dtype
        assert result.shape == np.shape(expected)
        assert result.tolist() == np.asarray(expected).tolist()

    assert (a @ b).tolist() == [[0, 3], [2, 0]]
    assert (a[0] @ b[0]).shape == ()
    assert np.dot(a, b, out=a) is a
    assert a.tolist() == [[0, 3], [2, 0]]
    assert np.matmul(a, b, out=b, casting="same_kind") is b
    assert b.tolist() == ((x @ y @ y) % 12).tolist()


@pytest.mark.parametrize(
    "modulus, terms, dtype",
    [
        (2**12 + 1, 1, np.float32),
        (2**12 + 2, 1, np.float64),
        (2**26 + 1, 2, np.float64),
        (2**26 + 2, 2, np.int64),
        (3037000500, 1, np.int64),
        (3037000501, 1, np.object_),
    ],
)
def test_modular_product_accumulator(modulus, terms, dtype):
    class Domain(galois.Array, characteristic=modulus, order=modulus):
        pass

    def dot(a, b):
        assert a.dtype == b.dtype == dtype
        return np.dot(a, b)

    a = Domain._view(np.full(terms, modulus - 1, dtype=np.int64))
    result = _modular_linalg.product(a, a, dot, np.int64(modulus), n_sum=np.int64(terms))
    assert type(result) is Domain
    assert result.item() == terms * (modulus - 1) ** 2 % modulus


def test_policy_covers_fields():
    # Without a registration, each field operation must raise rather than run on the integers.
    assert all(_operations.is_unsupported_ufunc(ufunc) for ufunc in galois.GF2._ufuncs)
    assert all(_operations.is_unsupported_function(func) for func in galois.GF2._functions)


@pytest.mark.parametrize(
    "operation",
    [
        lambda x, A: np.einsum("i,i", x, x),
        lambda x, A: np.tensordot(x, x, 1),
        lambda x, A: np.correlate(x, x),
        lambda x, A: np.vander(x),
        lambda x, A: np.polymul(x, x),
        lambda x, A: np.mean(x),
        lambda x, A: np.cov(x),
        lambda x, A: np.ptp(x),
        lambda x, A: np.fft.rfft(x),
        lambda x, A: np.linalg.norm(x),
        lambda x, A: np.linalg.qr(A),
        lambda x, A: np.linalg.pinv(A),
        lambda x, A: np.linalg.eigvals(A),
        lambda x, A: np.cbrt(x),
        lambda x, A: np.log1p(x),
        lambda x, A: np.gcd(x, x),
        lambda x, A: np.float_power(x, 2),
        lambda x, A: np.sign(x),
    ],
)
def test_integer_arithmetic_is_unsupported(operation):
    field = galois.GF(7)
    with pytest.raises(NotImplementedError, match=r"is not supported on GF\(7\) arrays"):
        operation(field([3, 5]), field([[1, 2], [3, 4]]))


@pytest.mark.parametrize("name", ["vecdot", "matvec", "vecmat", "linalg.vecdot"])
def test_new_products_are_unsupported(name):
    operation = np
    for attribute in name.split("."):
        operation = getattr(operation, attribute, None)
    if operation is None:
        pytest.skip(f"This NumPy version does not have {name}.")
    a = galois.GF(7)([[1, 2], [3, 4]])
    with pytest.raises(NotImplementedError, match=r"is not supported on GF\(7\) arrays"):
        operation(a, a)


def test_unknown_numpy_operations_are_unsupported():
    def future(x):
        """
        Stand in for a function added by a later NumPy version.
        """

    future.__module__ = "numpy.linalg"
    x = galois.GF(7)([3, 5])
    with pytest.raises(NotImplementedError, match="future"):
        x.__array_function__(future, (type(x),), (x,), {})


def test_native_operations_remain_available():
    field = galois.GF(7)
    x = field([3, 5, 1, 6])
    A = field([[1, 2], [3, 4]])
    assert np.array_equal(np.linalg.matrix_power(A, 3), A @ A @ A)
    assert np.array_equal(np.linalg.multi_dot([A, A, A]), A @ A @ A)
    assert np.diff(x).tolist() == [2, 3, 5]
    assert np.cumsum(x).tolist() == [3, 1, 2, 1]
    assert np.bincount(x).tolist() == [0, 1, 0, 1, 0, 1, 1]
    assert np.unique(x).tolist() == [1, 3, 5, 6]
    assert np.max(x) == 6
    assert np.clip(x, 2, 5).tolist() == [3, 5, 2, 5]
    assert np.histogram(x, bins=[0, 4, 7])[0].tolist() == [2, 2]
    assert np.isin(x, [1, 3]).tolist() == [True, False, True, False]


def test_other_ufuncs_receive_integers():
    x = galois.GF(7)([3, 5])
    assert np.frompyfunc(lambda a: a + 100, 1, 1)(x).tolist() == [103, 105]
    assert np.vectorize(lambda a: int(a) + 100)(x).tolist() == [103, 105]


def test_numpy_testing_functions():
    x = galois.GF(7)([3, 5])
    np.testing.assert_array_equal(x, x)
    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(x, x[::-1])


def test_restricted_dispatch(restricted):
    a = restricted([3, 4])
    for result, expected in [(a * a, [2, 2]), (a & a, [3, 4]), (np.concatenate((a, a)), [3, 4, 3, 4])]:
        assert type(result) is restricted
        assert result.tolist() == expected
    comparison = a == 3
    assert type(comparison) is np.ndarray
    assert comparison.tolist() == [True, False]


@pytest.mark.parametrize(
    "operation", [np.sqrt, np.log, np.fft.fft, np.fft.ifft, np.linalg.inv, np.linalg.matrix_rank, np.linalg.det]
)
def test_unavailable_unary(restricted, operation):
    with pytest.raises(NotImplementedError, match=operation.__name__):
        operation(restricted.Identity(2))


@pytest.mark.parametrize(
    "operation",
    [
        np.add,
        np.divide,
        np.mod,
        np.matmul,
        np.dot,
        galois.Array.dot,
        np.linalg.solve,
        np.vdot,
        np.inner,
        np.outer,
        np.kron,
    ],
)
def test_unavailable_binary(restricted, operation):
    a = restricted.Identity(2)
    with pytest.raises(NotImplementedError, match=operation.__name__):
        operation(a, a)


def test_unavailable_convolve(restricted):
    a = restricted([1, 2])
    with pytest.raises(NotImplementedError, match="convolve"):
        np.convolve(a, a)


def test_unavailable_methods(restricted):
    a = restricted([1, 2])
    with pytest.raises(NotImplementedError, match="add"):
        np.add.accumulate(a)
    with pytest.raises(NotImplementedError, match="add"):
        np.add.reduceat(a, [0])
    with pytest.raises(NotImplementedError, match="add"):
        np.add.outer(a, a)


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


class _Declines(np.ndarray):
    def __array_function__(self, func, types, args, kwargs):
        return NotImplemented

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        return NotImplemented


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("field_out", [False, True])
@pytest.mark.parametrize("operation", [np.dot, np.add])
def test_declining_override_preserves_output(restricted, operation, field_out, reverse):
    a = restricted([4, 4])
    b = np.asarray(a).view(_Declines)
    out = np.ones(() if operation is np.dot else 2, dtype=a.dtype)
    if field_out:
        a, out = np.asarray(a), restricted(out)
    if reverse:
        a, b = b, a

    with pytest.raises((NotImplementedError, TypeError)):
        operation(a, b, out=out)
    assert np.all(np.asarray(out) == 1)


def test_inherited_ndarray_fallback(restricted):
    class Plain(np.ndarray):
        pass

    a = restricted([4, 4])
    out = np.array(1, dtype=a.dtype).view(Plain)
    with pytest.raises(NotImplementedError, match="dot"):
        np.dot(a, np.asarray(a).view(_Declines), out=out)
    assert out.item() == 1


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
    assert np.dot(a, other, out=np.empty((), dtype=a.dtype)) is np.dot

    class Handles(np.ndarray):
        def __array_function__(self, func, types, args, kwargs):
            return func

    assert np.dot(a, np.asarray(a).view(Handles)) is np.dot
    # Older NumPy versions do not dispatch on where.
    if np.add(np.ones(1), 1, where=other) is np.add:
        assert np.add(a, a, where=other) is np.add
