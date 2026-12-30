"""
Tests for bit-packed GF(2) arrays.

Most tests apply the same operation to a GF2 array and to its bit-packed equivalent. The results must have the same
elements, or both operations must raise the same error. Random tests use fixed seeds, so failures are reproducible.
"""

import copy
import functools
import importlib
import itertools
import operator as ops
import pickle

import numpy as np
import pytest

import galois
from galois import GF2, GF2BP

# Lengths on both sides of byte boundaries
LENGTHS = [1, 2, 3, 7, 8, 9, 15, 16, 17]


# Cover both sides of the byte and 64-bit word boundaries
SIZES = [1, 7, 8, 9, 63, 64, 65, 127, 128, 129]


def assert_equivalent(result, expected, context=""):
    """
    Verify the elements, shape and internal consistency of a result computed from bit-packed arrays.
    """
    if isinstance(expected, (tuple, list)):
        assert isinstance(result, (tuple, list)), context
        assert len(result) == len(expected), context
        for x, y in zip(result, expected):
            assert_equivalent(x, y, context)
        return

    if isinstance(result, GF2BP):
        assert isinstance(expected, GF2), f"Only field elements can be packed: {context}"
        packed = result.view(np.ndarray)
        assert packed.dtype == np.uint8, context
        assert result.shape == expected.shape, context
        # Stray bits after the last element would corrupt later operations
        assert np.array_equal(packed, np.packbits(expected.view(np.ndarray), axis=result._axis)), context
        result = np.unpackbits(result)
    result, expected = np.asarray(result), np.asarray(expected)
    assert result.shape == expected.shape, context
    if expected.dtype.kind == "f":
        assert np.array_equal(result, expected, equal_nan=True), context
    else:
        assert np.array_equal(result, expected), context


def assert_same_behavior(function, arrays, packed, context=""):
    """
    Verify that a function has the same result, or raises the same error, for GF2 arrays and bit-packed arrays.
    """
    originals = [a.copy() for a in arrays]
    try:
        expected = function(*arrays)
    except Exception as error:
        with pytest.raises(type(error)):
            function(*packed)
            pytest.fail(f"{type(error).__name__} was not raised: {context}")
        expected = None
    else:
        assert_equivalent(function(*packed), expected, context)
    for x, a in zip(packed, originals):
        assert_equivalent(x, a, f"The input was modified: {context}")
    return expected


def random_shape(rng, min_ndim=1, max_ndim=4):
    return tuple(
        int(n) for n in rng.choice(LENGTHS[:6] if max_ndim > 3 else LENGTHS, rng.integers(min_ndim, max_ndim + 1))
    )


def random_pack(a, rng):
    return np.packbits(a, axis=int(rng.integers(-a.ndim, a.ndim)))


def random_pair(shape, rng):
    a = GF2.Random(shape, seed=rng)
    return a, random_pack(a, rng)


@pytest.fixture(params=["jit-calculate", "python-calculate"])
def ufunc_mode(request):
    GF2BP.compile(request.param)
    yield request.param
    GF2BP.compile("auto")


def random_invertible(n, seed):
    """Multiply random unit triangular matrices and permute the rows, so that pivoting is necessary."""
    rng = np.random.default_rng(seed)
    lower = np.tril(rng.integers(0, 2, (n, n)), -1) + np.eye(n, dtype=int)
    upper = np.triu(rng.integers(0, 2, (n, n)), 1) + np.eye(n, dtype=int)
    return GF2((lower @ upper % 2)[rng.permutation(n)])


###############################################################################
# Conversion
###############################################################################


@pytest.mark.parametrize("dtype", [np.uint8, np.int64])
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_conversion(ndim, dtype):
    rng = np.random.default_rng(1)
    for _ in range(30):
        shape = random_shape(rng, min_ndim=ndim, max_ndim=ndim)
        a = GF2.Random(shape, seed=rng, dtype=dtype)
        for axis in range(-ndim, ndim):
            x = np.packbits(a, axis=axis)
            assert type(x) is GF2BP
            assert x._axis == axis
            assert x.shape == shape
            assert x.nbytes == a.size // shape[axis] * ((shape[axis] + 7) // 8)
            assert_equivalent(x, a)

            unpacked = np.unpackbits(x)
            assert type(unpacked) is GF2
            assert not np.shares_memory(unpacked, a)
            assert np.array_equal(unpacked, a)
            assert np.array_equal(np.unpackbits(x, axis=axis, count=shape[axis]), a)
        # The last axis is packed by default
        assert np.packbits(a)._axis == -1


def test_conversion_of_converted_arrays():
    a = GF2.Random((3, 10), seed=1)
    x = np.packbits(a)
    assert np.packbits(x) is x
    assert np.unpackbits(a) is a


def test_conversion_errors():
    x = np.packbits(GF2.Random((2, 10), seed=1))
    with pytest.raises(ValueError, match="along a different axis"):
        np.unpackbits(x, axis=0)
    with pytest.raises(ValueError, match="different axis element count"):
        np.unpackbits(x, count=16)
    with pytest.raises(NotImplementedError, match="bitorder"):
        np.packbits(GF2([1, 0]), bitorder="little")
    with pytest.raises(NotImplementedError, match="bitorder"):
        np.unpackbits(x, bitorder="little")
    with pytest.raises(NotImplementedError):
        np.packbits(galois.GF(4)([1, 2, 3]))


def test_constructors():
    for n in LENGTHS:
        for result, expected in [
            (GF2BP.Identity(n), GF2.Identity(n)),
            (GF2BP.Zeros((3, n)), GF2.Zeros((3, n))),
            (GF2BP.Ones((3, n)), GF2.Ones((3, n))),
            (GF2BP.Ones(n), GF2.Ones(n)),
        ]:
            assert type(result) is GF2BP
            assert_equivalent(result, expected)
    with pytest.raises(NotImplementedError, match="limited functionality"):
        GF2BP.Random((10, 10))
    with pytest.raises(NotImplementedError, match="limited functionality"):
        GF2BP([1, 0, 1])


def test_repr():
    assert repr(np.packbits(GF2(0))) == "GF([0], order=2, bitpacked)"
    assert repr(np.packbits(GF2([1, 0, 1]))) == "GF([160], order=2, bitpacked)"
    # Long arrays are wrapped, with the suffix on its own line
    assert repr(np.packbits(GF2.Ones(400))).endswith("order=2, bitpacked)")


###############################################################################
# Arithmetic
###############################################################################


BINARY_OPERATORS = [
    ops.add,
    ops.sub,
    ops.mul,
    ops.truediv,
    ops.floordiv,
    ops.mod,
    divmod,
    ops.and_,
    ops.or_,
    ops.xor,
    ops.eq,
    ops.ne,
    ops.lt,
    ops.ge,
    np.logical_and,
    np.maximum,
]


@pytest.mark.parametrize("operator", BINARY_OPERATORS, ids=lambda f: f.__name__)
def test_binary_operators(operator):
    rng = np.random.default_rng(1)
    for _ in range(60):
        # Remove or shorten axes, so that the arrays are broadcast in every possible way
        shape = random_shape(rng)
        shapes = []
        for _ in range(2):
            start = int(rng.integers(0, len(shape))) if rng.random() < 0.3 else 0
            shapes.append(tuple(1 if rng.random() < 0.2 else n for n in shape[start:]))
        if rng.random() < 0.05:
            shapes[1] = shapes[1][:-1] + (shapes[1][-1] + 1,)  # Usually an error
        a, x = random_pair(shapes[0], rng)
        b, y = random_pair(shapes[1], rng)
        if operator in (ops.truediv, ops.floordiv, ops.mod, divmod) and rng.random() < 0.8:
            b = GF2.Ones(b.shape)
            y = random_pack(b, rng)
        assert_same_behavior(operator, (a, b), (x, y), f"{shapes}, axes {x._axis} and {y._axis}")


@pytest.mark.parametrize("operator", [ops.iadd, ops.isub, ops.imul, ops.itruediv, ops.iand, ops.ior, ops.ixor])
def test_in_place_operators(operator):
    rng = np.random.default_rng(1)
    for _ in range(40):
        shape = random_shape(rng)
        a, x = random_pair(shape, rng)
        b, y = random_pair(tuple(1 if rng.random() < 0.2 else n for n in shape), rng)
        if operator is ops.itruediv:
            b = GF2.Ones(b.shape)
            y = random_pack(b, rng)
        alias, packed_axis = x, x._axis
        a = operator(a, b)
        x = operator(x, y)
        assert x is alias
        assert x._axis == packed_axis
        assert_equivalent(x, a, f"{a.shape}, {b.shape}, axes {x._axis} and {y._axis}")


@pytest.mark.parametrize(
    "function",
    [np.negative, np.positive, np.square, np.sqrt, np.reciprocal, np.absolute, np.logical_not, np.isfinite],
    ids=lambda f: f.__name__,
)
def test_unary_functions(function):
    rng = np.random.default_rng(1)
    for i in range(40):
        a, x = random_pair(random_shape(rng), rng)
        if i % 2:
            # Zeros don't have a reciprocal
            a = GF2.Ones(a.shape)
            x = random_pack(a, rng)
        assert_same_behavior(function, (a,), (x,), f"{a.shape}, axis {x._axis}")


def test_log():
    rng = np.random.default_rng(1)
    for _ in range(20):
        a = GF2.Ones(random_shape(rng))
        x = random_pack(a, rng)
        # The only logarithm is log(1) = 0, so the exponents are packed too
        result = np.log(x)
        assert type(result) is GF2BP
        assert np.array_equal(np.unpackbits(result), np.log(a))
        with pytest.raises(ArithmeticError):
            np.log(x - x)


def test_powers_and_scalars():
    rng = np.random.default_rng(1)
    for i in range(60):
        a, x = random_pair(random_shape(rng), rng)
        if i % 2:
            # Zeros can't be raised to negative powers
            a = GF2.Ones(a.shape)
            x = random_pack(a, rng)
        for exponent in (0, 1, 2, -1, rng.integers(0, 5, a.shape), rng.integers(-3, 5, a.shape[-1])):
            assert_same_behavior(lambda z, exponent=exponent: z**exponent, (a,), (x,), f"{a.shape}, {exponent}")
        for scalar in (0, 1, 2, 3, -1):
            assert_same_behavior(lambda z, scalar=scalar: z * scalar, (a,), (x,), f"{a.shape}, {scalar}")
            assert_same_behavior(lambda z, scalar=scalar: scalar * z, (a,), (x,), f"{a.shape}, {scalar}")


@pytest.mark.parametrize("ufunc", [np.add, np.multiply, np.bitwise_xor, np.true_divide])
def test_ufunc_outputs(ufunc):
    rng = np.random.default_rng(1)
    for _ in range(30):
        a, x = random_pair(random_shape(rng), rng)
        b = GF2.Ones(a.shape) if ufunc is np.true_divide else GF2.Random(a.shape, seed=rng)
        y = random_pack(b, rng)
        expected = ufunc(a, b)
        # The output may have a different packed axis than the inputs, but must be packed
        out = random_pack(GF2.Zeros(a.shape), rng)
        assert ufunc(x, y, out=out) is out
        assert_equivalent(out, expected)
        assert_equivalent(x, a)
        with pytest.raises(TypeError):
            ufunc(x, y, out=GF2.Zeros(a.shape))

        with pytest.raises(ValueError):
            ufunc(x, y, out=np.packbits(GF2.Zeros((*a.shape, 2))))


def test_ufunc_unsupported():
    x = np.packbits(GF2.Random((2, 9), seed=1))
    with pytest.raises(NotImplementedError):
        np.add(x, x, where=np.ones((2, 9), dtype=bool))
    with pytest.raises(NotImplementedError):
        np.add.at(x, 0, 1)
    with pytest.raises(NotImplementedError):
        np.logical_and.at(x, 0, 1)
    with pytest.raises(NotImplementedError):
        np.logical_and(x, x, out=x)
    with pytest.raises(NotImplementedError):
        np.sin(x)
    # Arrays are only packed or unpacked explicitly
    with pytest.raises(TypeError):
        GF2.Ones((2, 9)) + x


@pytest.mark.parametrize("axis_a", [0, 1])
@pytest.mark.parametrize("axis_b", [0, 1])
def test_divide(axis_a, axis_b):
    a = GF2.Random((9, 17), seed=1)
    x = np.packbits(a, axis=axis_a)
    for shape in [(9, 17), (1, 17), (9, 1), (1, 1)]:
        ones = GF2.Ones(shape)
        z = x / np.packbits(ones, axis=axis_b)
        assert z._axis == axis_a
        assert_equivalent(z, a)
        # A single zero in any position is an error
        for index in [(0, 0), (-1, -1)]:
            divisor = ones.copy()
            divisor[index] = 0
            with pytest.raises(ZeroDivisionError):
                x / np.packbits(divisor, axis=axis_b)
            with pytest.raises(ZeroDivisionError):
                np.reciprocal(np.packbits(divisor, axis=axis_b))

    # The result does not share memory with the numerator
    z = x / np.packbits(GF2.Ones((9, 17)), axis=axis_b)
    z[0, 0] = a[0, 0] + GF2(1)
    assert_equivalent(x, a)

    # The numerator is broadcast
    row = GF2.Random(17, seed=2)
    ones = GF2.Ones((9, 17))
    assert np.array_equal(np.unpackbits(np.packbits(row) / np.packbits(ones, axis=axis_b)), row / ones)


@pytest.mark.parametrize("ufunc", [np.add, np.multiply, np.bitwise_xor, np.bitwise_or, np.logical_or, np.maximum])
@pytest.mark.parametrize("method", ["reduce", "accumulate", "reduceat", "outer"])
def test_ufunc_methods(ufunc, method):
    rng = np.random.default_rng(1)
    for _ in range(25):
        shape = random_shape(rng, max_ndim=3)
        a, x = random_pair(shape, rng)
        axis = int(rng.integers(-a.ndim, a.ndim))
        context = f"{shape}, packed axis {x._axis}, axis {axis}"
        function = getattr(ufunc, method)
        if method == "outer":
            b, y = random_pair(random_shape(rng, max_ndim=2), rng)
            assert_same_behavior(function, (a, b), (x, y), f"{context}, {b.shape}")
        elif method == "reduceat":
            indices = rng.integers(0, shape[axis], 3)
            assert_same_behavior(functools.partial(function, indices=indices, axis=axis), (a,), (x,), context)
        else:
            assert_same_behavior(functools.partial(function, axis=axis), (a,), (x,), context)
            if method == "reduce":
                assert_same_behavior(functools.partial(function, axis=axis, keepdims=True), (a,), (x,), context)


###############################################################################
# Linear algebra
###############################################################################


@pytest.mark.parametrize("mode", ["jit-calculate", "python-calculate"])
def test_matmul(mode):
    rng = np.random.default_rng(1)
    GF2BP.compile(mode)
    try:
        for _ in range(100):
            m, k, n = (int(size) for size in rng.choice(LENGTHS + [63, 64, 65], 3))
            stack = random_shape(rng, max_ndim=1) if rng.random() < 0.2 else ()
            shape_a = (k,) if rng.random() < 0.15 else (*stack, m, k)
            # Lengths that differ may still occupy the same number of bytes
            k += int(rng.random() < 0.05)
            shape_b = (k,) if rng.random() < 0.15 else (*stack, k, n)
            a, x = random_pair(shape_a, rng)
            b, y = random_pair(shape_b, rng)
            assert_same_behavior(ops.matmul, (a, b), (x, y), f"{shape_a} @ {shape_b}, axes {x._axis} and {y._axis}")
    finally:
        GF2BP.compile("auto")


@pytest.mark.parametrize("axis_a", [0, 1])
@pytest.mark.parametrize("axis_b", [0, 1])
def test_matmul_word_boundaries(ufunc_mode, axis_a, axis_b):
    rng = np.random.default_rng(1)
    for k in SIZES:
        m, n = (int(size) for size in rng.choice(SIZES, 2))
        a = GF2.Random((m, k), seed=rng)
        b = GF2.Random((k, n), seed=rng)
        x = np.packbits(a, axis=axis_a)
        y = np.packbits(b, axis=axis_b)
        z = x @ y
        assert type(z) is GF2BP
        assert z._axis == axis_a
        assert z.shape == (m, n)
        assert_equivalent(z, a @ b)
        # The inputs are not modified
        assert_equivalent(x, a)
        assert_equivalent(y, b)


@pytest.mark.parametrize("axis", [0, 1])
def test_matmul_mismatched_shapes(axis):
    # Both inner dimensions occupy two bytes when packed
    a, b = GF2.Ones((3, 9)), GF2.Ones((10, 3))
    with pytest.raises(ValueError):
        np.packbits(a, axis=axis) @ np.packbits(b, axis=0)
    with pytest.raises(ValueError):
        np.packbits(a, axis=axis) @ np.packbits(GF2.Ones(10))


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize(
    "name",
    ["row_reduce", "lu_decompose", "plu_decompose", "row_space", "column_space", "left_null_space", "null_space"],
)
def test_decompositions(name, axis):
    rng = np.random.default_rng(1)
    for _ in range(25):
        shape = tuple(int(n) for n in rng.choice(LENGTHS, 2))
        a = GF2.Random(shape, seed=rng)
        # Duplicate rows, so that some matrices don't have full rank
        a[-1] = a[0]
        x = np.packbits(a, axis=axis)
        assert_same_behavior(ops.methodcaller(name), (a,), (x,), str(shape))


@pytest.mark.parametrize("axis", [0, 1])
def test_linear_systems(axis):
    rng = np.random.default_rng(1)
    for n in LENGTHS:
        a = random_invertible(n, seed=n)
        x = np.packbits(a, axis=axis)
        for shape in [(n,), (n, 1), (n, 9)]:
            b, y = random_pair(shape, rng)
            assert_same_behavior(np.linalg.solve, (a, b), (x, y), f"{n}, {shape}")
        assert np.linalg.matrix_rank(x) == n
        assert np.linalg.det(x) == 1
        assert np.linalg.det(np.packbits(GF2.Zeros((n, n)), axis=axis)) == 0
        assert_same_behavior(lambda z: np.linalg.matrix_power(z, 3), (a,), (x,), str(n))


@pytest.mark.parametrize("mode", ["jit-calculate", "python-calculate"])
def test_inverse(mode):
    rng = np.random.default_rng(1)
    GF2BP.compile(mode)
    singular = 0
    try:
        # About 29% of large random matrices are invertible
        for _ in range(100):
            n = int(rng.choice(LENGTHS))
            a, x = random_pair((n, n), rng)
            expected = assert_same_behavior(np.linalg.inv, (a,), (x,), f"{n}, axis {x._axis}")
            singular += expected is None
    finally:
        GF2BP.compile("auto")
    assert 20 < singular < 90


@pytest.mark.parametrize("axis", [0, 1])
def test_inv_word_boundaries(ufunc_mode, axis):
    for n in SIZES:
        a = random_invertible(n, seed=n)
        x = np.packbits(a, axis=axis)
        z = np.linalg.inv(x)
        assert type(z) is GF2BP
        assert z._axis == axis
        assert_equivalent(z, np.linalg.inv(a))
        assert_equivalent(x, a)
        assert np.array_equal(np.unpackbits(x @ z), GF2.Identity(n))


@pytest.mark.parametrize("axis", [0, 1])
def test_inv_singular(axis):
    for n in SIZES[1:]:
        a = random_invertible(n, seed=n)
        a[-1, :] = a[0, :]
        with pytest.raises(np.linalg.LinAlgError):
            np.linalg.inv(np.packbits(a, axis=axis))
    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.inv(np.packbits(GF2.Ones((8, 9)), axis=axis))


def test_inv_stack():
    a = GF2([random_invertible(9, seed=1), random_invertible(9, seed=2)])
    assert np.array_equal(np.unpackbits(np.linalg.inv(np.packbits(a))), np.linalg.inv(a))


###############################################################################
# Shapes
###############################################################################


def random_factors(size, rng):
    """
    Generate a random shape with the given number of elements.
    """
    shape = []
    while size > 1 and rng.random() < 0.8:
        divisors = [n for n in range(1, size + 1) if size % n == 0]
        shape.append(int(rng.choice(divisors)))
        size //= shape[-1]
    shape.append(size)
    if rng.random() < 0.3:
        shape[int(rng.integers(0, len(shape)))] = -1
    return tuple(shape)


@pytest.mark.parametrize("seed", range(5))
def test_reshape(seed):
    rng = np.random.default_rng(seed)
    for _ in range(100):
        a, x = random_pair(random_shape(rng), rng)
        shape = random_factors(a.size, rng)
        order = str(rng.choice(["C", "C", "F", "A"]))
        context = f"{a.shape} to {shape}, order {order}, axis {x._axis}"
        assert_same_behavior(ops.methodcaller("reshape", shape, order=order), (a,), (x,), context)

        # Reshaping a transpose can't always reuse its memory
        assert_same_behavior(ops.methodcaller("reshape", shape), (a.T,), (x.T,), context)


@pytest.mark.parametrize("axis", [0, 1, 2, -1, -2])
def test_transpose_axes(axis):
    a = GF2.Random((3, 10, 17), seed=1)
    x = np.packbits(a, axis=axis)
    for axes in itertools.permutations(range(3)):
        assert_equivalent(x.transpose(axes), a.transpose(axes))
        assert_equivalent(np.packbits(a, axis=axis).transpose(axes).copy() + x.transpose(axes), a.transpose(axes) * 0)


def test_views():
    x = np.packbits(GF2.Random((16, 24), seed=1))
    assert np.shares_memory(x, x.T)
    assert np.shares_memory(x, x.reshape(8, 48))
    assert not np.shares_memory(x, x.reshape(32, 12))


@pytest.mark.parametrize("packed_axis", [0, 1, 2, -1])
@pytest.mark.parametrize("axis", [0, 1, 2, -1])
def test_concatenate(packed_axis, axis):
    rng = np.random.default_rng(1)
    for lengths in [(8, 16), (3, 4), (9, 1, 23), (7, 0, 9), (1,) * 9, (5,)]:
        arrays = []
        for length in lengths:
            shape = [3, 10, 5]
            shape[axis] = length
            arrays.append(GF2.Random(tuple(shape), seed=rng))
        packed = [np.packbits(a, axis=packed_axis) for a in arrays]
        z = np.concatenate(packed, axis=axis)
        expected = np.concatenate(arrays, axis=axis)
        assert type(z) is GF2BP
        assert z._axis == packed_axis
        assert z.shape == expected.shape
        assert_equivalent(z, expected)
        # Unused bits remain zero, which comparisons of packed arrays rely on
        assert np.array_equal(z.view(np.ndarray), np.packbits(expected, axis=packed_axis).view(np.ndarray))


@pytest.mark.parametrize("axis", [0, 1])
def test_concatenate_errors(axis):
    x = np.packbits(GF2.Ones((9, 9)), axis=axis)
    # Lengths 9 and 10 both occupy two bytes when packed
    for shape in [(9, 10), (10, 9)]:
        y = np.packbits(GF2.Ones(shape), axis=axis)
        with pytest.raises(ValueError):
            np.concatenate([x, y], axis=shape.index(9))
    for arrays, join in [([x, x], 2), ([x, x[0]], 0), ([x, np.packbits(GF2.Ones(9))], 0), ([], 0)]:
        with pytest.raises(ValueError):
            np.concatenate(arrays, axis=join)


@pytest.mark.skipif(not hasattr(np.ndarray, "mT"), reason="Requires NumPy 2")
def test_numpy_2_methods():
    a, x = random_pair((2, 9, 10), np.random.default_rng(1))
    assert_equivalent(x.mT, a.mT)
    with pytest.raises(ValueError):
        ops.attrgetter("mT")(np.packbits(GF2.Ones(9)))


@pytest.mark.skipif(np.lib.NumpyVersion(np.__version__) < "2.1.0", reason="Requires NumPy 2.1")
def test_reshape_without_copying():
    x = np.packbits(GF2.Random((4, 16), seed=1))
    assert np.shares_memory(x.reshape(8, 8, copy=False), x)
    with pytest.raises(ValueError):
        x.reshape(16, 4, copy=False)


def concatenate(axis):
    return lambda *arrays: np.concatenate(arrays, axis=axis)


@pytest.mark.parametrize("seed", range(5))
def test_join_and_split(seed):
    rng = np.random.default_rng(seed)
    for _ in range(40):
        shape = random_shape(rng, max_ndim=3)
        axis = int(rng.integers(0, len(shape)))
        packed_axis = int(rng.integers(0, len(shape)))
        arrays, packed = [], []
        for _ in range(rng.integers(1, 5)):
            a = GF2.Random(shape[:axis] + (int(rng.integers(0, 18)),) + shape[axis + 1 :], seed=rng)
            arrays.append(a)
            choice = rng.random()
            # Most arrays share a packed axis, some have a different packed axis, and some are not packed
            packed.append(
                np.packbits(a, axis=packed_axis) if choice < 0.8 else random_pack(a, rng) if choice < 0.9 else a
            )
        context = f"{[a.shape for a in arrays]}, axis {axis}, {[getattr(x, '_axis', None) for x in packed]}"
        joined = assert_same_behavior(concatenate(axis), arrays, packed, context)
        assert_same_behavior(concatenate(None), arrays, packed, context)

        x = np.packbits(joined, axis=packed_axis)
        points = sorted(rng.integers(0, joined.shape[axis] + 1, 2).tolist())
        assert_same_behavior(
            functools.partial(np.split, indices_or_sections=points, axis=axis), (joined,), (x,), context
        )
        assert_equivalent(np.stack([x, x], axis=axis), np.stack([joined, joined], axis=axis), context)


###############################################################################
# Indexing
###############################################################################


# One example of every type of index, for an array with shape (4, 9, 10)
INDEXES = {
    "integer": 1,
    "negative integer": -1,
    "NumPy integer": np.int64(2),
    "0-D array": np.array(2),
    "GF2 element": GF2(1),
    "integers": (1, -2, 9),
    "slice": slice(1, 3),
    "slices": (slice(1, 3), slice(-3, None), slice(None, 9)),
    "step": (slice(None), slice(None, None, 2), slice(1, None, 3)),
    "negative step": (slice(None, None, -1), slice(None, None, -2), slice(8, None, -1)),
    "empty slice": (slice(2, 2), slice(None), slice(5, 1)),
    "integer and slices": (slice(None), 8, slice(None)),
    "slices and integer": (slice(None), slice(None), 8),
    "ellipsis": ...,
    "leading ellipsis": (..., 1),
    "inner ellipsis": (0, ..., 1),
    "empty ellipsis": (slice(None), [0, 1], ..., [2, 3]),
    "empty ellipsis and integer": (slice(None), 1, ..., [2, 3]),
    "empty tuple": (),
    "new axis": None,
    "new axes": (None, slice(None), None, 1, None),
    "list": [0, 2, -1],
    "duplicates": (slice(None), [8, 0, 8], [9, 9, 1]),
    "empty list": [],
    "array": np.array([[0, 1], [3, -1]]),
    "arrays": ([[0], [3]], [1, 8], 9),
    "separated arrays": ([0, 3], slice(1, 9), [1, 8]),
    "adjacent arrays": (slice(None), [0, 8], [1, 9]),
    "array and integer": (slice(None), 8, [1, 9]),
    "np.ix_": np.ix_([0, 3], [8, 1, 0], [9, 7]),
    "mask": np.arange(360).reshape(4, 9, 10) % 7 < 3,
    "row mask": np.array([True, False, False, True]),
    "column mask": (slice(None), slice(None), np.arange(10) % 3 == 1),
    "2-D mask": (np.arange(36).reshape(4, 9) % 5 == 0, slice(1, 9)),
    "empty mask": np.zeros((4, 9, 10), dtype=bool),
}


@pytest.mark.parametrize("axis", [0, 1, 2, -1])
@pytest.mark.parametrize("name", INDEXES)
def test_index_types(name, axis):
    index = INDEXES[name]
    a = GF2.Random((4, 9, 10), seed=1)
    x = np.packbits(a, axis=axis)
    result = x[index]
    assert type(result) is GF2
    assert_equivalent(result, a[index])

    for value in (0, 1, GF2(1), GF2.Random(a[index].shape, seed=2)):
        a[index] = value
        x[index] = value
        assert_equivalent(x, a)
        assert_equivalent(x[index], a[index])


def random_index(shape, rng):
    """Generate a random NumPy index, including some that are out of bounds."""

    def random_item(n):
        kind = rng.choice(["integer", "slice", "slice", "list", "array", "mask", "empty"])
        extra = int(rng.random() < 0.03)
        if kind == "integer":
            return int(rng.integers(-n - extra, n + extra))
        if kind == "slice":
            start, stop = (None if rng.random() < 0.3 else int(rng.integers(-n - 3, n + 4)) for _ in range(2))
            step = int(rng.choice([-9, -2, -1, 1, 1, 2, 3, 8, 9]))
            return slice(start, stop, step)
        if kind == "list":
            return rng.integers(-n - extra, n + extra, 3).tolist()
        if kind == "array":
            return rng.integers(-n - extra, n + extra, (2, 3))
        return rng.integers(0, 2, n + extra).astype(bool) if kind == "mask" else []

    choice = rng.random()
    if choice < 0.08:
        return rng.integers(0, 2, shape).astype(bool)
    if choice < 0.16:
        return np.ix_(*[rng.integers(0, n, rng.integers(1, 4)) for n in shape])

    items = [random_item(n) for n in shape[: rng.integers(0, len(shape) + 1)]]
    if rng.random() < 0.3:
        items = items[:1] + [Ellipsis] + [random_item(n) for n in shape[max(1, len(items)) :][-1:]]
    if rng.random() < 0.25:
        items.insert(rng.integers(0, len(items) + 1), None)
    return items[0] if len(items) == 1 else tuple(items)


@pytest.mark.parametrize("seed", range(10))
def test_indexing_matches_gf2(seed):
    rng = np.random.default_rng(seed)
    for _ in range(300):
        shape = tuple(int(n) for n in rng.integers(1, 20, rng.integers(1, 4)))
        axis = int(rng.integers(-len(shape), len(shape)))
        a = GF2.Random(shape, seed=rng)
        x = np.packbits(a, axis=axis)
        index = random_index(shape, rng)

        try:
            expected = a[index]
        except (IndexError, ValueError) as error:
            with pytest.raises(type(error)):
                x[index]
            with pytest.raises(type(error)):
                x[index] = 0
            assert_equivalent(x, a)
            continue

        result = x[index]
        assert type(result) is GF2
        assert result.shape == expected.shape, (shape, axis, index)
        assert np.array_equal(result, expected), (shape, axis, index)

        # Indexes may contain duplicates, for which the last value is kept
        for value in (GF2.Random(expected.shape, seed=rng), GF2(1), 0):
            a[index] = value
            x[index] = value
            assert_equivalent(x, a), (shape, axis, index)
            # Unused bits remain zero
            assert np.array_equal(x.view(np.ndarray), np.packbits(a, axis=axis).view(np.ndarray))


def test_indexing_values():
    a = GF2.Random((9, 17), seed=1)
    x = np.packbits(a)

    # Packed, broadcast and array-like values
    row = GF2.Random(17, seed=2)
    for value in (np.packbits(row), row, row.tolist(), row.reshape(1, 17)):
        x[2:5] = value
        a[2:5] = row
        assert_equivalent(x, a)

    x[0] += row
    a[0] += row
    assert_equivalent(x, a)

    for index in [0, (0, 0), (slice(None), [1, 2])]:
        with pytest.raises(ValueError):
            x[index] = 2
        with pytest.raises(ValueError):
            x[index] = [1, 0, 1, 1]
    assert_equivalent(x, a)

    # Results are copies
    y = x[0].copy()
    y[:] = 0
    assert_equivalent(x, a)


def test_indexing_errors():
    x = np.packbits(GF2.Random((9, 17), seed=1))
    for index in [(0, 0, 0), (Ellipsis, Ellipsis), 1.0, [0.5], (0, 17), (0, -18), (0, [17]), np.ones(8, bool)]:
        with pytest.raises(IndexError):
            x[index]
        with pytest.raises(IndexError):
            x[index] = 0


@pytest.mark.parametrize("axis", [0, 1])
def test_indexing_read_only(axis):
    a = GF2.Random((10, 20), seed=1)
    x = np.packbits(a, axis=axis)

    # Results are read-only exactly when GF2 returns a view
    for index in [1, np.int64(1), slice(1, 3), ..., None, (slice(None), 3), (slice(None), None), (..., slice(2, 9))]:
        assert np.shares_memory(a[index], a)
        assert not x[index].flags.writeable
        assert x[index].copy().flags.writeable
    for index in [(1, 3), [1, 2], (slice(None), [1, 2]), MASK, np.ix_([1, 2], [3, 4]), (1, [2, 3])]:
        assert not np.shares_memory(a[index], a)
        assert x[index].flags.writeable

    # Writes that would be lost raise an error
    with pytest.raises(ValueError, match="read-only"):
        x[1][3] = 1
    with pytest.raises(ValueError, match="read-only"):
        x[1][2:5] += GF2.Ones(3)
    with pytest.raises(ValueError, match="read-only"):
        np.add(x[1], x[2], out=x[1])
    with pytest.raises(ValueError, match="read-only"):
        for row in x:
            row[:] = 0
    assert_equivalent(x, a)


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize(
    "operator", [ops.iadd, ops.isub, ops.imul, ops.itruediv, ops.ifloordiv, ops.iand, ops.ior, ops.ixor, ops.ipow]
)
@pytest.mark.parametrize("index", [1, slice(1, 4), (slice(None), 3), (2, slice(3, 15)), [1, 3], (2, 3)], ids=str)
def test_indexing_in_place_operators(index, operator, axis):
    a = GF2.Random((10, 20), seed=1)
    x = np.packbits(a, axis=axis)
    other = GF2.Ones(a[index].shape) if operator in (ops.itruediv, ops.ifloordiv) else a[::-1][index].copy()
    if operator is ops.ipow:
        other = 2

    # Equivalent to `x[index] += other`
    x[index] = operator(x[index], other)
    a[index] = operator(a[index], other)
    assert_equivalent(x, a)

    # Selections stay read-only, including after an error
    selected = x[index]
    if not selected.flags.writeable:
        assert operator(selected, other) is selected
        assert not selected.flags.writeable
        with pytest.raises((TypeError, ValueError)):
            operator(selected, "invalid")
        assert not selected.flags.writeable
    assert_equivalent(x, a)


def test_row_reduction_in_place():
    a = GF2.Random((12, 20), seed=1)
    x = np.packbits(a)
    row = 0
    for column in range(20):
        pivots = np.flatnonzero(x[row:, column])
        if pivots.size == 0:
            continue
        pivot = row + pivots[0]
        x[[row, pivot]] = x[[pivot, row]]
        for i in range(12):
            if i != row and x[i, column]:
                x[i] += x[row]
        row += 1
        if row == 12:
            break
    assert_equivalent(x, a.row_reduce())


###############################################################################
# NumPy functions and methods
###############################################################################


MASK = np.random.default_rng(1).integers(0, 2, (10, 20)).astype(bool)


# Each operation must give the same elements for packed and unpacked arrays
OPERATIONS = {
    # Shape
    "T": lambda x: x.T,
    "transpose": lambda x: [x.transpose(), x.transpose(None), x.transpose(1, 0), x.transpose((-1, 0)), np.transpose(x)],
    "swapaxes": lambda x: [x.swapaxes(0, 1), x.swapaxes(1, 1), np.swapaxes(x, 0, -1), np.moveaxis(x, 0, 1)],
    "size": lambda x: [x.size, len(x), x.ndim, np.size(x), np.size(x, 0), np.shape(x)],
    "reshape": lambda x: [x.reshape(-1), x.reshape(20, 10), x.reshape((5, 2, 20)), x.reshape(-1, 8), x.reshape(25, -1)],
    "reshape_order": lambda x: [
        x.reshape(20, 10, order="F"),
        np.reshape(x, (4, 50)),
        np.reshape(x, (4, 50), order="F"),
    ],
    "ravel": lambda x: [x.ravel(), x.ravel("F"), x.flatten(), x.flatten("F"), np.ravel(x)],
    "expand_dims": lambda x: [np.expand_dims(x, 0), np.expand_dims(x, 2), np.expand_dims(x, 1).squeeze()],
    "rot90": lambda x: [np.rot90(x), np.flip(x), np.flipud(x), np.fliplr(x), np.roll(x, 3), np.roll(x, 3, axis=1)],
    "broadcast": lambda x: [np.broadcast_to(x, (3, 10, 20)), *np.broadcast_arrays(x, x[:1])],
    # Copies
    "copy": lambda x: [x.copy(), copy.copy(x), copy.deepcopy(x), pickle.loads(pickle.dumps(x)), np.copy(x), x.view()],
    "like": lambda x: [np.zeros_like(x), np.ones_like(x), np.full_like(x, 1)],
    "GF2": lambda x: [GF2(x), GF2.Ones((10, 20)) + GF2(x)],
    # Elements
    "tolist": lambda x: [x.tolist(), list(x), list(x.flat), x.item(3), x.item(1, 2)],
    "contains": lambda x: [1 in x, 1 in x - x],
    "take": lambda x: [x.take([1, 9], axis=1), np.take(x, [1, 9]), np.compress([True, False, True], x, axis=0)],
    "take_along_axis": lambda x: np.take_along_axis(x, np.argsort(x, axis=1, kind="stable"), axis=1),
    "diagonal": lambda x: [x.diagonal(), np.diag(x), x.trace(), np.trace(x), np.tril(x), np.triu(x)],
    "where": lambda x: [np.where(MASK, x, x + x), np.where(x), np.where(x, 3, 4), np.extract(MASK, x)],
    "nonzero": lambda x: [x.nonzero(), np.argwhere(x), np.flatnonzero(x), np.count_nonzero(x)],
    # Joining and splitting
    "stack": lambda x: [np.stack([x, x]), np.vstack([x, x]), np.hstack([x, x]), np.dstack([x, x]), np.tile(x, 2)],
    "split": lambda x: [np.split(x, 2), np.array_split(x, 3, axis=1), np.hsplit(x, 2)],
    "insert": lambda x: [np.insert(x, 1, 1, axis=1), np.delete(x, 1, axis=1), np.append(x, x), np.repeat(x, 2, axis=1)],
    "pad": lambda x: [np.pad(x, 1), np.resize(x, (4, 7)), np.block([[x, x], [x, x]])],
    # Comparisons
    "equal": lambda x: [x == x.copy(), x == 0, x != 1, x < 1, np.logical_not(x), np.isin(x, [1]), np.maximum(x, x)],
    "array_equal": lambda x: [np.array_equal(x, x), np.array_equal(x, x[:5])],
    # Reductions
    "sum": lambda x: [x.sum(), x.sum(axis=0), np.sum(x, axis=1), x.prod(axis=0), x.cumsum(axis=1), np.cumsum(x)],
    "max": lambda x: [x.max(), x.min(axis=1), x.any(axis=1), x.all(axis=0), np.unique(x)],
    "argmax": lambda x: [x.argmax(axis=1), x.argmin(), x.argsort(axis=1, kind="stable"), np.argmax(x, axis=0)],
    "sort": lambda x: [np.sort(x), np.sort(x, axis=0)],
    # Linear algebra
    "dot": lambda x: [x.dot(x.T), np.dot(x, x.T), np.inner(x, x), np.outer(x, x), x.T @ x],
    "einsum": lambda x: [np.einsum("ij,ij->ij", x, x), np.tensordot(x, x, axes=([1], [1]))],
    "decompose": lambda x: [x.row_reduce(), x.plu_decompose(), x.row_space(), x.null_space(), x.left_null_space()],
    "properties": lambda x: [
        x.additive_order(),
        x.is_square(),
        x.field_trace(),
        (x[:4] @ x[:4].T).characteristic_poly().coeffs,
    ],
}


@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize("name", OPERATIONS)
def test_operations_match_gf2(name, axis):
    a = GF2.Random((10, 20), seed=1)
    x = np.packbits(a, axis=axis)
    assert_equivalent(OPERATIONS[name](x), OPERATIONS[name](a.copy()))
    assert_equivalent(x, a)


MUTATIONS = {
    "fill": lambda x: x.fill(1),
    "sort": lambda x: x.sort(axis=0),
    "put": lambda x: x.put([1, 25], [1, 0]),
    "flat": lambda x: setattr(x, "flat", [1, 0, 0]),
    "transpose": lambda x: x.T.__setitem__(3, 1),
    "copyto": lambda x: np.copyto(x, np.ones((10, 20), dtype=np.uint8), where=MASK),
    "place": lambda x: np.place(x, MASK, [1, 0, 1]),
    "putmask": lambda x: np.putmask(x, MASK, 1),
    "fill_diagonal": lambda x: np.fill_diagonal(x, 1),
    "put_along_axis": lambda x: np.put_along_axis(x, np.full((10, 1), 9), 1, axis=1),
}


@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize("name", MUTATIONS)
def test_mutations_match_gf2(name, axis):
    a = GF2.Random((10, 20), seed=1)
    x = np.packbits(a, axis=axis)
    MUTATIONS[name](x)
    MUTATIONS[name](a)
    assert_equivalent(x, a)


@pytest.mark.parametrize("axis", [0, 1])
def test_mixed_packed_and_unpacked(axis):
    a, b = GF2.Random((10, 20), seed=1), GF2.Random((10, 20), seed=2)
    x = np.packbits(b, axis=axis)
    for join in (0, 1):
        assert_equivalent(np.concatenate([a, x], axis=join), np.concatenate([a, b], axis=join))
        assert_equivalent(np.concatenate([x, a], axis=join), np.concatenate([b, a], axis=join))
    assert_equivalent(np.where(MASK, a, x), np.where(MASK, a, b))
    assert_equivalent(a == x, a == b)
    assert not np.array_equal(a, x)
    unpacked = np.zeros((10, 20), dtype=np.uint8)
    np.copyto(unpacked, x)
    assert np.array_equal(unpacked, b)
    a[:] = x
    assert np.array_equal(a, b)


@pytest.mark.parametrize("value", [0, 1])
def test_scalar_conversions(value):
    x = np.packbits(GF2([[value]]))
    assert int(x[0, 0]) == x.item() == value
    assert bool(x) == bool(value)


def test_results_that_are_not_elements():
    # NumPy returns these indices and counts as GF2 arrays
    a = GF2.Random((9, 17), seed=1)
    x = np.packbits(a)
    for function in (np.argmax, np.argsort, np.nanargmax):
        assert np.array_equal(function(x, axis=1), function(a, axis=1))
    for result, expected in zip(np.unique(x, return_index=True), np.unique(a, return_index=True)):
        assert np.array_equal(result, expected)
    counts = np.correlate(x[0], x[1], mode="full")
    assert np.array_equal(counts, np.correlate(a[0], a[1], mode="full"))
    y, b = np.packbits(GF2.Ones(9)), GF2.Ones(9)
    assert np.correlate(b, b).tolist() == [9]
    assert np.array_equal(np.correlate(y, y), np.correlate(b, b))


def test_operations_unsupported():
    x = np.packbits(GF2.Random((10, 20), seed=1))
    with pytest.raises(TypeError):
        x.astype(np.int64)
    with pytest.raises(ValueError):
        x.reshape(3, 5)
    with pytest.raises(ValueError):
        x.flat[0] = 1
    with pytest.raises(ValueError):
        np.copyto(x, np.full((10, 20), 2, dtype=np.uint8))
    with pytest.raises(NotImplementedError):
        x.resize((20, 10))
    with pytest.raises(NotImplementedError):
        np.sum(x, axis=1, out=np.packbits(GF2.Zeros(10)))
    with pytest.raises(NotImplementedError):
        np.sum(x, 1, None, np.packbits(GF2.Zeros(10)))
    with pytest.raises(NotImplementedError):
        x.take([0], 0, np.packbits(GF2.Zeros((1, 20))))


def test_every_ndarray_method_is_considered():
    """
    Methods inherited from ndarray read the packed bytes as if they were elements, so new ones need an override.
    """
    # These intentionally describe or copy the packed bytes
    storage = {
        "base", "byteswap", "copy", "ctypes", "data", "device", "dtype", "dump", "dumps", "flags", "getfield", "imag",
        "itemsize", "nbytes", "ndim", "newbyteorder", "real", "setfield", "setflags", "strides", "to_device", "tobytes",
        "tofile", "tostring", "view",
    }  # fmt: skip
    overridden = {name for cls in GF2BP.__mro__[:-2] for name in cls.__dict__}
    inherited = {name for name in dir(np.ndarray) if not name.startswith("_")} - overridden
    assert inherited <= storage


# Functions whose results describe or copy the memory, are not deterministic, or intentionally differ
EXCLUDED = {
    "array",
    "array2string",
    "array_repr",
    "array_str",
    "asanyarray",
    "asarray",
    "ascontiguousarray",
    "asfortranarray",
    "empty_like",
    "errstate",
    "frombuffer",
    "histogramdd",  # Very slow for many dimensions
    "packbits",
    "printoptions",
    "require",
    "save",
    "savetxt",
    "savez",
    "savez_compressed",
    "unpackbits",
}


def public_functions():
    """
    Return the public NumPy functions that arrays can override, except ufuncs.
    """
    try:
        overridable = importlib.import_module("numpy.testing.overrides").get_overridable_numpy_array_functions()
    except ImportError:  # Added in NumPy 1.25
        overridable = None

    functions = {}
    for module in (np, np.linalg, np.fft):
        for name in dir(module):
            function = getattr(module, name, None)
            if name.startswith("_") or name in EXCLUDED or not callable(function):
                continue
            if function in overridable if overridable is not None else hasattr(function, "__wrapped__"):
                functions.setdefault(function, f"{module.__name__}.{name}")
    return {name: function for function, name in functions.items()}


FUNCTIONS = public_functions()


UFUNCS = sorted({f.__name__: f for f in vars(np).values() if isinstance(f, np.ufunc)}.items())


SHAPES = [(9,), (16,), (8, 8), (9, 17), (16, 3), (2, 9, 8)]


def assert_function(function, arguments, matched):
    """
    Verify a function if GF2 arrays support these arguments. Otherwise, any error is acceptable.
    """
    for shape in SHAPES:
        for axis in range(-1, len(shape)):
            a = GF2.Random(shape, seed=1)
            x = np.packbits(a, axis=axis)
            try:
                expected = function(*arguments(a))
            except Exception:
                continue
            context = f"{shape}, packed axis {axis}"
            assert_equivalent(function(*arguments(x)), expected, context)
            assert_equivalent(x, a, context)
            matched.append(shape)


# Combinations of arguments that at least some functions accept
ARGUMENTS = {
    "array": lambda x: (x,),
    "arrays": lambda x: (x, x),
    "integer": lambda x: (x, 1),
    "integers": lambda x: (x, 0, 1),
}


def test_public_functions_are_found():
    assert {np.concatenate, np.sum, np.linalg.inv, np.reshape} <= set(FUNCTIONS.values())
    assert len(FUNCTIONS) > 150


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("arguments", ARGUMENTS)
def test_every_function(arguments):
    """
    New NumPy functions are tested automatically.
    """
    supported = 0
    failures = []
    for name, function in FUNCTIONS.items():
        matched = []
        try:
            assert_function(function, ARGUMENTS[arguments], matched)
        except Exception as error:
            failures.append(f"{name}: {type(error).__name__}: {str(error)[:200]}")
        except AssertionError as error:
            failures.append(f"{name}: {str(error)[:200]}")
        supported += bool(matched)
    assert not failures, "\n".join(failures)
    assert supported > 10


# NumPy only looks for bit-packed arrays inside a sequence if the function joins arrays
@pytest.mark.parametrize("name", ["block", "column_stack", "concatenate", "dstack", "hstack", "stack", "vstack"])
def test_joining_functions(name):
    matched = []
    assert_function(getattr(np, name), lambda x: ([x, x],), matched)
    assert len(matched) > 10


@pytest.mark.filterwarnings("ignore")
def test_every_ufunc():
    supported = 0
    for name, ufunc in UFUNCS:
        matched = []
        try:
            assert_function(ufunc, ARGUMENTS["array" if ufunc.nin == 1 else "arrays"], matched)
        except Exception as error:
            pytest.fail(f"{name}: {error}")
        supported += bool(matched)
    assert supported > 30


###############################################################################
# Sequences of operations
###############################################################################


def ones_like(x):
    return np.ones_like(x) if isinstance(x, GF2BP) else GF2.Ones(x.shape)


def random_step(rng, a, others):
    """
    Return a random function of one array, or of the array and another one with a compatible shape.
    """
    ndim = a.ndim
    axis = int(rng.integers(0, ndim))
    axes = tuple(rng.permutation(ndim).tolist())
    shape = random_factors(a.size, rng)
    same = [i for i, b in enumerate(others) if b.shape == a.shape]
    products = [i for i, b in enumerate(others) if ndim == b.ndim == 2 and a.shape[1] == b.shape[0]]
    unary = {
        "transpose": lambda x: x.transpose(axes),
        "reshape": lambda x: x.reshape(shape).copy(),
        "flip": lambda x: np.flip(x, axis).copy(),  # Only GF2 returns a view
        "roll": lambda x: np.roll(x, 3, axis=axis),
        "add 1": lambda x: x + ones_like(x),
        "copy": copy.deepcopy,
        "pickle": lambda x: pickle.loads(pickle.dumps(x)),
        "cumsum": lambda x: np.cumsum(x, axis=axis),
        "sort": lambda x: np.sort(x, axis=axis),
        "gram": lambda x: x @ x.T if ndim == 2 else x * x,
    }
    binary = {
        "add": lambda x, y: x + y,
        "multiply": lambda x, y: x * y,
        "concatenate": lambda x, y: np.concatenate([x, y], axis=axis),
        "where": lambda x, y: np.where(x == y, x, y),
    }
    if products and rng.random() < 0.3:
        return "matmul", lambda x, y: x @ y, int(rng.choice(products))
    if same and rng.random() < 0.5:
        name = str(rng.choice(list(binary)))
        return name, binary[name], int(rng.choice(same))
    name = str(rng.choice(list(unary)))
    return name, unary[name], None


def random_write(rng, a):
    """
    Return a random function that modifies an array in place.
    """
    index = tuple(
        int(rng.integers(0, n)) if rng.random() < 0.4 else slice(*sorted(rng.integers(0, n + 1, 2).tolist()))
        for n in a.shape
    )
    value = GF2.Random(a[index].shape, seed=rng)
    mask = rng.integers(0, 2, a.shape).astype(bool)

    def assign(x):
        x[index] = value

    def add(x):
        x[index] += value

    def fill(x):
        x[mask] = 1

    def negate(x):
        x += ones_like(x)

    def put(x):
        np.putmask(x, mask, 0)

    return [assign, add, fill, negate, put][int(rng.integers(0, 5))]


@pytest.mark.parametrize("seed", range(20))
def test_sequences(seed):
    """
    Results of earlier operations, including views, are the inputs of later ones. Errors that a single operation leaves
    behind, such as stray bits or an incorrect packed axis, then affect the elements of another array.
    """
    rng = np.random.default_rng(seed)
    n = int(rng.choice(LENGTHS[1:]))
    pairs = [random_pair((n, n), rng), random_pair((n, int(rng.choice(LENGTHS))), rng)]
    history = []
    for _ in range(60):
        i = int(rng.integers(0, len(pairs)))
        a, x = pairs[i]
        if rng.random() < 0.3:
            write = random_write(rng, a)
            history.append(f"{write.__name__} {i}")
            write(a)
            write(x)
        else:
            name, function, j = random_step(rng, a, [pair[0] for pair in pairs])
            history.append(f"{name} {i} {j}")
            others = [] if j is None else [pairs[j]]
            a = function(a, *[pair[0] for pair in others])
            x = function(x, *[pair[1] for pair in others])
            # GF2 functions such as np.where() may return ndarrays
            pair = a.view(GF2) if a.dtype == np.uint8 else GF2(a.astype(np.uint8)), x
            if not isinstance(x, GF2BP):
                pair = pair[0], random_pack(GF2(np.asarray(x).astype(np.uint8)), rng)
            if 0 < a.size < 2000:
                pairs.append(pair)
        # A write through a view also changes the array that it views
        for a, x in pairs:
            assert_equivalent(x, a, "; ".join(history))
        if len(pairs) > 8:
            # The remaining arrays may be views of the removed one
            del pairs[int(rng.integers(0, len(pairs)))]


###############################################################################
# Documentation
###############################################################################


def test_documented_examples():
    x = GF2([[1, 0, 1, 1], [0, 1, 1, 0]])
    y = GF2([[1, 1, 0, 1], [0, 1, 0, 1]])
    x_packed = np.packbits(x)
    y_packed = np.packbits(y)
    assert x_packed.shape == (2, 4)
    assert np.array_equal(np.unpackbits(x_packed + y_packed), x + y)
    assert np.array_equal(np.unpackbits(x_packed @ y_packed.T), x @ y.T)
    # np.sum([x_packed, y_packed]) can't be supported, since NumPy converts the list without notifying the arrays
    assert np.array_equal(np.unpackbits(np.sum(np.stack([x_packed, y_packed]), axis=0)), x + y)
