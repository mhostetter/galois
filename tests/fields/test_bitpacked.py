import copy
import itertools
import operator as ops
import pickle

import numpy as np
import pytest

import galois
from galois import GF2, GF2BP


def test_shape():
    a = GF2.Random((100, 100))
    a_ = np.packbits(a, axis=1)
    assert a_.shape == (100, 100)

    a_ = np.packbits(a, axis=0)
    assert a_.shape == (100, 100)


def test_repr():
    a = GF2(0)
    a_ = np.packbits(a)

    assert repr(a_) == "GF([0], order=2, bitpacked)"


def test_packbits_on_existing():
    a = GF2(0)
    a_ = np.packbits(a)
    assert a is not a_

    a__ = np.packbits(a_)
    assert a_ is a__


def test_unpackbits_on_different_axis():
    a = np.packbits(GF2([[1, 0], [0, 1]]))

    with pytest.raises(ValueError, match="along a different axis"):
        np.unpackbits(a, axis=1)


def test_unpackbits_with_different_axis_count():
    a = np.packbits(GF2([[1, 0], [0, 1]]))

    with pytest.raises(ValueError, match="different axis element count"):
        np.unpackbits(a, count=10)


def test_new_raises_not_implemented():
    with pytest.raises(NotImplementedError, match="GF2BP is a custom bit-packed GF2 class with limited functionality."):
        GF2BP.Random((100, 100))


def test_new_axis():
    a = GF2.Random((10, 20))
    a_ = np.packbits(a)
    a__ = a_[:, None]
    assert a__.shape == a[:, None].shape
    assert np.array_equal(a__, a[:, None])


def test_galois_array_indexing():
    # Define a Galois field array
    GF = galois.GF(2)
    # Use an array length > 8 as a stronger test for indexing
    arr = GF([1, 0, 1, 1, 0, 0, 1, 1, 1])
    arr = np.packbits(arr)

    # 1. Basic Indexing
    assert arr[0] == GF(1)
    assert arr[2] == GF(1)

    # 2. Negative Indexing
    assert arr[-1] == GF(1)
    assert arr[-2] == GF(1)

    # 3. Slicing
    assert np.array_equal(arr[1:3], GF([0, 1]))
    assert np.array_equal(arr[:3], GF([1, 0, 1]))
    assert np.array_equal(arr[::2], GF([1, 1, 0, 1, 1]))
    assert np.array_equal(arr[::-1], GF([1, 1, 1, 0, 0, 1, 1, 0, 1]))
    assert np.array_equal(arr[-3:-1], GF([1, 1]))
    assert np.array_equal(arr[-1:-3:-1], GF([1, 1]))

    # 4. Multidimensional Indexing
    arr_2d = GF([[1, 0], [0, 1]])
    arr_2d = np.packbits(arr_2d)
    assert arr_2d[0, 1] == GF(0)
    assert np.array_equal(arr_2d[:, 1], GF([0, 1]))

    # 5. Boolean Indexing
    mask = np.array([True, False, True, False, False, False, True, True, True])
    assert np.array_equal(arr[mask], GF([1, 1, 1, 1, 1]))

    # 6. Fancy Indexing
    assert np.array_equal(arr[[0, 2, -1]], GF([1, 1, 1]))
    # first array is row indexing, second is column indexing
    assert np.array_equal(arr_2d[[0, 0], [1, 1]], GF([0, 0]))

    # 7. Ellipsis
    arr_3d = GF(np.random.randint(0, 2, (2, 3, 4)))
    arr_3d = np.packbits(arr_3d)
    shape_check = arr_3d[0, ..., 1].shape  # (3,)
    assert shape_check == (3,)

    # 8. Indexing with slice objects
    s = slice(1, 3)
    assert np.array_equal(arr[s], GF([0, 1]))

    # 9. Using np.newaxis
    reshaped = arr[:, np.newaxis]
    assert reshaped.shape == (9, 1)

    # 10. Indexing with np.ix_
    row_indices = np.array([0, 1])
    col_indices = np.array([0, 1])
    sub_matrix = arr_2d[np.ix_(row_indices, col_indices)]
    assert np.array_equal(sub_matrix, GF([[1, 0], [0, 1]]))

    # 11. Empty indexing
    arr = GF([1, 0, 1, 1])
    arr = np.packbits(arr)
    assert np.array_equal(arr[[]], GF([]))


def test_galois_array_setting():
    # Define a Galois field array
    GF = galois.GF(2)
    # Use an array length > 8 as a stronger test for indexing
    arr = GF([1, 0, 1, 1, 0, 0, 0, 0, 0])
    arr = np.packbits(arr)

    # 1. Basic Indexing
    arr[0] = GF(0)
    assert arr[0] == GF(0)
    arr[8] = GF(1)
    assert arr[8] == GF(1)

    # 2. Negative Indexing
    arr[-1] = GF(0)
    assert arr[-1] == GF(0)

    # 3. Slicing
    arr[1:3] = GF([1, 0])
    assert np.array_equal(arr, np.packbits(GF([0, 1, 0, 1, 0, 0, 0, 0, 0])))

    # 4. Multidimensional Indexing
    arr_2d = GF([[1, 0], [0, 1]])
    arr_2d = np.packbits(arr_2d)
    arr_2d[0, 1] = GF(1)
    assert arr_2d[0, 1] == GF(1)

    arr_2d[:, 1] = GF([0, 0])
    assert np.array_equal(arr_2d[:, 1], GF([0, 0]))

    # 5. Boolean Indexing
    arr = GF([1, 0, 1, 1])
    arr = np.packbits(arr)
    mask = np.array([True, False, True, False])
    arr[mask] = GF(0)
    assert np.array_equal(arr, np.packbits(GF([0, 0, 0, 1])))

    # 6. Fancy Indexing
    arr = GF([1, 0, 1, 1])
    arr = np.packbits(arr)
    indices = [0, 2, 3]
    arr[indices] = GF([0, 0, 0])
    assert np.array_equal(arr, np.packbits(GF([0, 0, 0, 0])))

    # 7. Ellipsis
    arr_3d = GF(np.random.randint(0, 2, (2, 3, 4)))
    arr_3d = np.packbits(arr_3d)
    arr_3d[0, ..., 1] = GF(1)
    assert np.array_equal(arr_3d[0, :, 1], GF([1, 1, 1]))

    # 8. Indexing with slice objects
    arr = GF([1, 0, 1, 1])
    arr = np.packbits(arr)
    s = slice(1, 3)
    arr[s] = GF([0, 0])
    assert np.array_equal(arr, np.packbits(GF([1, 0, 0, 1])))

    # 9. Using np.newaxis (reshaped array assignment)
    arr = GF([1, 0, 1, 1])
    arr = np.packbits(arr)

    reshaped = arr[:, np.newaxis]
    # Traditionally, this would be a view on arr's data, but indexing a bitpacked array always returns a copy.
    reshaped = np.packbits(reshaped)
    reshaped[:, 0] = GF([0, 0, 0, 0])
    assert not np.array_equal(arr, reshaped)  # Verify that these are not aliasing the same data.
    assert np.array_equal(reshaped, np.packbits(GF([[0], [0], [0], [0]])))

    # 10. Indexing with np.ix_
    arr_2d = GF([[1, 0], [0, 1]])
    arr_2d = np.packbits(arr_2d)
    row_indices = np.array([0, 1])
    col_indices = np.array([0, 1])
    arr_2d[np.ix_(row_indices, col_indices)] = GF([[0, 0], [0, 0]])
    assert np.array_equal(arr_2d, np.packbits(GF([[0, 0], [0, 0]])))

    # 11. Empty indexing
    arr = GF([1, 0, 1, 1])
    arr = np.packbits(arr)
    arr[[]] = 0
    assert np.array_equal(arr, np.packbits(GF([1, 0, 1, 1])))


def test_negative():
    N = 10
    u = GF2.Random((N, N), seed=2)
    p = np.packbits(u)

    assert np.array_equal(np.negative(u), np.unpackbits(np.negative(p)))


def test_power():
    N = 10
    u = GF2.Random((N, N), seed=2)
    p = np.packbits(u)

    powers = np.random.randint(0, 2 * GF2.order, N)

    assert np.array_equal(np.power(u, powers), np.unpackbits(np.power(p, powers)))


def test_log():
    N = 10
    u = GF2.Ones((N, N))
    p = np.packbits(u)

    assert np.array_equal(np.log(u), np.unpackbits(np.log(p)))


def test_inv():
    N = 10
    u = GF2.Random((N, N), seed=2)
    p = np.packbits(u)
    assert np.array_equal(np.linalg.inv(u), np.unpackbits(np.linalg.inv(p)))


def test_arithmetic():
    size = (20, 10)
    a = np.random.randint(2, size=size, dtype=np.uint8)
    b = np.random.randint(2, size=size, dtype=np.uint8)
    vec = np.random.randint(2, size=size[1], dtype=np.uint8)

    a_gf2 = GF2(a)
    b_gf2 = GF2(b)
    c_gf2 = GF2(b.T)
    vec_gf2 = GF2(vec)

    for axis_a, axis_b in itertools.product((0, 1), repeat=2):
        a_gf2bp = np.packbits(a_gf2, axis=axis_a)
        b_gf2bp = np.packbits(b_gf2, axis=axis_b)
        c_gf2bp = np.packbits(b_gf2.T, axis=axis_b)
        vec_gf2bp = np.packbits(vec_gf2, axis=0)  # Only one axis for a vector

        # Addition
        assert np.array_equal(np.unpackbits(a_gf2bp + b_gf2bp), a_gf2 + b_gf2)

        # Multiplication
        assert np.array_equal(np.unpackbits(a_gf2bp * b_gf2bp), a_gf2 * b_gf2)

        # Matrix-vector product
        assert np.array_equal(np.unpackbits(a_gf2bp @ vec_gf2bp), a_gf2 @ vec_gf2)

        # Matrix-matrix product
        assert np.array_equal(np.unpackbits(a_gf2bp @ c_gf2bp), a_gf2 @ c_gf2)


def test_broadcasting():
    a = GF2(np.random.randint(0, 2, 10))
    b = GF2(np.random.randint(0, 2, 10))
    x = np.packbits(a)
    y = np.packbits(b)

    for op in [ops.add, ops.sub, ops.mul]:
        c = op(a, b)
        z = op(x, y)
        assert c.shape == z.shape == np.unpackbits(z).shape  # (10,)

    c = np.multiply.outer(a, b)
    z = np.multiply.outer(x, y)
    assert np.array_equal(np.unpackbits(z), c)
    assert c.shape == z.shape == np.unpackbits(z).shape  # (10, 10)


def test_advanced_broadcasting():
    a = GF2(np.random.randint(0, 2, (1, 2, 3)))
    b = GF2(np.random.randint(0, 2, (2, 2, 1)))
    x = np.packbits(a)
    y = np.packbits(b)

    for op in [ops.add, ops.sub, ops.mul]:
        c = op(a, b)
        z = op(x, y)
        assert np.array_equal(np.unpackbits(z), c)
        assert c.shape == z.shape == np.unpackbits(z).shape  # (2, 2, 3)

    c = np.multiply.outer(a, b)
    z = np.multiply.outer(x, y)
    assert np.array_equal(np.unpackbits(z), c)
    assert c.shape == z.shape == np.unpackbits(z).shape  # (1, 2, 3, 2, 2, 1)


def test_packbits_unsupported():
    with pytest.raises(NotImplementedError):
        np.packbits(galois.GF(4)([1, 2, 3]))
    with pytest.raises(NotImplementedError, match="bitorder"):
        np.packbits(GF2([1, 0]), bitorder="little")


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_unary_and_divide(axis):
    a = GF2.Random((9, 17), seed=1)
    ones = GF2.Ones((9, 17))
    x = np.packbits(a, axis=axis)
    y = np.packbits(ones, axis=axis)

    for result, expected in [
        (x / y, a / ones),
        (x // y, a // ones),
        (np.reciprocal(y), np.reciprocal(ones)),
        (np.square(x), np.square(a)),
        (np.sqrt(x), np.sqrt(a)),
        (x * 3, a * 3),
    ]:
        assert type(result) is GF2BP
        assert np.array_equal(np.unpackbits(result), expected)

    with pytest.raises(ZeroDivisionError):
        y / np.packbits(GF2.Zeros((9, 17)), axis=axis)


def test_in_place():
    a = GF2.Random((9, 17), seed=1)
    b = GF2.Random((9, 17), seed=2)
    x = np.packbits(a)
    alias = x
    x += np.packbits(b)
    assert x is alias
    assert np.array_equal(np.unpackbits(x), a + b)
    x *= np.packbits(b, axis=0)
    assert x is alias
    assert np.array_equal(np.unpackbits(x), (a + b) * b)


@pytest.mark.parametrize("axis_a", [0, 1])
@pytest.mark.parametrize("axis_b", [0, 1])
@pytest.mark.parametrize("shape", [(1, 1, 1), (2, 1, 26), (22, 1, 18), (9, 17, 1), (8, 16, 24), (3, 9, 5)])
def test_matmul_shapes(shape, axis_a, axis_b):
    m, k, n = shape
    a = GF2.Random((m, k), seed=1)
    b = GF2.Random((k, n), seed=2)
    result = np.packbits(a, axis=axis_a) @ np.packbits(b, axis=axis_b)
    assert result.shape == (m, n)
    assert np.array_equal(np.unpackbits(result), a @ b)


def test_matmul_mismatched_shapes():
    # Both inner dimensions occupy two bytes when packed
    with pytest.raises(ValueError):
        np.packbits(GF2.Ones((3, 9))) @ np.packbits(GF2.Ones((10, 3)), axis=0)


@pytest.mark.parametrize("n", [1, 2, 8, 9])
def test_linalg(n):
    a = GF2.Identity(n)
    a[0, :] = 1
    b = GF2.Random((n, 3), seed=1)
    x = np.packbits(a)
    y = np.packbits(b)

    assert np.array_equal(np.unpackbits(np.linalg.inv(x)), np.linalg.inv(a))
    assert np.array_equal(np.unpackbits(np.linalg.solve(x, y)), np.linalg.solve(a, b))
    assert np.array_equal(np.unpackbits(x.row_reduce()), a.row_reduce())
    assert np.array_equal(np.unpackbits(np.dot(x, y)), np.dot(a, b))
    assert np.linalg.matrix_rank(x) == n
    assert np.linalg.det(x) == np.linalg.det(a)
    for result, expected in zip(x.plu_decompose(), a.plu_decompose()):
        assert np.array_equal(np.unpackbits(result), expected)

    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.inv(np.packbits(GF2.Zeros((n, n))))


# Cover both sides of the byte and 64-bit word boundaries
SIZES = [1, 7, 8, 9, 63, 64, 65, 127, 128, 129]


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
        assert np.array_equal(np.unpackbits(z), a @ b)
        # The inputs are not modified
        assert np.array_equal(np.unpackbits(x), a)
        assert np.array_equal(np.unpackbits(y), b)


@pytest.mark.parametrize("axis", [0, 1])
def test_inv_word_boundaries(ufunc_mode, axis):
    for n in SIZES:
        a = random_invertible(n, seed=n)
        x = np.packbits(a, axis=axis)
        z = np.linalg.inv(x)
        assert type(z) is GF2BP
        assert z._axis == axis
        assert np.array_equal(np.unpackbits(z), np.linalg.inv(a))
        assert np.array_equal(np.unpackbits(x), a)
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


@pytest.mark.parametrize("axis_a", [0, 1])
@pytest.mark.parametrize("axis_b", [0, 1])
def test_divide(axis_a, axis_b):
    a = GF2.Random((9, 17), seed=1)
    x = np.packbits(a, axis=axis_a)
    for shape in [(9, 17), (1, 17), (9, 1), (1, 1)]:
        ones = GF2.Ones(shape)
        z = x / np.packbits(ones, axis=axis_b)
        assert z._axis == axis_a
        assert np.array_equal(np.unpackbits(z), a)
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
    assert np.array_equal(np.unpackbits(x), a)

    # The numerator is broadcast
    row = GF2.Random(17, seed=2)
    ones = GF2.Ones((9, 17))
    assert np.array_equal(np.unpackbits(np.packbits(row) / np.packbits(ones, axis=axis_b)), row / ones)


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
        assert np.array_equal(np.unpackbits(z), expected)
        # Unused bits remain zero, which comparisons of packed arrays rely on
        assert np.array_equal(z.view(np.ndarray), np.packbits(expected, axis=packed_axis).view(np.ndarray))


def test_concatenate_unpacked():
    a = GF2.Random((3, 9), seed=1)
    b = GF2.Random((3, 9), seed=2)
    x = np.packbits(a)
    y = np.packbits(b, axis=0)
    assert np.array_equal(np.unpackbits(np.concatenate([x, y])), np.concatenate([a, b]))
    assert np.array_equal(np.unpackbits(np.concatenate([x, b], axis=1)), np.concatenate([a, b], axis=1))
    assert np.array_equal(np.unpackbits(np.concatenate([x, y], axis=None)), np.concatenate([a, b], axis=None))
    # Both lengths occupy two bytes when packed
    with pytest.raises(ValueError):
        np.concatenate([x, np.packbits(GF2.Ones((3, 10)))])
    with pytest.raises(ValueError):
        np.concatenate([x, x], axis=2)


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
            assert np.array_equal(np.unpackbits(x), a)
            continue

        result = x[index]
        assert type(result) is GF2
        assert result.shape == expected.shape, (shape, axis, index)
        assert np.array_equal(result, expected), (shape, axis, index)

        # Indexes may contain duplicates, for which the last value is kept
        for value in (GF2.Random(expected.shape, seed=rng), GF2(1), 0):
            a[index] = value
            x[index] = value
            assert np.array_equal(np.unpackbits(x), a), (shape, axis, index)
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
        assert np.array_equal(np.unpackbits(x), a)

    x[0] += row
    a[0] += row
    assert np.array_equal(np.unpackbits(x), a)

    for index in [0, (0, 0), (slice(None), [1, 2])]:
        with pytest.raises(ValueError):
            x[index] = 2
        with pytest.raises(ValueError):
            x[index] = [1, 0, 1, 1]
    assert np.array_equal(np.unpackbits(x), a)

    # Results are copies
    y = x[0].copy()
    y[:] = 0
    assert np.array_equal(np.unpackbits(x), a)


def test_indexing_errors():
    x = np.packbits(GF2.Random((9, 17), seed=1))
    for index in [(0, 0, 0), (Ellipsis, Ellipsis), 1.0, [0.5], (0, 17), (0, -18), (0, [17]), np.ones(8, bool)]:
        with pytest.raises(IndexError):
            x[index]
        with pytest.raises(IndexError):
            x[index] = 0


def equivalent(result, expected):
    """
    Compare a result computed from packed arrays with the result computed from GF2 arrays.
    """
    if isinstance(expected, (tuple, list)):
        return len(result) == len(expected) and all(equivalent(x, y) for x, y in zip(result, expected))
    if isinstance(result, GF2BP):
        # Unused bits must be zero
        unpacked = np.unpackbits(result)
        assert np.array_equal(np.packbits(unpacked.view(np.ndarray), axis=result._axis), result.view(np.ndarray))
        result = unpacked
    result, expected = np.asarray(result), np.asarray(expected)
    return result.shape == expected.shape and np.array_equal(result, expected)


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
    assert equivalent(OPERATIONS[name](x), OPERATIONS[name](a.copy()))
    assert equivalent(x, a)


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
    assert equivalent(x, a)


@pytest.mark.parametrize("axis", [0, 1])
def test_mixed_packed_and_unpacked(axis):
    a, b = GF2.Random((10, 20), seed=1), GF2.Random((10, 20), seed=2)
    x = np.packbits(b, axis=axis)
    for join in (0, 1):
        assert equivalent(np.concatenate([a, x], axis=join), np.concatenate([a, b], axis=join))
        assert equivalent(np.concatenate([x, a], axis=join), np.concatenate([b, a], axis=join))
    assert equivalent(np.where(MASK, a, x), np.where(MASK, a, b))
    assert equivalent(a == x, a == b)
    assert not np.array_equal(a, x)
    a[:] = x
    assert np.array_equal(a, b)


@pytest.mark.parametrize("value", [0, 1])
def test_scalar_conversions(value):
    x = np.packbits(GF2([[value]]))
    assert int(x[0, 0]) == x.item() == value
    assert bool(x) == bool(value)


@pytest.mark.parametrize("axis", [0, 1, 2, -1, -2])
def test_transpose_axes(axis):
    a = GF2.Random((3, 10, 17), seed=1)
    x = np.packbits(a, axis=axis)
    for axes in itertools.permutations(range(3)):
        assert equivalent(x.transpose(axes), a.transpose(axes))
        assert equivalent(np.packbits(a, axis=axis).transpose(axes).copy() + x.transpose(axes), a.transpose(axes) * 0)


def test_views():
    x = np.packbits(GF2.Random((16, 24), seed=1))
    assert np.shares_memory(x, x.T)
    assert np.shares_memory(x, x.reshape(8, 48))
    assert not np.shares_memory(x, x.reshape(32, 12))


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
    assert equivalent(x, a)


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
    assert equivalent(x, a)

    # Selections stay read-only, including after an error
    selected = x[index]
    if not selected.flags.writeable:
        assert operator(selected, other) is selected
        assert not selected.flags.writeable
        with pytest.raises((TypeError, ValueError)):
            operator(selected, "invalid")
        assert not selected.flags.writeable
    assert equivalent(x, a)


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
    assert np.array_equal(np.unpackbits(x), a.row_reduce())
