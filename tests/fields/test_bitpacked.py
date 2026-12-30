import itertools
import operator as ops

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
    y = x[0]
    y[:] = 0
    assert np.array_equal(np.unpackbits(x), a)


def test_indexing_errors():
    x = np.packbits(GF2.Random((9, 17), seed=1))
    for index in [(0, 0, 0), (Ellipsis, Ellipsis), 1.0, [0.5], (0, 17), (0, -18), (0, [17]), np.ones(8, bool)]:
        with pytest.raises(IndexError):
            x[index]
        with pytest.raises(IndexError):
            x[index] = 0
