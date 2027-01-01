"""
Keyword contracts for overridden NumPy ufuncs.
"""

import numpy as np
import pytest

import galois


def test_outputs_and_masks():
    field = galois.GF(7)
    a = field([1, 2, 3])
    for out in (None, (None,)):
        result = np.add(a, a, out=out, dtype=None)
        assert type(result) is field and result.dtype == a.dtype
        assert result.tolist() == [2, 4, 6]

    out = field.Ones(6)[::2]
    assert np.add(a, a, out, where=[True, False, True]) is out
    assert out.tolist() == [2, 1, 6]
    assert np.add(a, a, out=a, casting="unsafe") is a
    assert a.tolist() == [2, 4, 6]


@pytest.mark.parametrize("name, expected", [("sum", 6), ("prod", 6), ("cumsum", [1, 3, 6]), ("cumprod", [1, 2, 6])])
def test_wrappers(name, expected):
    field = galois.GF(7)
    a = field([1, 2, 3])
    for result in (getattr(np, name)(a), getattr(a, name)(dtype=None, out=None)):
        assert type(result) is field and result.dtype == a.dtype
        assert result.tolist() == expected
    out = field.Zeros(np.shape(expected))
    assert getattr(np, name)(a, axis=0, dtype=None, out=out) is out
    assert out.tolist() == expected


def test_indexed_methods():
    a = galois.GF(7)([1, 2, 3])
    assert np.add.reduceat(a, [0, 2], axis=0, dtype=None).tolist() == [3, 3]
    assert np.add.at(a, [0, 0], a[1:]) is None
    assert a.tolist() == [6, 2, 3]


@pytest.mark.parametrize("method", ["__call__", "outer"])
def test_call_options(method):
    a = galois.GF(7)([1, 2])
    op = getattr(np.add, method)
    expected = [2, 4] if method == "__call__" else [[2, 3], [3, 4]]
    for alias in ("signature", "sig"):
        result = op(a, a, casting="same_kind", order="K", subok=True, **{alias: None})
        assert result.tolist() == expected
    out = type(a).Zeros(np.shape(expected))
    for key, value in [
        ("dtype", np.float64),
        ("dtype", np.int64),
        ("casting", "no"),
        ("casting", "safe"),
        ("casting", "equiv"),
        ("order", "F"),
        ("subok", False),
        ("signature", "ll->l"),
        ("sig", "dd->d"),
        ("order", np.array(["K", "K"])),
        ("casting", np.array(["unsafe"])),
        ("subok", np.array([True])),
    ]:
        with pytest.raises(NotImplementedError, match="signature|sig" if key == "sig" else key):
            op(a, a, out=out, **{key: value})
        assert not out.any()


def test_casting():
    field = galois.GF(7)
    a = field([1, 2], dtype=np.int64)
    out = field.Zeros(2, dtype=np.uint8)
    with pytest.raises(TypeError, match="same_kind"):
        np.add(a, a, out=out, casting="same_kind")
    assert out.tolist() == [0, 0]
    assert np.add(a, a, out=out, casting="unsafe") is out
    assert out.tolist() == [2, 4]
    with pytest.raises(TypeError):
        np.bitwise_or(a, a, out=out, casting="no")
    assert np.equal(a, a, subok=False).all()


def test_foreign_override():
    class Foreign:
        def __array_ufunc__(self, ufunc, method, *args, **kwargs):
            return kwargs["order"]

    a = galois.GF2([1])
    assert np.add(a, Foreign(), order="F") == "F"
    assert np.add(a, a, out=Foreign(), order="F") == "F"


@pytest.mark.parametrize("method", ["reduce", "accumulate", "reduceat", "at"])
def test_method_rejections(method):
    a = galois.GF(7)([1, 2, 3])
    op = getattr(np.add, method)
    if method == "at":
        with pytest.raises(TypeError):
            op(a, [0, 0], a[1:], where=True)
    else:
        args = (a, [0, 1, 2]) if method == "reduceat" else (a,)
        out = a[0:1].reshape(()) if method == "reduce" else a
        with pytest.raises(NotImplementedError, match=rf"add\.{method}.*dtype"):
            op(*args, dtype=np.float64, out=out)
        if method != "reduce":
            for key in ("where", "initial", "keepdims"):
                with pytest.raises(TypeError):
                    op(*args, **{key: True})
    assert a.tolist() == [1, 2, 3]


def test_reduce():
    field = galois.GF(7)
    a = field([[1, 2], [3, 4]])
    assert np.add.reduce(a, axis=0, dtype=None, keepdims=True).tolist() == [[4, 6]]
    assert np.add.reduce(a, axis=1, initial=field(2), where=[True, False]).tolist() == [3, 5]
    assert np.sum(a.ravel(), initial=0) == 3
    assert np.add.reduce(a[:0], initial=0).tolist() == [0, 0]
    assert np.add.reduce(a[0, 0]) == 1
    with pytest.raises(ValueError):
        np.subtract.reduce(a[:0])
    with pytest.raises(NotImplementedError, match="dtype"):
        a.sum(dtype=np.int64)


@pytest.mark.parametrize("mode", ["jit-lookup", "jit-calculate", "python-calculate"])
def test_reduce_empty_axis(mode):
    field = galois.GF(7)
    previous = field.ufunc_mode
    a = field.Zeros((0, 3))
    try:
        field.compile(mode)
        for ufunc in (np.add, np.multiply):
            with pytest.raises(ValueError, match="identity"):
                ufunc.reduce(a, axis=None)
            assert ufunc.reduce(a, axis=None, initial=5) == 5
    finally:
        field.compile(previous)


def test_unexpected_options():
    a = galois.GF2([1, 0])
    for key in ("axis", "axes", "keepdims", "unknown"):
        with pytest.raises(TypeError, match=key):
            np.add(a, a, **{key: 1})
    with pytest.raises((TypeError, NotImplementedError), match="extobj"):
        np.add(a, a, extobj=[8192, 0, None])
    # NumPy filters these options before dispatch on some versions.
    with pytest.raises(TypeError, match="accumulate.*where"):
        a.__array_ufunc__(np.add, "accumulate", a, where=True)
    with pytest.raises(TypeError, match="at.*out"):
        a.__array_ufunc__(np.add, "at", a, [0], a[0], out=(a,))


@pytest.mark.parametrize("order", [7, 9])
def test_matmul(order):
    field = galois.GF(order)
    a = field.Identity(2)
    out = field.Zeros((2, 2))
    assert np.matmul(a, a, dtype=np.int64, order="K").dtype == np.int64
    for key, value in [("axes", [(0, 1)] * 3), ("subok", False), ("order", "F"), ("casting", "no")]:
        with pytest.raises(NotImplementedError, match=key):
            np.matmul(a, a, out=out, **{key: value})
        assert not out.any()
    for key in ("where", "axis", "keepdims"):
        with pytest.raises(TypeError, match=key):
            np.matmul(a, a, out=out, **{key: True})
    assert np.matmul(a, a, out=out, dtype=np.int64, casting="unsafe") is out
    assert np.array_equal(out, a)
    if np.lib.NumpyVersion(np.__version__) >= "1.25.0":
        saved = a
        a @= out
        assert a is saved and np.array_equal(a, out)


def test_masked_composites():
    field = galois.GF(7)
    a = field([4, 3])
    mask = [True, False]
    out = field.Ones(2)
    assert np.sqrt(a, where=mask, out=out) is out
    assert out.tolist() == [2, 1]
    assert np.square(out, out=out, where=mask) is out
    assert out.tolist() == [4, 1]
    b = field([2, 0])
    q, r = np.divmod(a, b, out=(None, out), where=mask)
    assert q.tolist() == [2, 0] and r is out and r.tolist() == [0, 1]
    assert np.remainder(a, b, where=mask).tolist() == [0, 0]
    for op, args in [(np.sqrt, (a,)), (np.square, (a,)), (np.remainder, (a, b)), (np.divmod, (a, b))]:
        with pytest.raises(NotImplementedError, match="dtype"):
            op(*args, dtype=np.float64, out=(q, r) if op is np.divmod else out)
        assert q.tolist() == [2, 0] and r.tolist() == [0, 1]
    logs = np.ones(2, dtype=np.int64)
    with pytest.raises(NotImplementedError, match="order"):
        np.log(b, order="C", out=logs)
    assert np.log(b, where=mask, out=logs) is logs
    assert logs.tolist() == [2, 1]


def test_field_storage(field):
    a = field([1, 0])
    result = np.add(a, a, casting="same_kind", dtype=None)
    assert type(result) is field and result.dtype == a.dtype
    assert result.tolist() == [2 % field.characteristic, 0]
    with pytest.raises(NotImplementedError, match="dtype"):
        np.multiply(a, a, dtype=a.dtype)
    out = np.ones(2, dtype=a.dtype)
    assert np.multiply(a, a, where=False, out=out) is out
    assert out.tolist() == [1, 1]


@pytest.mark.parametrize("order", [2, 7, 16, 256, 9, 243])
def test_mode_switch(order):
    field = galois.GF(order)
    previous = field.ufunc_mode
    a = field([1, 0])
    try:
        for mode in field.ufunc_modes:
            field.compile(mode)
            expected = [2 % field.characteristic, 0]
            assert np.add(a, a, order="K", subok=True).tolist() == expected
            assert np.multiply(a, a, casting="unsafe").tolist() == [1, 0]
            assert np.add.reduce(a, initial=0, dtype=None) == 1
            assert np.multiply.accumulate(a, axis=0, dtype=None).tolist() == [1, 0]
            out = a.copy()
            out += a
            assert out.tolist() == expected
            assert np.divide.outer(a, a, where=[True, False]).tolist() == [[1, 0], [0, 0]]
            with pytest.raises(NotImplementedError, match="dtype"):
                np.negative(a, dtype=np.float64)
            with pytest.raises(NotImplementedError, match="casting"):
                np.multiply(a, a, casting="safe", out=a, where=True)
            with pytest.raises(NotImplementedError, match="dtype"):
                np.add.reduce(a, dtype=np.int64)
            assert a.tolist() == [1, 0]
            assert field.ufunc_mode == mode
    finally:
        field.compile(previous)


def test_mask_dtype_and_reduction_defaults():
    a = galois.GF(7)([1, 2])
    for op, args in [(np.add, (a, a)), (np.sqrt, (a,)), (np.remainder, (a, a)), (np.add.reduce, (a,))]:
        with pytest.raises(TypeError, match="where"):
            op(*args, where=np.array([1, 0]))
    assert np.add.reduce(a, initial=np._NoValue) == 3
    assert np.add.reduce(galois.GF2.Ones((2, 2)), axis=(0, 1)) == 0


@pytest.mark.parametrize(
    "left,right,expected",
    [(np.uint8, np.int8, np.int8), (np.int8, np.uint8, np.int8), (np.uint32, np.int16, np.int16)],
)
def test_matmul_prime_same_kind(left, right, expected):
    field = galois.GF(7)
    a = field([[1, 2]], dtype=left)
    b = field([[1], [2]], dtype=right)
    default = np.matmul(a, b)
    assert default.dtype == expected and default.tolist() == [[5]]
    assert all(np.can_cast(x.dtype, default.dtype, casting="same_kind") for x in (a, b))

    result = np.matmul(a, b, casting="same_kind")
    assert type(result) is field and result.dtype == default.dtype and np.array_equal(result, default)
    signed = np.zeros((1, 1), dtype=np.int32)
    assert np.matmul(a, b, casting="same_kind", out=signed) is signed
    assert signed.tolist() == [[5]]

    unsigned = field.Ones((1, 1), dtype=np.uint8)
    with pytest.raises(TypeError, match="same_kind"):
        np.matmul(a, b, casting="same_kind", out=unsigned)
    assert unsigned.tolist() == [[1]]
    assert np.matmul(a, b, casting="unsafe", out=unsigned) is unsigned
    assert unsigned.tolist() == [[5]]


@pytest.mark.parametrize("order", [7, 9])
def test_matmul_same_kind_override(order):
    field = galois.GF(order)
    a = field([[1]], dtype=np.uint8)
    b = field([[2]], dtype=np.int16)
    assert np.matmul(a, b).dtype == np.uint8
    out = field.Ones((1, 1), dtype=np.int32)
    with pytest.raises(TypeError, match="same_kind"):
        np.matmul(a, b, casting="same_kind", out=out)
    assert out.tolist() == [[1]]
    result = np.matmul(a, b, dtype=np.int32, casting="same_kind")
    assert result.dtype == np.int32 and result.tolist() == [[2]]


@pytest.mark.parametrize("order", [5, 9])
def test_sqrt_same_kind_default_storage(order):
    field = galois.GF(order)
    a = field([1], dtype=np.int64)
    assert np.sqrt(a).dtype == np.uint8
    out = field.Zeros(1, dtype=np.int64)
    with pytest.raises(TypeError, match="same_kind"):
        np.sqrt(a, casting="same_kind", out=out)
    assert out.tolist() == [0]
    assert np.sqrt(a, casting="unsafe", out=out) is out
    assert out.tolist() == [1]


def test_matmul_object_same_kind():
    field = galois.GF(36893488147419103183)
    a = field([[2]])
    result = np.matmul(a, a, casting="same_kind")
    assert type(result) is field and result.dtype == np.object_ and result.tolist() == [[4]]
