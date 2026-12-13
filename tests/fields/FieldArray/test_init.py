"""
A pytest module to test instantiation of new FieldArrays.
"""

import numpy as np
import pytest

import galois

from ..conftest import array_equal, invalid_dtype, valid_dtype


def test_exceptions():
    v = [0, 1, 0, 1]
    with pytest.raises(NotImplementedError):
        galois.FieldArray(v)


def test_element_like_conversion():
    GF = galois.GF(3**5)
    assert np.array_equal(GF(17), GF("x^2 + 2x + 2"))
    assert np.array_equal(GF([[17, 4], [148, 205]]), GF([["x^2 + 2x + 2", 4], ["x^4 + 2x^3 + x^2 + x + 1", 205]]))


class Test0D:
    """
    Tests for instantiating 0D arrays.
    """

    @pytest.mark.parametrize("type1", [int, list, tuple, np.array, galois.FieldArray])
    def test_new(self, field, type1):
        v = int(field.Random())
        vt = convert_0d(v, type1, field)
        a = field(vt)
        assert type(a) is field
        assert a == v

    @pytest.mark.parametrize("type1", [int, list, tuple, np.array, galois.FieldArray])
    def test_valid_dtype(self, field, type1):
        v = int(field.Random())
        vt = convert_0d(v, type1, field)
        dtype = valid_dtype(field)
        a = field(vt, dtype=dtype)
        assert type(a) is field
        assert a.dtype == dtype
        assert a == v

    @pytest.mark.parametrize("type1", [int, list, tuple, np.array, galois.FieldArray])
    def test_invalid_dtype(self, field, type1):
        v = int(field.Random())
        vt = convert_0d(v, type1, field)
        dtype = invalid_dtype(field)
        with pytest.raises(TypeError):
            field(vt, dtype=dtype)

    @pytest.mark.parametrize("type1", [int, list, tuple, np.array])
    def test_non_integer(self, field, type1):
        v = float(field.order)
        vt = convert_0d(v, type1, field)
        with pytest.raises((TypeError, ValueError)):
            field(vt)

    @pytest.mark.parametrize("type1", [int, list, tuple, np.array])
    def test_out_of_range_low(self, field, type1):
        v = -1
        vt = convert_0d(v, type1, field)
        with pytest.raises(ValueError):
            field(vt)

    @pytest.mark.parametrize("type1", [int, list, tuple, np.array])
    def test_out_of_range_high(self, field, type1):
        v = field.order
        vt = convert_0d(v, type1, field)
        with pytest.raises(ValueError):
            field(vt)

    def test_copy_true(self, field):
        v = int(field.Random(low=1))
        va = np.array(v, dtype=field.dtypes[0])
        a = field(va, copy=True)
        assert type(a) is field
        assert array_equal(a, v)
        va = 1  # Change original array
        assert array_equal(a, v)

    def test_default_order_c(self, field):
        v = int(field.Random())
        va = np.array(v, order="C", dtype=field.dtypes[0])
        a = field(va)  # Default order is "K" which keeps current
        assert type(a) is field
        assert a.flags["C_CONTIGUOUS"]
        assert a.flags["F_CONTIGUOUS"]

    def test_default_order_f(self, field):
        v = int(field.Random())
        va = np.array(v, order="F", dtype=field.dtypes[0])
        a = field(va)  # Default order is "K" which keeps current
        assert type(a) is field
        assert a.flags["C_CONTIGUOUS"]
        assert a.flags["F_CONTIGUOUS"]

    def test_order_c(self, field):
        v = int(field.Random())
        va = np.array(v, order="F", dtype=field.dtypes[0])
        a = field(va, order="C")
        assert type(a) is field
        assert a.flags["C_CONTIGUOUS"]
        assert a.flags["F_CONTIGUOUS"]

    def test_order_f(self, field):
        v = int(field.Random())
        va = np.array(v, order="C", dtype=field.dtypes[0])
        a = field(va, order="F")
        assert type(a) is field
        assert a.flags["C_CONTIGUOUS"]
        assert a.flags["F_CONTIGUOUS"]

    def test_ndmin(self, field):
        v = int(field.Random())
        a = field(v, ndmin=3)
        assert type(a) is field
        assert a.shape == (1, 1, 1)


class Test1D:
    """
    Tests for instantiating 1D arrays.
    """

    @pytest.mark.parametrize("type1", [list, tuple, np.array, galois.FieldArray])
    def test_new(self, field, type1):
        v = [int(field.Random()), int(field.Random()), int(field.Random()), int(field.Random())]
        vt = convert_1d(v, type1, field)
        a = field(vt)
        assert type(a) is field
        assert array_equal(a, v)

    @pytest.mark.parametrize("type1", [list, tuple, np.array, galois.FieldArray])
    def test_valid_dtype(self, field, type1):
        v = [int(field.Random()), int(field.Random()), int(field.Random()), int(field.Random())]
        vt = convert_1d(v, type1, field)
        dtype = valid_dtype(field)
        a = field(vt, dtype=dtype)
        assert type(a) is field
        assert a.dtype == dtype
        assert array_equal(a, v)

    @pytest.mark.parametrize("type1", [list, tuple, np.array, galois.FieldArray])
    def test_invalid_dtype(self, field, type1):
        v = [int(field.Random()), int(field.Random()), int(field.Random()), int(field.Random())]
        vt = convert_1d(v, type1, field)
        dtype = invalid_dtype(field)
        with pytest.raises(TypeError):
            field(vt, dtype=dtype)

    @pytest.mark.parametrize("type1", [list, tuple, np.array])
    def test_non_integer(self, field, type1):
        v = [int(field.Random()), float(field.Random()), int(field.Random()), int(field.Random())]
        vt = convert_1d(v, type1, field)
        with pytest.raises((TypeError, ValueError)):
            field(vt)

    @pytest.mark.parametrize("type1", [list, tuple, np.array])
    def test_out_of_range_low(self, field, type1):
        v = [int(field.Random()), -1, int(field.Random()), int(field.Random())]
        vt = convert_1d(v, type1, field)
        with pytest.raises(ValueError):
            field(vt)

    @pytest.mark.parametrize("type1", [list, tuple, np.array])
    def test_out_of_range_high(self, field, type1):
        v = [int(field.Random()), field.order, int(field.Random()), int(field.Random())]
        vt = convert_1d(v, type1, field)
        with pytest.raises(ValueError):
            field(vt)

    def test_copy_true(self, field):
        v = [int(field.Random(low=1)), int(field.Random()), int(field.Random()), int(field.Random())]
        va = np.array(v, dtype=field.dtypes[0])
        a = field(va, copy=True)
        assert type(a) is field
        assert array_equal(a, v)
        va[0] = 0  # Change original array
        assert array_equal(a, v)

    def test_default_order_c(self, field):
        v = [int(field.Random()), int(field.Random()), int(field.Random()), int(field.Random())]
        va = np.array(v, order="C", dtype=field.dtypes[0])
        a = field(va)  # Default order is "K" which keeps current
        assert type(a) is field
        assert a.flags["C_CONTIGUOUS"]
        assert a.flags["F_CONTIGUOUS"]

    def test_default_order_f(self, field):
        v = [int(field.Random()), int(field.Random()), int(field.Random()), int(field.Random())]
        va = np.array(v, order="F", dtype=field.dtypes[0])
        a = field(va)  # Default order is "K" which keeps current
        assert type(a) is field
        assert a.flags["C_CONTIGUOUS"]
        assert a.flags["F_CONTIGUOUS"]

    def test_order_c(self, field):
        v = [int(field.Random()), int(field.Random()), int(field.Random()), int(field.Random())]
        va = np.array(v, order="F", dtype=field.dtypes[0])
        a = field(va, order="C")
        assert type(a) is field
        assert a.flags["C_CONTIGUOUS"]
        assert a.flags["F_CONTIGUOUS"]

    def test_order_f(self, field):
        v = [int(field.Random()), int(field.Random()), int(field.Random()), int(field.Random())]
        va = np.array(v, order="C", dtype=field.dtypes[0])
        a = field(va, order="F")
        assert type(a) is field
        assert a.flags["C_CONTIGUOUS"]
        assert a.flags["F_CONTIGUOUS"]

    def test_ndmin(self, field):
        v = [int(field.Random()), int(field.Random()), int(field.Random()), int(field.Random())]
        a = field(v, ndmin=3)
        assert type(a) is field
        assert a.shape == (1, 1, 4)


class Test2D:
    """
    Tests for instantiating 2D arrays.
    """

    @pytest.mark.parametrize("type1", [list, tuple, np.array, galois.FieldArray])
    def test_new(self, field, type1):
        v = [[int(field.Random()), int(field.Random())], [int(field.Random()), int(field.Random())]]
        vt = convert_2d(v, type1, field)
        a = field(vt)
        assert type(a) is field
        assert array_equal(a, v)

    @pytest.mark.parametrize("type1", [list, tuple, np.array, galois.FieldArray])
    def test_valid_dtype(self, field, type1):
        v = [[int(field.Random()), int(field.Random())], [int(field.Random()), int(field.Random())]]
        vt = convert_2d(v, type1, field)
        dtype = valid_dtype(field)
        a = field(vt, dtype=dtype)
        assert type(a) is field
        assert a.dtype == dtype
        assert array_equal(a, v)

    @pytest.mark.parametrize("type1", [list, tuple, np.array, galois.FieldArray])
    def test_invalid_dtype(self, field, type1):
        v = [[int(field.Random()), int(field.Random())], [int(field.Random()), int(field.Random())]]
        vt = convert_2d(v, type1, field)
        dtype = invalid_dtype(field)
        with pytest.raises(TypeError):
            field(vt, dtype=dtype)

    @pytest.mark.parametrize("type1", [list, tuple, np.array])
    def test_non_integer(self, field, type1):
        v = [[int(field.Random()), float(field.Random())], [int(field.Random()), int(field.Random())]]
        vt = convert_2d(v, type1, field)
        with pytest.raises((TypeError, ValueError)):
            field(vt)

    @pytest.mark.parametrize("type1", [list, tuple, np.array])
    def test_out_of_range_low(self, field, type1):
        v = [[int(field.Random()), -1], [int(field.Random()), int(field.Random())]]
        vt = convert_2d(v, type1, field)
        with pytest.raises(ValueError):
            field(vt)

    @pytest.mark.parametrize("type1", [list, tuple, np.array])
    def test_out_of_range_high(self, field, type1):
        v = [[int(field.Random()), field.order], [int(field.Random()), int(field.Random())]]
        vt = convert_2d(v, type1, field)
        with pytest.raises(ValueError):
            field(vt)

    def test_copy_true(self, field):
        v = [[int(field.Random(low=1)), int(field.Random())], [int(field.Random()), int(field.Random())]]
        va = np.array(v, dtype=field.dtypes[0])
        a = field(va, copy=True)
        assert type(a) is field
        assert array_equal(a, v)
        va[0][0] = 0  # Change original array
        assert array_equal(a, v)

    def test_default_order_c(self, field):
        v = [[int(field.Random()), int(field.Random())], [int(field.Random()), int(field.Random())]]
        va = np.array(v, order="C", dtype=field.dtypes[0])
        a = field(va)  # Default order is "K" which keeps current
        assert type(a) is field
        assert a.flags["C_CONTIGUOUS"]
        assert not a.flags["F_CONTIGUOUS"]

    def test_default_order_f(self, field):
        v = [[int(field.Random()), int(field.Random())], [int(field.Random()), int(field.Random())]]
        va = np.array(v, order="F", dtype=field.dtypes[0])
        a = field(va)  # Default order is "K" which keeps current
        assert type(a) is field
        assert not a.flags["C_CONTIGUOUS"]
        assert a.flags["F_CONTIGUOUS"]

    def test_order_c(self, field):
        v = [[int(field.Random()), int(field.Random())], [int(field.Random()), int(field.Random())]]
        va = np.array(v, order="F", dtype=field.dtypes[0])
        a = field(va, order="C")
        assert type(a) is field
        assert a.flags["C_CONTIGUOUS"]
        assert not a.flags["F_CONTIGUOUS"]

    def test_order_f(self, field):
        v = [[int(field.Random()), int(field.Random())], [int(field.Random()), int(field.Random())]]
        va = np.array(v, order="C", dtype=field.dtypes[0])
        a = field(va, order="F")
        assert type(a) is field
        assert not a.flags["C_CONTIGUOUS"]
        assert a.flags["F_CONTIGUOUS"]

    def test_ndmin(self, field):
        v = [[int(field.Random()), int(field.Random())], [int(field.Random()), int(field.Random())]]
        a = field(v, ndmin=3)
        assert type(a) is field
        assert a.shape == (1, 2, 2)


class TestVerify:
    """
    Tests for the `verify` keyword argument during FieldArray instantiation.
    """

    def test_abstract_classes_still_raise(self):
        v = [0, 1, 0, 1]
        with pytest.raises(NotImplementedError):
            galois.Array(v, verify=False)
        with pytest.raises(NotImplementedError):
            galois.FieldArray(v, verify=False)

    def test_verify_false_copy_false_shares_memory(self, field):
        v = [int(field.Random(low=1)), int(field.Random()), int(field.Random()), int(field.Random())]
        va = np.array(v, dtype=field.dtypes[0])
        a = field(va, copy=False, verify=False)
        assert type(a) is field
        assert a.dtype == field.dtypes[0]
        assert array_equal(a, v)
        assert np.shares_memory(a, va)

        va[0] = 0
        assert a[0] == 0

    def test_verify_false_copy_true_no_memory_sharing(self, field):
        v = [int(field.Random(low=1)), int(field.Random()), int(field.Random()), int(field.Random())]
        va = np.array(v, dtype=field.dtypes[0])
        a = field(va, copy=True, verify=False)
        assert type(a) is field
        assert a.dtype == field.dtypes[0]
        assert array_equal(a, v)
        assert not np.shares_memory(a, va)

        va[0] = 0
        assert array_equal(a, v)

    def test_verify_true_default_rejects_out_of_range(self, field):
        dtype = field.dtypes[-1]
        for bad_val in [-1, field.order]:
            va = np.array([0, bad_val], dtype=dtype)
            with pytest.raises(ValueError):
                field(va, dtype=dtype)
            with pytest.raises(ValueError):
                field(va, dtype=dtype, verify=True)

    def test_verify_false_skips_range_check(self, field):
        dtype = field.dtypes[-1]
        va = np.array([0, field.order], dtype=dtype)
        a = field(va, dtype=dtype, copy=False, verify=False)
        assert type(a) is field
        assert a.dtype == dtype
        assert np.shares_memory(a, va)
        assert a.view(np.ndarray)[1] == field.order

    def test_verify_false_explicit_dtype(self, field):
        dtype = valid_dtype(field)
        v = [int(field.Random()), int(field.Random()), int(field.Random())]
        va = np.array(v, dtype=dtype)
        a = field(va, dtype=dtype, copy=False, verify=False)
        assert type(a) is field
        assert a.dtype == dtype
        assert array_equal(a, v)
        assert np.shares_memory(a, va)

    def test_verify_false_invalid_dtype_raises(self, field):
        va = np.array([0, 1], dtype=field.dtypes[0])
        dtype = invalid_dtype(field)
        with pytest.raises(TypeError):
            field(va, dtype=dtype, verify=False)

    @pytest.mark.parametrize(
        "va",
        [
            np.array([0.0, 1.0], dtype=np.float64),
            np.array([0.0, 1.0], dtype=np.float32),
            np.array([False, True], dtype=np.bool_),
            np.array(["0", "1"]),
            np.array([0 + 0j, 1 + 0j], dtype=np.complex128),
            np.array([(0,), (1,)], dtype=[("a", "u1")]),
        ],
    )
    @pytest.mark.parametrize("copy", [True, False])
    def test_verify_false_non_integer_ndarray_raises(self, field, va, copy):
        with pytest.raises(TypeError):
            field(va, copy=copy, verify=False)

    def test_verify_false_dtype_mismatch_copy_semantics(self):
        # int64 is a valid non-default dtype for GF2 (default dtype is uint8)
        va = np.array([0, 1, 1, 0], dtype=np.int64)

        # With copy=True and dtype=None, casts cleanly to default uint8 without sharing memory
        a_copy = galois.GF2(va, copy=True, verify=False)
        assert type(a_copy) is galois.GF2
        assert a_copy.dtype == np.uint8
        assert not np.shares_memory(a_copy, va)
        assert np.array_equal(a_copy, va)

        # With copy=False and matching explicit dtype=va.dtype, zero-copy view succeeds
        a_view = galois.GF2(va, dtype=va.dtype, copy=False, verify=False)
        assert type(a_view) is galois.GF2
        assert a_view.dtype == np.int64
        assert np.shares_memory(a_view, va)

        # With copy=False and dtype=None (mismatched uint8 vs int64):
        # NumPy 2.x raises ValueError because copy cannot be avoided; NumPy 1.x falls back to copying.
        if int(np.__version__.split(".")[0]) >= 2:
            with pytest.raises(ValueError):
                galois.GF2(va, copy=False, verify=False)
        else:
            a_compat = galois.GF2(va, copy=False, verify=False)
            assert type(a_compat) is galois.GF2
            assert a_compat.dtype == np.uint8
            assert not np.shares_memory(a_compat, va)

    def test_verify_false_strided_array(self, field):
        v = [int(field.Random(low=1)) for _ in range(6)]
        base = np.array(v, dtype=field.dtypes[0])
        strided = base[::2]
        assert not strided.flags["C_CONTIGUOUS"]

        a = field(strided, copy=False, verify=False)
        assert type(a) is field
        assert a.dtype == field.dtypes[0]
        assert array_equal(a, v[::2])
        assert np.shares_memory(a, base)
        assert np.shares_memory(a, strided)

        base[0] = 0
        assert a[0] == 0

    def test_verify_false_empty_array(self, field):
        va = np.array([], dtype=field.dtypes[0])
        a = field(va, copy=False, verify=False)
        assert type(a) is field
        assert a.dtype == field.dtypes[0]
        assert a.shape == (0,)
        assert a.size == 0

    def test_verify_false_from_other_field_array(self):
        GF256 = galois.GF(2**8)
        src = GF256([0, 1, 1, 0])
        dst = galois.GF2(src, copy=False, verify=False)
        assert type(dst) is galois.GF2
        assert dst.dtype == np.uint8
        assert np.shares_memory(dst, src)
        assert np.array_equal(dst + galois.GF2([1, 1, 0, 0]), galois.GF2([1, 0, 1, 0]))

    def test_verify_false_ndmin(self, field):
        v = [int(field.Random()), int(field.Random())]
        va = np.array(v, dtype=field.dtypes[0])
        a = field(va, copy=False, ndmin=3, verify=False)
        assert type(a) is field
        assert a.shape == (1, 1, 2)
        assert np.shares_memory(a, va)

    def test_verify_false_order(self, field):
        v = [[int(field.Random()), int(field.Random())], [int(field.Random()), int(field.Random())]]
        va_f = np.array(v, order="F", dtype=field.dtypes[0])

        a_k = field(va_f, copy=False, order="K", verify=False)
        assert type(a_k) is field
        assert a_k.flags["F_CONTIGUOUS"]
        assert not a_k.flags["C_CONTIGUOUS"]
        assert np.shares_memory(a_k, va_f)

        a_c = field(va_f, copy=True, order="C", verify=False)
        assert type(a_c) is field
        assert a_c.flags["C_CONTIGUOUS"]
        assert not a_c.flags["F_CONTIGUOUS"]
        assert not np.shares_memory(a_c, va_f)

    def test_verify_false_python_list_and_scalar(self, field):
        v = [int(field.Random()), int(field.Random()), int(field.Random())]
        a = field(v, verify=False)
        assert type(a) is field
        assert array_equal(a, v)

        s = field(v[0], verify=False)
        assert type(s) is field
        assert s.ndim == 0
        assert s == v[0]

    @pytest.mark.parametrize("bad_verify", [1, 0, "false", None])
    def test_verify_invalid_type(self, bad_verify):
        va = np.array([0, 1], dtype=np.uint8)
        with pytest.raises(TypeError):
            galois.GF2(va, verify=bad_verify)

    def test_verify_keyword_only(self):
        va = np.array([0, 1], dtype=np.uint8)
        with pytest.raises(TypeError):
            galois.GF2(va, None, False, "K", 0, False)

    def test_verify_false_gf2_and_small_fields(self):
        # GF2
        a2 = np.array([0, 1, 1, 0], dtype=np.uint8)
        x2 = galois.GF2(a2, copy=False, verify=False)
        assert type(x2) is galois.GF2
        assert np.shares_memory(x2, a2)
        assert np.array_equal(x2 + galois.GF2([1, 1, 0, 0]), galois.GF2([1, 0, 1, 0]))
        with pytest.raises(ValueError):
            galois.GF2(np.array([0, 2], dtype=np.uint8))

        # GF(2**8)
        GF256 = galois.GF(2**8)
        a256 = np.array([0, 1, 128, 255], dtype=np.uint8)
        x256 = GF256(a256, copy=False, verify=False)
        assert type(x256) is GF256
        assert np.shares_memory(x256, a256)
        assert np.array_equal(x256 + x256, GF256.Zeros(4))

        # GF(7)
        GF7 = galois.GF(7)
        a7 = np.array([0, 3, 6], dtype=np.uint8)
        x7 = GF7(a7, copy=False, verify=False)
        assert type(x7) is GF7
        assert np.shares_memory(x7, a7)
        assert np.array_equal(x7 + GF7([1, 5, 2]), GF7([1, 1, 1]))
        with pytest.raises(ValueError):
            GF7(np.array([0, 7], dtype=np.uint8))
        with pytest.raises(ValueError):
            GF7(np.array([-1, 0], dtype=np.int8))


def convert_0d(v, type1, field):
    if type1 is int:
        vt = v
    elif type1 in [list, tuple]:
        vt = type1([v])
    elif type1 is np.array and field.dtypes == [np.object_]:
        vt = np.array(v, dtype=np.object_)
    elif type1 is np.array:
        vt = np.array(v)
    elif type1 is galois.FieldArray:
        vt = field(v)
    else:
        raise NotImplementedError
    return vt


def convert_1d(v, type1, field):
    if type1 is galois.FieldArray:
        vt = field(v)
    elif type1 is np.array and field.dtypes == [np.object_]:
        vt = np.array(v, dtype=np.object_)
    elif type1 is np.array:
        vt = np.array(v)
    else:
        vt = type1(v)
    return vt


def convert_2d(v, type1, field):
    if type1 is galois.FieldArray:
        vt = field(v)
    elif type1 is np.array and field.dtypes == [np.object_]:
        vt = np.array(v, dtype=np.object_)
    elif type1 is np.array:
        vt = np.array(v)
    elif type1 in [list, tuple]:
        vt = type1([type1(a) for a in v])
    else:
        raise NotImplementedError
    return vt
