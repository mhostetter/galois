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


@pytest.mark.parametrize("order", [2, 251, 256])
@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int64, np.uint64])
def test_input_bounds(order, dtype):
    GF = galois.GF(order)
    maximum = min(order - 1, np.iinfo(dtype).max)
    values = np.array([[0, maximum], [maximum, 0]], dtype=dtype)[:, ::-1]
    np.testing.assert_array_equal(GF(values), values)
    assert GF(values[:0]).shape == (0, 2)

    for invalid in [-256, -1, order, 256, 257, 2**63]:
        if np.iinfo(dtype).min <= invalid <= np.iinfo(dtype).max:
            values[0, 0] = invalid
            with pytest.raises(ValueError, match=rf"not \[{invalid}\]"):
                GF(values)
            with pytest.raises(ValueError):
                GF.Zeros(values.shape)[:] = values


@pytest.mark.parametrize("value", [2, np.int64(2), [2], ((2,),), np.array([2]), np.array([2], dtype=object)])
def test_verify_bounds(value):
    with pytest.raises(ValueError):
        galois.GF2(value)
    result = galois.GF2(value, verify=False)
    np.testing.assert_array_equal(result.view(np.ndarray), value)
    with pytest.raises(ValueError):
        result[...] = 2


def test_verify_false_converts_strings():
    GF = galois.GF(3**5)
    np.testing.assert_array_equal(GF([["x^2 + 2x + 2", 4]], verify=False), [[17, 4]])
    assert GF("x^2 + 2x + 2", verify=False) == 17


@pytest.mark.parametrize("value", [1.5, [1.5], np.array([1.5]), np.array([1.5], dtype=object)])
def test_verify_false_preserves_type_checks(value):
    with pytest.raises(TypeError):
        galois.GF2(value, verify=False)


def test_verify_keyword():
    with pytest.raises(TypeError):
        galois.GF2(1, verify=None)
    with pytest.raises(TypeError):
        galois.GF2(1, dtype=float, verify=False)


def test_constructor_keyword_only_options():
    data = np.array([0, 1], dtype=np.int16)
    result = galois.GF2(data, np.int16, copy=False, order="K", ndmin=2, verify=True)
    assert result.shape == (1, 2)
    assert np.shares_memory(result, data)
    with pytest.raises(TypeError):
        galois.GF2(data, np.int16, False)


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("copy", [True, False, None])
def test_copy_policy(copy, verify):
    data = np.array([[1, 0], [0, 1]], dtype=np.uint8)
    result = galois.GF2(data, copy=copy, verify=verify, ndmin=3)
    assert result.shape == (1, 2, 2)
    assert np.shares_memory(result, data) == (copy is not True)
    data[0, 0] = 0
    assert int(result[0, 0, 0]) == int(copy is True)


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("dtype", galois.GF2.dtypes)
def test_view_preserves_input_dtype(dtype, verify):
    data = np.array([0, 1, 0], dtype=dtype)[::-1]
    result = galois.GF2(data, copy=False, verify=verify)
    assert result.dtype == data.dtype
    assert np.shares_memory(result, data)
    result[0] = 1
    assert data[0] == 1


@pytest.mark.parametrize("verify", [True, False])
def test_view_requires_supported_dtype(verify):
    GF = galois.GF(257)
    with pytest.raises(TypeError):
        GF(np.array([0, 1], dtype=np.uint8), copy=False, verify=verify)


def test_view_verification():
    data = np.array([0, 2], dtype=np.int64)
    with pytest.raises(ValueError):
        galois.GF2(data, copy=False)
    result = galois.GF2(data, dtype=None, copy=False, verify=False)
    assert result.dtype == data.dtype
    assert np.shares_memory(result, data)


def test_copy_if_needed():
    data = np.array([[0, 1], [1, 0]], dtype=np.int64)
    result = galois.GF2(data, copy=None, order="F", ndmin=3)
    assert not np.shares_memory(result, data)
    assert result.dtype == np.uint8
    assert result.flags.f_contiguous
    np.testing.assert_array_equal(result, data[None, ...])
    with pytest.raises(ValueError):
        galois.GF2(data, dtype=np.uint8, copy=False)
    with pytest.raises(ValueError):
        galois.GF2(data, copy=False, order="F")


@pytest.mark.parametrize("data", [1, "1", [1], (1,), np.array([1], dtype=object)])
def test_copy_requires_array(data):
    with pytest.raises(ValueError):
        galois.GF2(data, copy=False)
    assert int(galois.GF2(data, copy=None).reshape(())) == 1


def test_zero_dimensional_view():
    x = galois.GF2(1)
    assert np.shares_memory(galois.GF2(x, copy=False), x)


def test_object_conversion():
    GF = galois.GF(2**100)
    data = np.array([[2**80, "1"]], dtype=object)
    result = GF(data)
    assert not np.shares_memory(result, data)
    assert data[0, 1] == "1"
    np.testing.assert_array_equal(result.view(np.ndarray), [[2**80, 1]])
    assert GF(np.array(2**80, dtype=object)).shape == ()
    assert GF(np.empty((0, 2), dtype=object)).shape == (0, 2)
    with pytest.raises(ValueError):
        galois.GF2([[2**80, "1"]])


def test_report_both_bounds():
    values = np.array([0, -1, 1, 2], dtype=np.int8)
    with pytest.raises(ValueError, match=r"not \[-1\s+2\]"):
        galois.GF2(values)


def test_invalid_string_coefficients():
    GF = galois.GF(2**8)
    for x in ("3x", ["x", "3x"], "x^2 + x^2"):
        with pytest.raises(ValueError):
            GF(x)
    assert galois.GF(3**2)("-2x + 2") == 5
