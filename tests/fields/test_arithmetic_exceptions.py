"""
A pytest module to test exception raising for invalid FieldArray arithmetic.
"""

import numpy as np
import pytest

import galois

from .conftest import randint


def test_add_int_scalar(field):
    x = field.Random(10)
    y = int(randint(0, field.order, 1, field.dtypes[-1]))
    with pytest.raises(TypeError):
        x + y
    with pytest.raises(TypeError):
        y + x


def test_add_int_array(field):
    x = field.Random(10)
    y = randint(0, field.order, 10, field.dtypes[-1])
    with pytest.raises(TypeError):
        x + y
    with pytest.raises(TypeError):
        y + x


def test_right_add_int_scalar(field):
    x = field.Random(10)
    y = int(randint(0, field.order, 1, field.dtypes[-1]))
    with pytest.raises(TypeError):
        x += y
    with pytest.raises(TypeError):
        y += x


def test_right_add_int_array(field):
    x = field.Random(10)
    y = randint(0, field.order, 10, field.dtypes[-1])
    with pytest.raises(TypeError):
        x += y
    with pytest.raises(TypeError):
        y += x


def test_subtract_int_scalar(field):
    x = field.Random(10)
    y = int(randint(0, field.order, 1, field.dtypes[-1]))
    with pytest.raises(TypeError):
        x - y
    with pytest.raises(TypeError):
        y - x


def test_subtract_int_array(field):
    x = field.Random(10)
    y = randint(0, field.order, 10, field.dtypes[-1])
    with pytest.raises(TypeError):
        x - y
    with pytest.raises(TypeError):
        y - x


def test_right_subtract_int_scalar(field):
    x = field.Random(10)
    y = int(randint(0, field.order, 1, field.dtypes[-1]))
    with pytest.raises(TypeError):
        x -= y
    with pytest.raises(TypeError):
        y -= x


def test_right_subtract_int_array(field):
    x = field.Random(10)
    y = randint(0, field.order, 10, field.dtypes[-1])
    with pytest.raises(TypeError):
        x -= y
    with pytest.raises(TypeError):
        y -= x


# NOTE: Don't test multiply with integer because that is a valid operation, namely "multiple addition"


def test_divide_int_scalar(field):
    x = field.Random(10, low=1)
    y = int(randint(1, field.order, 1, field.dtypes[-1]))
    with pytest.raises(TypeError):
        x / y
    with pytest.raises(TypeError):
        x // y
    with pytest.raises(TypeError):
        y / x
    with pytest.raises(TypeError):
        y // x


def test_divide_int_array(field):
    x = field.Random(10, low=1)
    y = randint(1, field.order, 10, field.dtypes[-1])
    with pytest.raises(TypeError):
        x / y
    with pytest.raises(TypeError):
        x // y
    with pytest.raises(TypeError):
        y / x
    with pytest.raises(TypeError):
        y // x


def test_right_divide_int_scalar(field):
    x = field.Random(10, low=1)
    y = int(randint(1, field.order, 1, field.dtypes[-1]))
    with pytest.raises(TypeError):
        x /= y
    with pytest.raises(TypeError):
        x //= y
    with pytest.raises(TypeError):
        y /= x
    with pytest.raises(TypeError):
        y //= x


def test_right_divide_int_array(field):
    x = field.Random(10, low=1)
    y = randint(1, field.order, 10, field.dtypes[-1])
    with pytest.raises(TypeError):
        x /= y
    with pytest.raises(TypeError):
        x //= y
    with pytest.raises(TypeError):
        y /= x
    with pytest.raises(TypeError):
        y //= x


def test_divide_by_zero(field):
    x = field.Random(10)
    with pytest.raises(ZeroDivisionError):
        y = field(0)
        x / y
    with pytest.raises(ZeroDivisionError):
        y = field.Random(10)
        y[0] = 0  # Ensure one value is zero
        x / y


def test_multiplicative_inverse_of_zero(field):
    x = field.Random(10)
    x[0] = 0  # Ensure one value is zero
    with pytest.raises(ZeroDivisionError):
        x**-1


# NOTE: Don't test power to integer because that's valid


def test_zero_to_negative_power(field):
    x = field.Random(10)
    x[0] = 0  # Ensure one value is zero
    with pytest.raises(ZeroDivisionError):
        y = -3
        x**y
    with pytest.raises(ZeroDivisionError):
        y = -3 * np.ones(x.size, field.dtypes[-1])
        x**y


def test_log_of_zero(field):
    with pytest.raises(ArithmeticError):
        x = field(0)
        np.log(x)
    with pytest.raises(ArithmeticError):
        x = field.Zeros(10)
        np.log(x)


def test_bitwise_and_shift_out_of_bounds():
    GF2 = galois.GF2
    x = GF2([1, 0, 1])

    with pytest.raises(ValueError):
        np.left_shift(x, 1)
    with pytest.raises(ValueError):
        x << 1
    with pytest.raises(ValueError):
        np.left_shift.outer(x, [0, 1])
    with pytest.raises(ValueError):
        x <<= 1
    assert np.array_equal(x, GF2([1, 0, 1]))
    with pytest.raises(ValueError):
        np.left_shift(x, 1, out=x)
    assert np.array_equal(x, GF2([1, 0, 1]))
    with pytest.raises(ValueError):
        np.left_shift.at(x, [0], 1)
    assert np.array_equal(x, GF2([1, 0, 1]))

    with pytest.raises(ValueError):
        np.bitwise_or(x, 0b10)
    with pytest.raises(ValueError):
        x | 0b10
    with pytest.raises(ValueError):
        x |= 0b10
    assert np.array_equal(x, GF2([1, 0, 1]))

    with pytest.raises(ValueError):
        x ^ 0b10

    GF3 = galois.GF(3)
    y = GF3([1, 2, 0])
    with pytest.raises(ValueError):
        y | GF3([0, 1, 0])
    with pytest.raises(ValueError):
        y ^ GF3([0, 1, 0])

    GF64 = galois.GF(2**64)
    z = GF64([1, 2, 3])
    with pytest.raises(ValueError):
        np.left_shift(z, 64)


def test_bitwise_and_shift_in_bounds():
    GF2 = galois.GF2
    x = GF2([1, 0, 1])

    assert np.array_equal(np.left_shift(x, 0), GF2([1, 0, 1]))
    assert np.array_equal(np.right_shift(x, 1), GF2([0, 0, 0]))
    assert np.array_equal(x & 1, GF2([1, 0, 1]))
    assert np.array_equal(x | 1, GF2([1, 1, 1]))
    assert np.array_equal(x ^ 1, GF2([0, 1, 0]))
    assert np.array_equal(np.positive(x), GF2([1, 0, 1]))

    x <<= 0
    assert np.array_equal(x, GF2([1, 0, 1]))
    np.left_shift.at(x, [1], 1)
    assert np.array_equal(x, GF2([1, 0, 1]))

    out = np.empty(3, dtype=x.dtype)
    res = np.bitwise_xor(x, 1, out=out)
    assert type(res) is GF2
    assert np.array_equal(res, GF2([0, 1, 0]))
    assert np.array_equal(out, np.array([0, 1, 0], dtype=x.dtype))
