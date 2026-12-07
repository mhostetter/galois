"""
Test finite-field division.
"""

import random

import numpy as np
import pytest

from ...conftest import randint


def test_exceptions_int_scalar(field):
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


def test_exceptions_int_array(field):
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


def test_exceptions_in_place_int_scalar(field):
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


def test_exceptions_in_place_int_array(field):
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


def test_exceptions_zero_divisor(field):
    x = field.Random(10)
    with pytest.raises(ZeroDivisionError):
        y = field(0)
        x / y
    with pytest.raises(ZeroDivisionError):
        y = field.Random(10)
        y[0] = 0  # Ensure one value is zero
        x / y


def test_vectors(field_divide):
    GF, X, Y, Z = field_divide["GF"], field_divide["X"], field_divide["Y"], field_divide["Z"]
    dtype = random.choice(GF.dtypes)
    x = X.astype(dtype)
    y = Y.astype(dtype)

    z = x / y
    assert np.array_equal(z, Z)
    assert type(z) is GF
    assert z.dtype == dtype

    z = x // y
    assert np.array_equal(z, Z)
    assert type(z) is GF
    assert z.dtype == dtype
