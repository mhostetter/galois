"""
Test finite-field power.
"""

import random

import numpy as np
import pytest

import galois

from ...conftest import randint


def test_exceptions_zero_to_negative_power(field):
    x = field.Random(10)
    x[0] = 0  # Ensure one value is zero
    with pytest.raises(ZeroDivisionError):
        y = -3
        x**y
    with pytest.raises(ZeroDivisionError):
        y = -3 * np.ones(x.size, field.dtypes[-1])
        x**y


def test_vectors(field_power):
    GF, X, Y, Z = field_power["GF"], field_power["X"], field_power["Y"], field_power["Z"]
    dtype = random.choice(GF.dtypes)
    x = X.astype(dtype)
    y = Y  # Don't convert this, it's not a field element

    z = x**y
    assert np.array_equal(z, Z)
    assert type(z) is GF
    assert z.dtype == dtype


def test_zero_to_zero(field_power):
    GF = field_power["GF"]
    dtype = random.choice(GF.dtypes)
    x = GF.Zeros(10, dtype=dtype)
    y = np.zeros(10, GF.dtypes[-1])
    z = x**y
    Z = np.ones(10, GF.dtypes[-1])
    assert np.array_equal(z, Z)
    assert type(z) is GF
    assert z.dtype == dtype


def test_zero_to_positive_integer(field_power):
    GF = field_power["GF"]
    dtype = random.choice(GF.dtypes)
    x = GF.Zeros(10, dtype=dtype)
    y = randint(1, 2 * GF.order, 10, GF.dtypes[-1])
    z = x**y
    Z = np.zeros(10, GF.dtypes[-1])
    assert np.array_equal(z, Z)
    assert type(z) is GF
    assert z.dtype == dtype


def test_square(field_power):
    GF = field_power["GF"]
    dtype = random.choice(GF.dtypes)
    x = GF.Random(10, dtype=dtype)
    x[0:2] = [0, 1]

    z = x**2
    assert np.array_equal(z, x * x)
    assert type(z) is GF
    assert z.dtype == dtype


def test_large_exponent():
    """
    Regression test for int64 overflow in lookup-table exponentiation.

    In the lookup power function, the index is computed as (m * b) % (ORDER - 1) where
    m = LOG[a]. When b is large, m * b can overflow int64 before the modulo is applied,
    producing a wrong result. The correct computation reduces b first:
    (m * (b % (ORDER - 1))) % (ORDER - 1).
    """
    GF = galois.GF(2**8, compile="jit-lookup")  # Small field with lookup tables
    assert GF.ufunc_mode == "jit-lookup"

    # Pick an element whose discrete log is large to maximize the m * b product.
    # LOG[primitive_element] = 1, so alpha^254 has LOG value 254 (= ORDER - 2).
    x = GF.primitive_element**254

    # Exponent fits in int64, but m * b = 254 * 10^17 ≈ 2.5e19 overflows int64 max ≈ 9.2e18
    big_exp = 10**17
    small_exp = big_exp % (GF.order - 1)  # Equivalent exponent, no overflow risk

    assert x**big_exp == x**small_exp
