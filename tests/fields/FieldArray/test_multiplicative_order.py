"""
Test FieldArray multiplicative_order().
"""

import random

import numpy as np
import pytest

import galois
from galois._fields import _array


def test_exceptions(field):
    with pytest.raises(ArithmeticError):
        field(0).multiplicative_order()
    with pytest.raises(ArithmeticError):
        field.Range(0, 2).multiplicative_order()


def test_vectors(field_multiplicative_order):
    GF, X, Z = field_multiplicative_order["GF"], field_multiplicative_order["X"], field_multiplicative_order["Z"]
    dtype = random.choice(GF.dtypes)
    x = X.astype(dtype)
    z = x.multiplicative_order()
    assert np.array_equal(z, Z)
    assert type(z) is np.ndarray


def test_identity_over_large_prime_field():
    """
    https://github.com/mhostetter/galois/issues/532
    """
    GF = galois.GF(2**64 - 59)
    assert GF(1).multiplicative_order() == 1


def test_reuse_order_divisors(monkeypatch):
    GF = galois.GF(65521)
    mode = GF.ufunc_mode
    try:
        GF.compile("jit-calculate")
        assert GF(17).multiplicative_order() == 65520

        def unexpected_divisors(order):
            pytest.fail("Repeated divisor enumeration")

        monkeypatch.setattr(_array, "divisors", unexpected_divisors)
        orders = GF([1, 65520, 17]).multiplicative_order()
        assert np.array_equal(orders, [1, 2, 65520])
        orders[0] = 99
        assert GF(1).multiplicative_order() == 1
    finally:
        GF.compile(mode)
