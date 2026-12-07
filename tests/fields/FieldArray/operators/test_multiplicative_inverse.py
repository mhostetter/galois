"""
Test finite-field multiplicative inversion.
"""

import random

import numpy as np
import pytest


def test_exceptions(field):
    x = field([0, 1])

    with pytest.raises(ZeroDivisionError):
        field(1) / x
    with pytest.raises(ZeroDivisionError):
        field(1) // x
    with pytest.raises(ZeroDivisionError):
        x**-1
    with pytest.raises(ZeroDivisionError):
        np.reciprocal(x)


def test_vectors(field_multiplicative_inverse):
    GF, X, Z = field_multiplicative_inverse["GF"], field_multiplicative_inverse["X"], field_multiplicative_inverse["Z"]
    dtype = random.choice(GF.dtypes)
    x = X.astype(dtype)

    z = GF(1, dtype=dtype) / x  # Need dtype of "1" to be as large as x for `z.dtype == dtype`
    assert np.array_equal(z, Z)
    assert type(z) is GF
    assert z.dtype == dtype

    z = GF(1, dtype=dtype) // x  # Need dtype of "1" to be as large as x for `z.dtype == dtype`
    assert np.array_equal(z, Z)
    assert type(z) is GF
    assert z.dtype == dtype

    z = x**-1
    assert np.array_equal(z, Z)
    assert type(z) is GF
    assert z.dtype == dtype
