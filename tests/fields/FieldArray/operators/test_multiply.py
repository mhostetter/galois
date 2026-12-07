"""
Test finite-field multiply.
"""

import random

import numpy as np


def test_vectors(field_multiply):
    GF, X, Y, Z = field_multiply["GF"], field_multiply["X"], field_multiply["Y"], field_multiply["Z"]
    dtype = random.choice(GF.dtypes)
    x = X.astype(dtype)
    y = Y.astype(dtype)

    z = x * y
    assert np.array_equal(z, Z)
    assert type(z) is GF
    assert z.dtype == dtype


def test_integer_scalar(field_scalar_multiply):
    GF, X, Y, Z = (
        field_scalar_multiply["GF"],
        field_scalar_multiply["X"],
        field_scalar_multiply["Y"],
        field_scalar_multiply["Z"],
    )
    dtype = random.choice(GF.dtypes)
    x = X.astype(dtype)
    y = Y  # Don't convert this, it's not a field element

    z = x * y
    assert np.array_equal(z, Z)
    assert type(z) is GF
    assert z.dtype == dtype

    z = y * x
    assert np.array_equal(z, Z)
    assert type(z) is GF
    assert z.dtype == dtype
