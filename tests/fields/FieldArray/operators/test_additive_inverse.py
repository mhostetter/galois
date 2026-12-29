"""
Test finite-field additive inversion.
"""

import random

import numpy as np
import pytest


def test_exceptions(field):
    x = field([0, 1])

    with pytest.raises(ValueError):
        np.negative(x, out=field.Zeros(3))


def test_vectors(field_additive_inverse):
    GF, X, Z = field_additive_inverse["GF"], field_additive_inverse["X"], field_additive_inverse["Z"]
    dtype = random.choice(GF.dtypes)
    x = X.astype(dtype)

    z = -x
    assert np.array_equal(z, Z)
    assert type(z) is GF
    assert z.dtype == dtype
