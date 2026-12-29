"""
Test finite-field remainder.
"""

import random

import numpy as np
import pytest


def test_exceptions(field):
    x = field([0, 1])

    with pytest.raises(TypeError):
        x % 1
    with pytest.raises(TypeError):
        1 % x


def test_vectors(field_divide):
    GF = field_divide["GF"]
    dtype = random.choice(GF.dtypes)
    x = GF.Random(10, dtype=dtype)
    y = GF.Random(10, low=1, dtype=dtype)

    r = x % y
    assert np.all(r == 0)
    assert type(r) is GF
    assert r.dtype == dtype
