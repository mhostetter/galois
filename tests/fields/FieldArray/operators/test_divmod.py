"""
Test finite-field quotient and remainder.
"""

import random

import numpy as np
import pytest


def test_exceptions(field):
    x = field([0, 1])

    with pytest.raises(TypeError):
        np.divmod(x, 1)

    with pytest.raises(ZeroDivisionError):
        np.divmod(x, field(0))


def test_vectors(field_divide):
    GF = field_divide["GF"]
    dtype = random.choice(GF.dtypes)
    x = GF.Random(10, dtype=dtype)
    y = GF.Random(10, low=1, dtype=dtype)

    q, r = np.divmod(x, y)
    assert np.array_equal(q, x // y)
    assert type(q) is GF
    assert q.dtype == dtype
    assert np.all(r == 0)
    assert type(r) is GF
    assert r.dtype == dtype
