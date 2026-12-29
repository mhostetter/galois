"""
Test numpy.outer().
"""

import random

import numpy as np
import pytest

import galois

from ...conftest import array_equal


def test_exceptions():
    with pytest.raises(TypeError):
        a = galois.GF(2**4).Random(5)
        b = galois.GF(2**5).Random(5)
        np.outer(a, b)


def test_vector_vector(field):
    dtype = random.choice(field.dtypes)
    a = field.Random(3, dtype=dtype)
    b = field.Random(4, dtype=dtype)
    c = np.outer(a, b)
    assert type(c) is field
    assert c.dtype == dtype
    assert array_equal(c, np.multiply.outer(a, b))


def test_nd_nd(field):
    dtype = random.choice(field.dtypes)
    a = field.Random((3, 3), dtype=dtype)
    b = field.Random((4, 4), dtype=dtype)
    c = np.outer(a, b)
    assert type(c) is field
    assert c.dtype == dtype
    assert array_equal(c, np.multiply.outer(a.ravel(), b.ravel()))
