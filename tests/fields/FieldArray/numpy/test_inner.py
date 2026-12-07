"""
Test numpy.inner().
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
        np.inner(a, b)

    with pytest.raises(ValueError):
        a = galois.GF(2**4).Random((3, 4))
        b = galois.GF(2**4).Random((3, 5))
        np.inner(a, b)


def test_scalar_scalar(field):
    dtype = random.choice(field.dtypes)
    a = field.Random(dtype=dtype)
    b = field.Random(dtype=dtype)
    c = np.inner(a, b)
    assert type(c) is field
    assert c.dtype == dtype
    assert c == a * b


def test_vector_vector(field):
    dtype = random.choice(field.dtypes)
    a = field.Random(3, dtype=dtype)
    b = field.Random(3, dtype=dtype)
    c = np.inner(a, b)
    assert type(c) is field
    assert c.dtype == dtype
    assert array_equal(c, np.sum(a * b))
