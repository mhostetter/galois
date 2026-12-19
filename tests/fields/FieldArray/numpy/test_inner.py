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


@pytest.mark.parametrize(("a_shape", "b_shape"), [((2, 3), (2, 3)), ((2, 3, 4), (5, 4)), ((2, 0), (3, 0))])
def test_extension_field_inner(a_shape, b_shape):
    field = galois.GF(2**4)
    a = field.Random(a_shape, seed=1)
    b = field.Random(b_shape, seed=2)
    expected = field.Zeros(a_shape[:-1] + b_shape[:-1])
    for i in np.ndindex(a_shape[:-1]):
        for j in np.ndindex(b_shape[:-1]):
            expected[i + j] = np.sum(a[i] * b[j])

    c = np.inner(a, b)
    assert type(c) is field
    assert c.dtype == a.dtype
    assert array_equal(c, expected)


@pytest.mark.parametrize("shape", [(0,), (3, 0), (2, 1, 0)])
def test_empty_vector(shape):
    GF = galois.GF(9)
    a, b = GF.Zeros(0), GF.Zeros(shape)
    for x in (np.inner(a, b), np.inner(b, a)):
        assert type(x) is GF
        assert np.array_equal(x, GF.Zeros(shape[:-1]))
