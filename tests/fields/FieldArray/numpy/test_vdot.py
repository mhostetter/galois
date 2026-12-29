"""
Test numpy.vdot().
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
        np.vdot(a, b)


def test_scalar(field):
    dtype = random.choice(field.dtypes)
    a = field.Random(dtype=dtype)
    b = field.Random(dtype=dtype)
    c = np.vdot(a, b)
    assert type(c) is field
    assert c.dtype == dtype
    assert array_equal(c, a * b)


def test_vector_vector(field):
    dtype = random.choice(field.dtypes)
    a = field.Random(3, dtype=dtype)
    b = field.Random(3, dtype=dtype)
    c = np.vdot(a, b)
    assert type(c) is field
    assert c.dtype == dtype
    assert array_equal(c, np.sum(a * b))


def test_matrix_matrix(field):
    dtype = random.choice(field.dtypes)
    A = field.Random((3, 3), dtype=dtype)
    B = field.Random((3, 3), dtype=dtype)
    C = np.vdot(A, B)
    assert type(C) is field
    assert C.dtype == dtype
    assert array_equal(C, np.sum(A.flatten() * B.flatten()))


def test_flattened_accumulator_precision():
    GF = galois.GF(251)
    a = GF(np.full((128, 128), 249))
    assert np.vdot(a, a) == a.size * 249**2 % 251


def test_empty_vdot():
    GF = galois.GF(9)
    assert np.vdot(GF.Zeros((2, 0)), GF.Zeros(0)) == 0
