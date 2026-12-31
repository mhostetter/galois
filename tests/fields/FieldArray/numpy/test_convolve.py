"""
A pytest module to test the accuracy of FieldArray advanced arithmetic.
"""

import random

import numpy as np
import pytest

import galois


def test_exceptions():
    a = galois.GF(5)([1, 2])
    b = galois.GF(7)([1, 2])

    with pytest.raises(TypeError):
        np.convolve(a, b)


def test_convolve(field_convolve):
    GF, X, Y, Z = field_convolve["GF"], field_convolve["X"], field_convolve["Y"], field_convolve["Z"]
    for x, y, z_truth in zip(X, Y, Z):
        dtype = random.choice(GF.dtypes)
        x = x.astype(dtype)
        y = y.astype(dtype)

        z = np.convolve(x, y)
        assert np.array_equal(z, z_truth)
        assert type(z) is GF
        assert z.dtype == dtype


@pytest.mark.parametrize("order", [2, 7, 257, 16, 27, 36893488147419103183, 2**100])
def test_resolved_convolution(order):
    field = galois.GF(order)
    previous = field.ufunc_mode
    a = field([order - 1, 1, order - 1])
    b = field([order - 1, 1])
    x = field(order - 1)
    expected = field([x * x, x + x, x * x + field(1), x])
    kernels = []
    try:
        for mode in field.ufunc_modes:
            field.compile(mode)
            kernels.append((mode, field._convolve.resolve(mode)))
            assert np.array_equal(np.convolve(a, b), expected)
            p = galois.Poly(a)
            assert p**3 == p * p * p
    finally:
        field.compile(previous)

    for mode, kernel in kernels:
        dtype = object if mode == "python-calculate" else np.int64
        actual = kernel(np.asarray(a, dtype=dtype), np.asarray(b, dtype=dtype))
        assert np.array_equal(actual, expected)
