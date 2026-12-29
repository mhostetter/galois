"""
Test FieldArray Vandermonde().
"""

import numpy as np
import pytest

import galois

from ..conftest import valid_dtype


def test_exceptions():
    GF = galois.GF(7)
    with pytest.raises(TypeError):
        GF.Vandermonde(2.0, 3, 3)
    with pytest.raises(TypeError):
        GF.Vandermonde(2, 3.0, 3)
    with pytest.raises(TypeError):
        GF.Vandermonde(2, 3, 3.0)

    with pytest.raises(ValueError):
        GF.Vandermonde(GF([2, 3]), 3, 3)
    with pytest.raises(ValueError):
        GF.Vandermonde(2, -3, 3)
    with pytest.raises(ValueError):
        GF.Vandermonde(2, 3, -3)


def test_construction(field):
    m, n = 3, 4
    dtype = valid_dtype(field)
    V = field.Vandermonde(field.primitive_element, m, n, dtype=dtype)
    assert type(V) is field
    assert V.dtype == dtype
    assert V.shape == (m, n)

    assert np.all(V[0, :] == 1)
    assert np.all(V[:, 0] == 1)
    assert np.array_equal(V[1, :], field.primitive_element ** np.arange(0, n))
