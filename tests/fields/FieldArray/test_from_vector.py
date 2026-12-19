"""
Test FieldArray Vector().
"""

import numpy as np
import pytest

import galois

from ..conftest import invalid_dtype, valid_dtype


def test_exceptions():
    GF = galois.GF(7**3)
    with pytest.raises(TypeError):
        GF.Vector([1, 2.0, 3])
    with pytest.raises(TypeError):
        GF.Vector([1, 2, 3], dtype=invalid_dtype(GF))

    with pytest.raises(ValueError):
        GF.Vector([1, 2, 3, 4])


@pytest.mark.parametrize("shape", [(), (4,), (4, 4)])
def test_exceptions_invalid_dtype(field, shape):
    v_dtype = valid_dtype(field.prime_subfield)
    v_shape = list(shape) + [field.degree]
    v = field.prime_subfield.Random(v_shape, dtype=v_dtype)
    dtype = invalid_dtype(field)
    with pytest.raises(TypeError):
        field.Vector(v, dtype=dtype)


@pytest.mark.parametrize("shape", [(), (4,), (4, 4)])
def test_valid_dtype(field, shape):
    v_dtype = valid_dtype(field.prime_subfield)
    v_shape = list(shape) + [field.degree]
    v = field.prime_subfield.Random(v_shape, dtype=v_dtype)
    dtype = valid_dtype(field)
    a = field.Vector(v, dtype=dtype)
    assert np.all(a >= 0) and np.all(a < field.order)
    assert type(a) is field
    assert a.dtype == dtype
    assert a.shape == shape

    # Confirm the inverse operation reverts to the original array
    assert np.array_equal(a.vector(), v)
