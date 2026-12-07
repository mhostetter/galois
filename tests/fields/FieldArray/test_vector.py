"""
Test FieldArray vector().
"""

import numpy as np
import pytest

from ..conftest import invalid_dtype, valid_dtype


@pytest.mark.parametrize("shape", [(), (4,), (4, 4)])
def test_exceptions_invalid_dtype(field, shape):
    dtype = valid_dtype(field)
    a = field.Random(shape, dtype=dtype)

    v_dtype = invalid_dtype(field.prime_subfield)
    with pytest.raises(TypeError):
        a.vector(dtype=v_dtype)


@pytest.mark.parametrize("shape", [(), (4,), (4, 4)])
def test_valid_dtype(field, shape):
    dtype = valid_dtype(field)
    a = field.Random(shape, dtype=dtype)

    v_dtype = valid_dtype(field.prime_subfield)
    v_shape = tuple(list(shape) + [field.degree])
    v = a.vector(dtype=v_dtype)

    assert np.all(v >= 0) and np.all(v < field.prime_subfield.order)
    assert type(v) is field.prime_subfield
    assert v.dtype == v_dtype
    assert v.shape == v_shape

    # Confirm the inverse operation reverts to the original array
    assert np.array_equal(field.Vector(v), a)
