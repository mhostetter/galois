"""
Test FieldArray Ones().
"""

import numpy as np
import pytest

from ..conftest import invalid_dtype, valid_dtype


@pytest.mark.parametrize("shape", [(), (4,), (4, 4)])
def test_exceptions_invalid_dtype(field, shape):
    dtype = invalid_dtype(field)
    with pytest.raises(TypeError):
        field.Ones(shape, dtype=dtype)


@pytest.mark.parametrize("shape", [(), (4,), (4, 4)])
def test_construction(field, shape):
    a = field.Ones(shape)
    assert np.all(a == 1)
    assert type(a) is field
    assert a.dtype == field.dtypes[0]
    assert a.shape == shape


@pytest.mark.parametrize("shape", [(), (4,), (4, 4)])
def test_valid_dtype(field, shape):
    dtype = valid_dtype(field)
    a = field.Ones(shape, dtype=dtype)
    assert np.all(a == 1)
    assert type(a) is field
    assert a.dtype == dtype
    assert a.shape == shape
