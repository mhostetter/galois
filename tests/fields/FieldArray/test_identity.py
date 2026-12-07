"""
Test FieldArray Identity().
"""

import pytest

from ..conftest import invalid_dtype, valid_dtype


def test_exceptions_invalid_dtype(field):
    dtype = invalid_dtype(field)
    size = 4
    with pytest.raises(TypeError):
        field.Identity(size, dtype=dtype)


def test_construction(field):
    size = 4
    a = field.Identity(size)
    for i in range(size):
        for j in range(size):
            assert a[i, j] == 1 if i == j else a[i, j] == 0
    assert type(a) is field
    assert a.dtype == field.dtypes[0]
    assert a.shape == (size, size)


def test_valid_dtype(field):
    dtype = valid_dtype(field)
    size = 4
    a = field.Identity(size, dtype=dtype)
    for i in range(size):
        for j in range(size):
            assert a[i, j] == 1 if i == j else a[i, j] == 0
    assert type(a) is field
    assert a.dtype == dtype
    assert a.shape == (size, size)
