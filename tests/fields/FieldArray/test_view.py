"""
Test FieldArray view().
"""

import numpy as np
import pytest

import galois


def test_exceptions(field):
    v = np.array([0, 1, 0, 1], dtype=float)
    with pytest.raises(TypeError):
        v.view(field)


class TestView:
    """
    Tests for viewing arrays.
    """

    def test_valid_dtypes(self, field):
        for dtype in field.dtypes:
            v = np.array([0, 1, 0, 1], dtype=dtype)
            a = v.view(field)
            assert type(a) is field
            assert a.dtype == dtype

    def test_small_integer_dtype(self, field):
        if np.int8 not in field.dtypes:
            v = np.array([0, 1, 0, 1], dtype=np.int8)
            with pytest.raises(TypeError):
                v.view(field)

    def test_valid_dtypes_out_of_range_values(self, field):
        for dtype in field.dtypes:
            if dtype != np.object_ and field.order > np.iinfo(dtype).max:
                # Skip for tests where order > dtype.max, like GF(2^8) for np.uint8 (order=256 > max=255).
                # If we don't skip the test then order will wrap and the ValueError won't be raised.
                continue
            v = np.array([0, 1, 0, field.order], dtype=dtype)
            with pytest.raises(ValueError):
                v.view(field)


def test_internal_view_is_scoped_to_source():

    class NestedView(np.ndarray):
        def view(self, cls):
            with pytest.raises(ValueError):
                np.array([2], dtype=np.uint8).view(cls)
            raise RuntimeError("failed view")

    with pytest.raises(RuntimeError, match="failed view"):
        galois.GF2._view(np.array([0], dtype=np.uint8).view(NestedView))
    with pytest.raises(ValueError):
        np.array([2], dtype=np.uint8).view(galois.GF2)
