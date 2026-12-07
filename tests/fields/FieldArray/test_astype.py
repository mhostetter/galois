"""
Test FieldArray astype().
"""

import pytest

from ..conftest import DTYPES


class TestAsType:
    """
    Tests for converting array dtypes.
    """

    def test_valid_dtypes(self, field):
        a = field.Random(10)
        for dtype in field.dtypes:
            b = a.astype(dtype)
            assert type(b) is field
            assert b.dtype == dtype

    def test_invalid_dtypes(self, field):
        a = field.Random(10)
        for dtype in [d for d in DTYPES if d not in field.dtypes]:
            with pytest.raises(TypeError):
                a.astype(dtype)
