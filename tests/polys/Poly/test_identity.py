"""
Test Poly identity behavior.
"""

import numpy as np
import pytest

import galois

from ._helpers import FIELDS


def test_exceptions():
    with pytest.raises(TypeError):
        galois.Poly.Identity(field=type(galois.Array))


@pytest.mark.parametrize("field", FIELDS)
def test_construction(field):
    p = galois.Poly.Identity(field)
    assert isinstance(p, galois.Poly)
    assert p.field is field
    assert p.degree == 1
    assert np.array_equal(p.nonzero_degrees, [1])
    assert np.array_equal(p.nonzero_coeffs, [1])
    assert np.array_equal(p.degrees, [1, 0])
    assert np.array_equal(p.coeffs, [1, 0])
    assert int(p) == field.order
    assert str(p) == "x"
