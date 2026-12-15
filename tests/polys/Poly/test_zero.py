"""
Test Poly zero behavior.
"""

import numpy as np
import pytest

import galois

from ._helpers import FIELDS


def test_exceptions():
    with pytest.raises(TypeError):
        galois.Poly(0, field=type(galois.Array))


@pytest.mark.parametrize("field", FIELDS)
def test_construction(field):
    p = galois.Poly(0, field=field)
    assert isinstance(p, galois.Poly)
    assert p.field is field
    assert p.degree == 0
    assert np.array_equal(p.nonzero_degrees, [])
    assert np.array_equal(p.nonzero_coeffs, [])
    assert np.array_equal(p.degrees, [0])
    assert np.array_equal(p.coeffs, [0])
    assert int(p) == 0
    assert str(p) == "0"
