"""
Test Poly random behavior.
"""

import numpy as np
import pytest

import galois

from ._helpers import FIELDS


def test_exceptions():
    with pytest.raises(TypeError):
        galois.Poly.Random(2.0)
    with pytest.raises(TypeError):
        galois.Poly.Random(2, field=type(galois.Array))
    with pytest.raises(TypeError):
        galois.Poly.Random(2, seed=3.14)

    with pytest.raises(ValueError):
        galois.Poly.Random(-1)
    with pytest.raises(ValueError):
        galois.Poly.Random(2, seed=-1)


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("seed", [None, 42, np.int64(1337), np.ulonglong(27182818284), np.random.default_rng(123456)])
def test_construction(field, seed):
    p = galois.Poly.Random(2, field=field, seed=seed)
    assert isinstance(p, galois.Poly)
    assert p.field is field
    assert p.degree == 2
