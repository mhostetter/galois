"""
Test FieldArray multiplicative_order().
"""

import random

import numpy as np
import pytest

import galois


def test_exceptions(field):
    with pytest.raises(ArithmeticError):
        field(0).multiplicative_order()
    with pytest.raises(ArithmeticError):
        field.Range(0, 2).multiplicative_order()


def test_vectors(field_multiplicative_order):
    GF, X, Z = field_multiplicative_order["GF"], field_multiplicative_order["X"], field_multiplicative_order["Z"]
    if GF.dtypes[-1] == np.object_:
        # FIXME: Skipping large fields because they're too slow
        return

    dtype = random.choice(GF.dtypes)
    x = X.astype(dtype)
    z = x.multiplicative_order()
    assert np.array_equal(z, Z)
    assert type(z) is np.ndarray


def test_identity_over_large_prime_field():
    """
    https://github.com/mhostetter/galois/issues/532
    """
    GF = galois.GF(2**64 - 59)
    assert GF(1).multiplicative_order() == 1
