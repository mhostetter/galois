"""
Test FieldArray field_norm().
"""

import random

import numpy as np


def test_vectors(field_norm):
    GF, X, Z = field_norm["GF"], field_norm["X"], field_norm["Z"]
    dtype = random.choice(GF.dtypes)
    x = X.astype(dtype)
    z = x.field_norm()
    assert np.array_equal(z, Z)
    assert type(z) is GF.prime_subfield
