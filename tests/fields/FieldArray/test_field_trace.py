"""
Test FieldArray field_trace().
"""

import random

import numpy as np


def test_vectors(field_trace):
    GF, X, Z = field_trace["GF"], field_trace["X"], field_trace["Z"]
    dtype = random.choice(GF.dtypes)
    x = X.astype(dtype)
    z = x.field_trace()
    assert np.array_equal(z, Z)
    assert type(z) is GF.prime_subfield
