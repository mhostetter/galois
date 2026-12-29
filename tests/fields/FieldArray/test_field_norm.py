"""
Test FieldArray field_norm().
"""

import random

import numpy as np

import galois


def test_vectors(field_norm):
    GF, X, Z = field_norm["GF"], field_norm["X"], field_norm["Z"]
    dtype = random.choice(GF.dtypes)
    x = X.astype(dtype)
    z = x.field_norm()
    assert np.array_equal(z, Z)
    assert type(z) is GF.prime_subfield


def test_binary_extension_norm():
    for GF in (galois.GF(2**8), galois.GF(2**100)):
        x = GF([[0, 1], [2, 3]], dtype=GF.dtypes[-1])
        norm = x.field_norm()
        assert type(norm) is galois.GF2
        assert norm.dtype == x.dtype
        assert np.array_equal(norm, [[0, 1], [1, 1]])
        assert x[0, 0].field_norm() == 0
        assert x[1, 0].field_norm() == 1
