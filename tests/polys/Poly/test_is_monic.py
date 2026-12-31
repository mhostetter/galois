"""
Test Poly is monic behavior.
"""

import galois


def test_vectors(poly_is_monic):
    X, Z = poly_is_monic["X"], poly_is_monic["Z"]
    for x, z in zip(X, Z):
        assert x.is_monic == z


def test_zero(field):
    assert galois.Poly(0, field=field).is_monic is False
    assert galois.Poly([0, 0], field=field).is_monic is False
