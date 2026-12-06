"""
Test galois.lcm().
"""

import pytest

import galois


def test_exceptions():
    with pytest.raises(ValueError):
        a = galois.Poly.Random(5)
        b = galois.Poly.Random(4, field=galois.GF(3))
        c = galois.Poly.Random(3)
        galois.lcm(a, b, c)


def test_vectors(poly_lcm):
    GF, X, Z = poly_lcm["GF"], poly_lcm["X"], poly_lcm["Z"]
    for x, z_truth in zip(X, Z):
        z = galois.lcm(*x)
        assert z == z_truth
        assert isinstance(z, galois.Poly)
        assert z.field is GF


def test_zero():
    GF = galois.GF(7)
    zero = galois.Poly([0], field=GF)
    f = galois.Poly([3, 1], field=GF)
    for args in [(zero, f), (f, zero), (zero, zero), (f, zero, f**2)]:
        z = galois.lcm(*args)
        assert z == zero
        assert isinstance(z, galois.Poly)
        assert z.field is GF

    with pytest.raises(ValueError):
        galois.lcm(zero, galois.Poly([1, 1], field=galois.GF(3)))
        assert type(z.coeffs) is GF
