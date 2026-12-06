"""
Test Poly reverse behavior.
"""

import galois


def test_vectors(poly_reverse):
    GF, X, Z = poly_reverse["GF"], poly_reverse["X"], poly_reverse["Z"]
    for x, z_truth in zip(X, Z):
        z = x.reverse()

        assert z == z_truth
        assert isinstance(z, galois.Poly)
        assert z.field is GF
        assert type(z.coeffs) is GF


def test_fixed_values():
    GF = galois.GF(3)
    p1 = galois.Poly([2, 0, 1, 2], field=GF)
    p2 = galois.Poly([2, 1, 0, 2], field=GF)
    assert p1._type == p2._type == "dense"
    assert p1.reverse() == p2

    p1 = galois.Poly([1, 0, 1, 1])
    p2 = galois.Poly([1, 1, 0, 1])
    assert p1._type == p2._type == "binary"
    assert p1.reverse() == p2

    GF = galois.GF(3)
    p1 = galois.Poly.Degrees([3000, 1, 0], [1, 2, 1], field=GF)
    p2 = galois.Poly.Degrees([3000, 2999, 0], [1, 2, 1], field=GF)
    assert p1._type == p2._type == "sparse"
    assert p1.reverse() == p2
