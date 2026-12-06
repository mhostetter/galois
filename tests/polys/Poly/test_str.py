"""
Test Poly str behavior.
"""

import galois


def test_representation():
    GF = galois.GF2
    poly = galois.Poly([1, 0, 1, 1])
    assert str(poly) == "x^3 + x + 1"
    with GF.repr("poly"):
        assert str(poly) == "x^3 + x + 1"
    with GF.repr("power"):
        assert str(poly) == "x^3 + x + 1"

    GF = galois.GF(7)
    poly = galois.Poly([5, 0, 3, 1], field=GF)
    assert str(poly) == "5x^3 + 3x + 1"
    with GF.repr("poly"):
        assert str(poly) == "(5)x^3 + (3)x + 1"
    with GF.repr("power"):
        assert str(poly) == "(α^5)x^3 + (α)x + 1"

    GF = galois.GF(2**3)
    poly = galois.Poly([2, 0, 3, 5], field=GF)
    assert str(poly) == "2x^3 + 3x + 5"
    with GF.repr("poly"):
        assert str(poly) == "(α)x^3 + (α + 1)x + (α^2 + 1)"
    with GF.repr("power"):
        assert str(poly) == "(α)x^3 + (α^3)x + α^6"
