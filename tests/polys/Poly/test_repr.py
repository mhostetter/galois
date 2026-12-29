"""
Test Poly repr behavior.
"""

import galois


def test_representation():
    GF = galois.GF2
    poly = galois.Poly([1, 0, 1, 1])
    assert repr(poly) == "Poly('x^3 + x + 1', field=GF(2))"
    with GF.repr("poly"):
        assert repr(poly) == "Poly('x^3 + x + 1', field=GF(2))"
    with GF.repr("power"):
        assert repr(poly) == "Poly('x^3 + x + 1', field=GF(2))"

    GF = galois.GF(7)
    poly = galois.Poly([5, 0, 3, 1], field=GF)
    assert repr(poly) == "Poly('5x^3 + 3x + 1', field=GF(7))"
    with GF.repr("poly"):
        assert repr(poly) == "Poly('(5)x^3 + (3)x + 1', field=GF(7))"
    with GF.repr("power"):
        assert repr(poly) == "Poly('(α^5)x^3 + (α)x + 1', field=GF(7))"

    GF = galois.GF(2**3)
    poly = galois.Poly([2, 0, 3, 1], field=GF)
    assert repr(poly) == "Poly('2x^3 + 3x + 1', field=GF(2^3))"
    with GF.repr("poly"):
        assert repr(poly) == "Poly('(α)x^3 + (α + 1)x + 1', field=GF(2^3))"
    with GF.repr("power"):
        assert repr(poly) == "Poly('(α)x^3 + (α^3)x + 1', field=GF(2^3))"
