"""
Test Poly len behavior.
"""

import galois


def test_coefficient_count():
    GF = galois.GF(7)
    coeffs = [1, 0, 0, 0, 0]
    p = galois.Poly(coeffs, field=GF)
    assert p._type == "dense"
    assert len(p) == 5
    p = galois.Poly(coeffs[::-1], field=GF)
    assert p._type == "dense"
    assert len(p) == 1
    p = galois.Poly([0, 0, 0], field=GF)
    assert p._type == "dense"
    assert len(p) == 1

    coeffs = [1, 0, 0, 0, 0]
    p = galois.Poly(coeffs)
    assert p._type == "binary"
    assert len(p) == 5
    p = galois.Poly(coeffs[::-1])
    assert p._type == "binary"
    assert len(p) == 1
    p = galois.Poly([0, 0, 0])
    assert p._type == "binary"
    assert len(p) == 1

    p = galois.Poly.Str("x^2000 + 1", field=GF)
    assert p._type == "sparse"
    assert len(p) == 2001
