"""
Test Poly equal behavior.
"""

import galois


def test_equal_with_poly_like():
    GF = galois.GF(7)
    f = galois.Poly([3, 0, 2, 5], field=GF)
    assert f == galois.Poly([3, 0, 2, 5], field=GF)
    assert f != galois.Poly([3, 0, 2, 5], field=galois.GF(11))
    assert f == GF([3, 0, 2, 5])
    assert f != galois.GF(11)([3, 0, 2, 5])
    assert f == [3, 0, 2, 5]
    assert f == "3x^3 + 2x + 5"
    assert f == "3x**3+2x+5"
    assert f == 1048


def test_matching_coefficients(field):
    c = field.Random(6)
    c[0] = field.Random(low=1)  # Ensure leading coefficient is non-zero
    p1 = galois.Poly(c)
    p2 = galois.Poly(c.tolist(), field=field)
    assert p1 == p2
    assert p2 == p1


def test_different_fields(field):
    # NOTE: GF(11) is not included in the `field` pytest fixture
    c = field.Ones(6)
    p1 = galois.Poly(c)
    p2 = galois.Poly(c.tolist(), field=galois.GF(11))
    assert p1 != p2
    assert p2 != p1
