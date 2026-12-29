"""
Test Poly is irreducible behavior.
"""

import galois


def test_sparse_binary_polynomial():
    """
    See https://github.com/mhostetter/galois/issues/360.
    """
    f = galois.Poly.Degrees([233, 74, 0])
    assert f.is_irreducible()


def test_large_prime_field():
    """
    See https://github.com/mhostetter/galois/issues/575.
    """
    p = 2**127 - 1
    coeffs = [132937, -281708, 210865, -132177, 154492, -119403, 64244, -21729, 12062, -425, 325, 525, 110, 20, 4, 1, 1]
    GF = galois.GF(p)
    f = galois.Poly(coeffs[::-1], GF)
    assert f.is_irreducible()


def test_vectors(poly_is_irreducible):
    IS, IS_NOT = poly_is_irreducible["IS"], poly_is_irreducible["IS_NOT"]
    for p_is, p_is_not in zip(IS, IS_NOT):
        assert p_is.is_irreducible()
        assert not p_is_not.is_irreducible()
