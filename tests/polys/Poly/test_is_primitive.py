"""
Test Poly is primitive behavior.
"""


def test_vectors(poly_is_primitive):
    IS, IS_NOT = poly_is_primitive["IS"], poly_is_primitive["IS_NOT"]
    for p_is, p_is_not in zip(IS, IS_NOT):
        assert p_is.is_primitive()
        assert not p_is_not.is_primitive()
