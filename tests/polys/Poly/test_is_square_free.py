"""
Test Poly is square free behavior.
"""


def test_vectors(poly_is_square_free):
    X, Z = poly_is_square_free["X"], poly_is_square_free["Z"]
    for x, z in zip(X, Z):
        assert x.is_square_free() == z
