"""
Test Poly LaTeX representation.
"""

import galois


def test_disabled_by_default():
    assert galois.Poly([1, 0, 1])._repr_latex_() is None


def test_terms():
    with galois.printoptions(latex=True):
        assert galois.Poly([0])._repr_latex_() == "$0$"
        assert galois.Poly([1, 0, 1])._repr_latex_() == "$x^{2} + 1$"
        assert galois.Poly([2, 1, 3], field=galois.GF(5))._repr_latex_() == "$2x^{2} + x + 3$"


def test_sparse_ascending():
    f = galois.Poly.Degrees([10**6, 0])
    with galois.printoptions(latex=True, coeffs="asc"):
        assert f._repr_latex_() == "$1 + x^{1000000}$"


def test_element_reprs():
    GF = galois.GF(2**3)
    f = galois.Poly([5, 1], field=GF)
    with galois.printoptions(latex=True):
        with GF.repr("poly"):
            assert f._repr_latex_() == r"$(\alpha^{2} + 1)x + 1$"
        with GF.repr("power"):
            assert f._repr_latex_() == r"$(\alpha^{6})x + 1$"
