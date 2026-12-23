"""
Test FieldArray LaTeX representation.
"""

import galois


def test_disabled_by_default():
    GF = galois.GF(2**3)
    assert GF(5)._repr_latex_() is None
    assert GF([[1, 0], [5, 2]])._repr_latex_() is None


def test_element_reprs():
    GF = galois.GF(2**3)
    x = GF([[1, 0], [5, 2]])

    with galois.printoptions(latex=True):
        assert GF(5)._repr_latex_() == "$5$"
        assert GF([1, 0, 5, 2])._repr_latex_() == r"$\begin{bmatrix} 1 & 0 & 5 & 2 \end{bmatrix}$"
        assert x._repr_latex_() == r"$\begin{bmatrix} 1 & 0 \\ 5 & 2 \end{bmatrix}$"

        with GF.repr("poly"):
            assert GF(5)._repr_latex_() == r"$\alpha^{2} + 1$"
            assert x._repr_latex_() == r"$\begin{bmatrix} 1 & 0 \\ \alpha^{2} + 1 & \alpha \end{bmatrix}$"

        with GF.repr("power"):
            assert GF(5)._repr_latex_() == r"$\alpha^{6}$"
            assert x._repr_latex_() == r"$\begin{bmatrix} 1 & 0 \\ \alpha^{6} & \alpha \end{bmatrix}$"


def test_large_field():
    GF = galois.GF(2**100)

    with galois.printoptions(latex=True):
        assert GF([0, 2**99])._repr_latex_() == rf"$\begin{{bmatrix}} 0 & {2**99} \end{{bmatrix}}$"

        with GF.repr("poly"):
            assert GF(2**99 + 3)._repr_latex_() == r"$\alpha^{99} + \alpha + 1$"


def test_text_fallback():
    GF = galois.GF(7)

    with galois.printoptions(latex=True):
        assert GF.Zeros((2, 2, 2))._repr_latex_() is None
        assert GF.Zeros(0)._repr_latex_() is None
