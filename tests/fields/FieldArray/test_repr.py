"""
Test FieldArray representation and representation modes.
"""

import numpy as np
import pytest

import galois


def test_exceptions():
    GF = galois.GF(2**3)
    with pytest.raises(ValueError):
        GF.repr("invalid-display-type")


def test_representation():
    GF = galois.GF(2**3)

    assert repr(GF(1)) == "GF(1, order=2^3)"
    assert repr(GF(0)) == "GF(0, order=2^3)"
    assert repr(GF(5)) == "GF(5, order=2^3)"
    assert repr(GF(2)) == "GF(2, order=2^3)"
    assert repr(GF([1, 0, 5, 2])) == "GF([1, 0, 5, 2], order=2^3)"

    GF.repr("poly")
    assert repr(GF(1)) == "GF(1, order=2^3)"
    assert repr(GF(0)) == "GF(0, order=2^3)"
    assert repr(GF(5)) == "GF(α^2 + 1, order=2^3)"
    assert repr(GF(2)) == "GF(α, order=2^3)"
    assert repr(GF([1, 0, 5, 2])) == "GF([      1,       0, α^2 + 1,       α], order=2^3)"

    GF.repr("power")
    assert repr(GF(1)) == "GF(1, order=2^3)"
    assert repr(GF(0)) == "GF(0, order=2^3)"
    assert repr(GF(5)) == "GF(α^6, order=2^3)"
    assert repr(GF(2)) == "GF(α, order=2^3)"
    assert repr(GF([1, 0, 5, 2])) == "GF([  1,   0, α^6,   α], order=2^3)"

    GF.repr()
    assert repr(GF(1)) == "GF(1, order=2^3)"
    assert repr(GF(0)) == "GF(0, order=2^3)"
    assert repr(GF(5)) == "GF(5, order=2^3)"
    assert repr(GF(2)) == "GF(2, order=2^3)"
    assert repr(GF([1, 0, 5, 2])) == "GF([1, 0, 5, 2], order=2^3)"


def test_context_manager():
    GF = galois.GF(2**3)
    a = GF([1, 0, 5, 2])

    assert repr(a) == "GF([1, 0, 5, 2], order=2^3)"
    assert str(a) == "[1 0 5 2]"

    with GF.repr("poly"):
        assert repr(a) == "GF([      1,       0, α^2 + 1,       α], order=2^3)"
        assert str(a) == "[      1       0 α^2 + 1       α]"

    with GF.repr("power"):
        assert repr(a) == "GF([  1,   0, α^6,   α], order=2^3)"
        assert str(a) == "[  1   0 α^6   α]"

    assert repr(a) == "GF([1, 0, 5, 2], order=2^3)"
    assert str(a) == "[1 0 5 2]"


def test_repr_latex_prime_field():
    GF = galois.GF(7)

    # 0-D scalar
    assert GF(5)._repr_latex_() == "$5$"
    assert GF(0)._repr_latex_() == "$0$"

    # 1-D array
    x = GF([1, 2, 3])
    assert x._repr_latex_() == "$\\begin{bmatrix}1 & 2 & 3\\end{bmatrix}$"

    # 2-D array
    x = GF([[1, 2], [3, 4]])
    assert x._repr_latex_() == "$\\begin{bmatrix}1 & 2 \\\\ 3 & 4\\end{bmatrix}$"


def test_repr_latex_extension_field_int():
    GF = galois.GF(2**3)

    # 0-D scalar
    assert GF(5)._repr_latex_() == "$5$"

    # 1-D array
    x = GF([1, 0, 5, 2])
    assert x._repr_latex_() == "$\\begin{bmatrix}1 & 0 & 5 & 2\\end{bmatrix}$"

    # 2-D array
    x = GF([[1, 0], [5, 2]])
    assert x._repr_latex_() == "$\\begin{bmatrix}1 & 0 \\\\ 5 & 2\\end{bmatrix}$"


def test_repr_latex_extension_field_poly():
    GF = galois.GF(2**3)

    with GF.repr("poly"):
        # 0-D scalar
        assert GF(0)._repr_latex_() == "$0$"
        assert GF(1)._repr_latex_() == "$1$"
        assert GF(5)._repr_latex_() == "$\\alpha^2 + 1$"
        assert GF(2)._repr_latex_() == "$\\alpha$"

        # 1-D array
        x = GF([1, 0, 5, 2])
        assert x._repr_latex_() == "$\\begin{bmatrix}1 & 0 & \\alpha^2 + 1 & \\alpha\\end{bmatrix}$"

        # 2-D array
        x = GF([[1, 0], [5, 2]])
        assert x._repr_latex_() == "$\\begin{bmatrix}1 & 0 \\\\ \\alpha^2 + 1 & \\alpha\\end{bmatrix}$"


def test_repr_latex_extension_field_power():
    GF = galois.GF(2**3)

    with GF.repr("power"):
        # 0-D scalar
        assert GF(0)._repr_latex_() == "$0$"
        assert GF(1)._repr_latex_() == "$1$"
        assert GF(5)._repr_latex_() == "$\\alpha^{6}$"
        assert GF(2)._repr_latex_() == "$\\alpha$"

        # 1-D array
        x = GF([1, 0, 5, 2])
        assert x._repr_latex_() == "$\\begin{bmatrix}1 & 0 & \\alpha^{6} & \\alpha\\end{bmatrix}$"

        # 2-D array
        x = GF([[1, 0], [5, 2]])
        assert x._repr_latex_() == "$\\begin{bmatrix}1 & 0 \\\\ \\alpha^{6} & \\alpha\\end{bmatrix}$"


def test_repr_latex_empty():
    GF = galois.GF(7)

    # Empty 1-D
    assert GF([])._repr_latex_() == "$\\begin{bmatrix}\\end{bmatrix}$"

    # Empty 2-D
    assert GF(np.zeros((0, 3), dtype=np.int64))._repr_latex_() == "$\\begin{bmatrix}\\end{bmatrix}$"
    assert GF(np.zeros((3, 0), dtype=np.int64))._repr_latex_() == "$\\begin{bmatrix} \\\\  \\\\ \\end{bmatrix}$"


def test_repr_latex_truncation_1d():
    GF = galois.GF(7)

    # 13 elements -> truncate (limit is 12)
    x = GF([i % 7 for i in range(13)])
    latex = x._repr_latex_()
    assert "\\cdots" in latex
    assert "$\\begin{bmatrix}0 & 1 & 2 & 3 & \\cdots & 2 & 3 & 4 & 5\\end{bmatrix}$" == latex


def test_repr_latex_truncation_2d():
    GF = galois.GF(7)

    # 13x13 -> truncate rows and columns (limit is 12)
    x = GF(np.arange(169, dtype=np.int64).reshape(13, 13) % 7)
    latex = x._repr_latex_()
    assert "\\vdots" in latex
    assert "\\cdots" in latex

    # Every row must have the same number of cells
    body = latex.split("\\begin{bmatrix}")[1].split("\\end{bmatrix}")[0]
    rows = body.split("\\\\")
    cell_counts = [len(r.split("&")) for r in rows]
    assert all(c == cell_counts[0] for c in cell_counts), f"Unequal cell counts: {cell_counts}"


def test_repr_latex_truncation_2d_both_axes():
    GF = galois.GF(7)

    # 13 rows and 13 cols -> truncate both axes
    x = GF(np.arange(169, dtype=np.int64).reshape(13, 13) % 7)
    latex = x._repr_latex_()

    # Must contain \\vdots (row truncation), \\cdots (col truncation), and \\ddots (intersection)
    assert "\\vdots" in latex
    assert "\\cdots" in latex
    assert "\\ddots" in latex


def test_repr_latex_large_1d_truncated():
    GF = galois.GF(7)

    # 500 elements -> truncated (no total cap; truncation bounds output size)
    x = GF([1] * 500)
    latex = x._repr_latex_()
    assert latex is not None
    assert "\\cdots" in latex
    assert latex.startswith("$\\begin{bmatrix}1 & 1 & 1 & 1 & \\cdots")


def test_repr_latex_prime_field_power():
    GF = galois.GF(7)

    with GF.repr("power"):
        # 0-D scalar
        assert GF(0)._repr_latex_() == "$0$"
        assert GF(1)._repr_latex_() == "$1$"
        assert GF(2)._repr_latex_() == "$\\alpha^{2}$"
        assert GF(3)._repr_latex_() == "$\\alpha$"

        # 1-D array
        x = GF([1, 2, 3, 4, 5])
        assert (
            x._repr_latex_() == "$\\begin{bmatrix}1 & \\alpha^{2} & \\alpha & \\alpha^{4} & \\alpha^{5}\\end{bmatrix}$"
        )
