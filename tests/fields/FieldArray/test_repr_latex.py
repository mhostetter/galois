"""
Test FieldArray LaTeX representation.
"""

import galois
from galois._fields import _array as _array_module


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


def _set_threshold(threshold):
    """Temporarily set LATEX_TRUNCATION_THRESHOLD and return the original value."""
    original = _array_module.LATEX_TRUNCATION_THRESHOLD
    _array_module.LATEX_TRUNCATION_THRESHOLD = threshold
    return original


def test_large_1d_truncation():
    """Large 1-D arrays are truncated with \\cdots."""
    GF = galois.GF(11)
    x = GF([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

    original = _set_threshold(5)
    try:
        with galois.printoptions(latex=True):
            assert x._repr_latex_() == (r"$\begin{bmatrix} 0 & 1 & 2 & \cdots & 8 & 9 & 10 \end{bmatrix}$")
    finally:
        _array_module.LATEX_TRUNCATION_THRESHOLD = original


def test_large_2d_row_truncation():
    """Large 2-D arrays are truncated with \\vdots when rows exceed threshold."""
    GF = galois.GF(11)
    x = GF.Zeros((10, 3))

    original = _set_threshold(5)
    try:
        with galois.printoptions(latex=True):
            assert x._repr_latex_() == (
                r"$\begin{bmatrix} 0 & 0 & 0 \\ 0 & 0 & 0 \\ 0 & 0 & 0 \\ \vdots & \vdots & \vdots \\ 0 & 0 & 0 \\ 0 & 0 & 0 \\ 0 & 0 & 0 \end{bmatrix}$"
            )
    finally:
        _array_module.LATEX_TRUNCATION_THRESHOLD = original


def test_large_2d_column_truncation():
    """Large 2-D arrays are truncated with \\cdots when columns exceed threshold."""
    GF = galois.GF(11)
    x = GF.Zeros((3, 10))

    original = _set_threshold(5)
    try:
        with galois.printoptions(latex=True):
            assert x._repr_latex_() == (
                r"$\begin{bmatrix} 0 & 0 & 0 & \cdots & 0 & 0 & 0 \\ "
                r"0 & 0 & 0 & \cdots & 0 & 0 & 0 \\ "
                r"0 & 0 & 0 & \cdots & 0 & 0 & 0 \end{bmatrix}$"
            )
    finally:
        _array_module.LATEX_TRUNCATION_THRESHOLD = original


def test_large_2d_simultaneous_truncation():
    """Simultaneous row and column truncation uses \\ddots at the intersection."""
    GF = galois.GF(11)
    x = GF.Zeros((10, 10))

    original = _set_threshold(5)
    try:
        with galois.printoptions(latex=True):
            assert x._repr_latex_() == (
                r"$\begin{bmatrix} 0 & 0 & 0 & \cdots & 0 & 0 & 0 \\ "
                r"0 & 0 & 0 & \cdots & 0 & 0 & 0 \\ "
                r"0 & 0 & 0 & \cdots & 0 & 0 & 0 \\ "
                r"\vdots & \vdots & \vdots & \ddots & \vdots & \vdots & \vdots \\ "
                r"0 & 0 & 0 & \cdots & 0 & 0 & 0 \\ "
                r"0 & 0 & 0 & \cdots & 0 & 0 & 0 \\ "
                r"0 & 0 & 0 & \cdots & 0 & 0 & 0 \end{bmatrix}$"
            )
    finally:
        _array_module.LATEX_TRUNCATION_THRESHOLD = original


def test_at_threshold_no_truncation():
    """Arrays at exactly the threshold size are not truncated."""
    GF = galois.GF(7)
    x = GF([0, 1, 2, 3, 4])  # size == 5 == threshold

    original = _set_threshold(5)
    try:
        with galois.printoptions(latex=True):
            assert x._repr_latex_() == (r"$\begin{bmatrix} 0 & 1 & 2 & 3 & 4 \end{bmatrix}$")
    finally:
        _array_module.LATEX_TRUNCATION_THRESHOLD = original


def test_above_threshold_small_dims_no_truncation():
    """Arrays above threshold element count but small dimensions are not truncated."""
    GF = galois.GF(7)
    x = GF([0, 1, 2, 3, 4, 5])  # size == 6 > threshold == 5

    original = _set_threshold(5)
    try:
        with galois.printoptions(latex=True):
            # size=6 > threshold=5, ncols=6 > 2*3+1=7? No (6 <= 7), so no truncation
            assert x._repr_latex_() == (r"$\begin{bmatrix} 0 & 1 & 2 & 3 & 4 & 5 \end{bmatrix}$")
    finally:
        _array_module.LATEX_TRUNCATION_THRESHOLD = original


def test_power_mode_emits_alpha():
    """Prime field GF(7) power mode emits \\alpha for non-trivial elements."""
    GF = galois.GF(7)

    with galois.printoptions(latex=True):
        with GF.repr("power"):
            # In GF(7) with primitive element 3: 3^5 mod 7 = 5, so element 5 is \alpha^5
            assert GF(5)._repr_latex_() == r"$\alpha^{5}$"
            # Element 1 is always \alpha^0 = 1
            assert GF(1)._repr_latex_() == "$1$"
