"""
A module containing functions for interpolation polynomials over finite fields.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numba
import numpy as np
from numba import int64

from .._domains import Array
from .._domains._function import KernelFunction
from .._helper import export, verify_isinstance
from ._dense import Add
from ._poly import Poly

if TYPE_CHECKING:
    from collections.abc import Callable

    from .._domains._dispatch import ExecutionMode


@export
def lagrange_poly(x: Array, y: Array) -> Poly:
    r"""
    Computes the Lagrange interpolating polynomial $L(x)$ such that $L(x_i) = y_i$.

    Arguments:
        x: An array of $x_i$ values for the coordinates $(x_i, y_i)$. Must be 1-D. Must have no
            duplicate entries.
        y: An array of $y_i$ values for the coordinates $(x_i, y_i)$. Must be 1-D. Must be the same
            size as $x$.

    Returns:
        The Lagrange polynomial $L(x)$.

    Notes:
        The Lagrange interpolating polynomial is defined as

        $$L(x) = \sum_{j=0}^{k-1} y_j \ell_j(x)$$

        $$\ell_j(x) = \prod_{\substack{0 \le m < k \\ m \ne j}} \frac{x - x_m}{x_j - x_m} .$$

        It is the polynomial of minimal degree that satisfies $L(x_i) = y_i$.

    References:
        - https://en.wikipedia.org/wiki/Lagrange_polynomial

    Examples:
        Create random $(x, y)$ pairs in $\mathrm{GF}(3^2)$.

        .. ipython:: python

            GF = galois.GF(3**2)
            x = GF.elements; x
            y = GF.Random(x.size); y

        Find the Lagrange polynomial that interpolates the coordinates.

        .. ipython:: python

            L = galois.lagrange_poly(x, y); L

        Show that the polynomial evaluated at $x$ is $y$.

        .. ipython:: python

            assert np.array_equal(L(x), y)

    Group:
        polys-interpolating
    """
    verify_isinstance(x, Array)
    verify_isinstance(y, Array)

    coeffs = LagrangePoly(type(x))(x, y)
    poly = Poly(coeffs)

    return poly


class LagrangePoly(KernelFunction):
    """
    Finds the roots of the polynomial f(x).
    """

    def __call__(self, x: Array, y: Array) -> Array:
        verify_isinstance(x, Array)
        verify_isinstance(y, Array)
        if not type(x) is type(y):
            raise TypeError(f"Arguments 'x' and 'y' must be over the same Galois field, not {type(x)} and {type(y)}.")
        if not x.ndim == 1:
            raise ValueError(f"Argument 'x' must be 1-D, not have shape {x.shape}.")
        if not y.ndim == 1:
            raise ValueError(f"Argument 'y' must be 1-D, not have shape {y.shape}.")
        if not x.size == y.size:
            raise ValueError(f"Arguments 'x' and 'y' must be the same size, not {x.size} and {y.size}.")
        if not x.size == np.unique(x).size:
            raise ValueError(f"Argument 'x' must have unique entries, not {x}.")
        dtype = x.dtype

        mode = self.domain.ufunc_mode
        if mode != "python-calculate":
            coeffs = self.resolve(mode)(x.astype(np.int64), y.astype(np.int64))
            coeffs = coeffs.astype(dtype)
        else:
            coeffs = self.resolve(mode)(x.view(np.ndarray), y.view(np.ndarray))
        coeffs = self.domain._view(coeffs)

        return coeffs

    _SIGNATURE = numba.types.FunctionType(int64[:](int64[:], int64[:]))

    def _make_implementation(self, mode: ExecutionMode) -> Callable:
        NEGATIVE = self.domain._negative.kernel.call_only(mode)
        SUBTRACT = self.domain._subtract.kernel.call_only(mode)
        MULTIPLY = self.domain._multiply.kernel.call_only(mode)
        RECIPROCAL = self.domain._reciprocal.kernel.call_only(mode)
        POLY_ADD = Add(self.domain).resolve(mode)
        POLY_MULTIPLY = self.domain._convolve.resolve(mode)

        def implementation(x, y):  # pragma: no cover
            dtype = x.dtype
            L = np.array([0], dtype=dtype)  # The Lagrange polynomial L(x) = 0
            k = x.size  # The number of coordinates

            for j in range(k):
                lj = np.array([y[j]], dtype=dtype)
                for m in range(k):
                    if m == j:
                        continue
                    ljm = MULTIPLY(np.array([1, NEGATIVE(x[m])], dtype=dtype), RECIPROCAL(SUBTRACT(x[j], x[m])))
                    lj = POLY_MULTIPLY(lj, ljm)
                L = POLY_ADD(L, lj)

            return L

        return implementation
