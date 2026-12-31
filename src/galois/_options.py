"""
A module to get or set package-wide options.
"""

from __future__ import annotations

import contextlib
from collections.abc import Generator
from typing import Any

from typing_extensions import Literal

from ._helper import export, verify_isinstance

# The default print options for the package
PRINTOPTIONS = {}


@export
def set_printoptions(coeffs: Literal["desc", "asc"] = "desc", latex: bool = False) -> None:
    """
    Modifies the print options for the package. This function is the :mod:`galois` equivalent of
    :func:`numpy.set_printoptions`.

    Arguments:
        coeffs: The order in which to print the coefficients, either in descending degrees (default) or ascending
            degrees.
        latex: Display :class:`~galois.FieldArray` and :class:`~galois.Poly` instances as LaTeX in Jupyter
            notebooks. The default is `False`, which displays them as text.

    See Also:
        get_printoptions, printoptions

    Examples:
        By default, polynomials are displayed with descending degrees.

        .. ipython:: python

            GF = galois.GF(3**5, repr="poly")
            a = GF([109, 83]); a
            f = galois.Poly([3, 0, 5, 2], field=galois.GF(7)); f

        Modify the print options to display polynomials with ascending degrees.

        .. ipython:: python

            galois.set_printoptions(coeffs="asc")
            a
            f
            @suppress
            GF.repr()
            @suppress
            galois.set_printoptions()

        Enable LaTeX display of arrays in Jupyter notebooks. Elements use the current element representation.

        .. ipython:: python

            x = GF([[109, 83], [1, 0]])
            galois.set_printoptions(latex=True)
            print(x._repr_latex_())
            with GF.repr("poly"):
                print(x._repr_latex_())
            @suppress
            galois.set_printoptions()

    Group:
        config
    """
    if not coeffs in ["desc", "asc"]:
        raise ValueError(f"Argument 'coeffs' must be in ['desc', 'asc'], not {coeffs}.")
    verify_isinstance(latex, bool)

    PRINTOPTIONS["coeffs"] = coeffs
    PRINTOPTIONS["latex"] = latex


# Update the global print options with the default values
set_printoptions()


@export
def get_printoptions() -> dict[str, Any]:
    """
    Returns the current print options for the package. This function is the :mod:`galois` equivalent of
    :func:`numpy.get_printoptions`.

    Returns:
        A dictionary of current print options.

    See Also:
        set_printoptions, printoptions

    Examples:
        .. ipython:: python

            galois.get_printoptions()

        .. ipython:: python

            galois.set_printoptions(coeffs="asc")
            galois.get_printoptions()
            @suppress
            galois.set_printoptions()

    Group:
        config
    """
    return PRINTOPTIONS.copy()


@export
@contextlib.contextmanager
def printoptions(**kwargs) -> Generator[None, None, None]:
    """
    A context manager to temporarily modify the print options for the package. This function is the :mod:`galois`
    equivalent of :func:`numpy.printoptions`.

    See :func:`~galois.set_printoptions` for the full list of available options.

    Returns:
        A context manager for use in a `with` statement. The print options are only modified inside the `with` block.

    See Also:
        set_printoptions, get_printoptions

    Examples:
        By default, polynomials are displayed with descending degrees.

        .. ipython:: python

            GF = galois.GF(3**5, repr="poly")
            a = GF([109, 83])
            f = galois.Poly([3, 0, 5, 2], field=galois.GF(7))

        Modify the print options only inside the context manager.

        .. ipython:: python

            print(a); print(f)
            with galois.printoptions(coeffs="asc"):
                print(a); print(f)
            print(a); print(f)
            @suppress
            GF.repr()

    Group:
        config
    """
    options = get_printoptions()
    set_printoptions(**kwargs)
    try:
        yield
    finally:
        set_printoptions(**options)
