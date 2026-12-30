"""
A module that defines the GF(2) array class.
"""

from __future__ import annotations

import functools

from .._helper import export
from ._array import FieldArray


def _inplace_operator(name: str):
    """
    Allow `x[i] += y` for a bit-packed array `x`. Python evaluates it as `z = x[i]; z += y; x[i] = z`, where `z` is
    read-only. Only the operator may modify `z`, since Python then assigns it to `x[i]`.
    """
    operator = getattr(FieldArray, name)

    @functools.wraps(operator)
    def method(self, other):
        if not self._is_unpacked_copy:
            return operator(self, other)
        self.setflags(write=True)
        try:
            return operator(self, other)
        finally:
            self.setflags(write=False)

    return method


# NOTE: There is a "verbatim" block in the docstring because we were not able to monkey-patch GF2 like the
# other classes in docs/conf.py. So, technically, at doc-build-time issubclass(galois.GF2, galois.FieldArray) == False
# because galois.FieldArray is monkey-patched and GF2 is not. This all stems from an inability of Sphinx to
# document class properties... :(


@export
class GF2(
    FieldArray,
    characteristic=2,
    degree=1,
    order=2,
    irreducible_poly_int=3,
    is_primitive_poly=True,
    primitive_element=1,
):
    r"""
    A :class:`~galois.FieldArray` subclass over $\mathrm{GF}(2)$.

    .. info::

        This class is a pre-generated :class:`~galois.FieldArray` subclass generated with `galois.GF(2)` and is
        included in the API for convenience.

    Examples:
        This class is equivalent, and in fact identical, to the :class:`~galois.FieldArray` subclass returned from the
        class factory :func:`~galois.GF`.

        .. ipython::

            In [2]: galois.GF2 is galois.GF(2)

            @verbatim
            In [3]: issubclass(galois.GF2, galois.FieldArray)
            Out[3]: True

            In [4]: print(galois.GF2.properties)

        Create a :class:`~galois.FieldArray` instance using :class:`~galois.GF2`'s constructor.

        .. ipython:: python

            x = galois.GF2([1, 0, 1, 1]); x
            isinstance(x, galois.GF2)

    Group:
        galois-fields
    """

    # Whether this (unpacked) array was created by indexing a bit-packed array, e.g. `z = x[i]`. Such an array is a copy,
    # not a view, so it is made read-only to prevent writes that would never reach `x`. The in-place operators use this
    # flag to still allow `x[i] += y`, without allowing `+=` on arrays that are read-only for any other reason.
    _is_unpacked_copy = False

    # Allow `x[i] += y` for a bit-packed array `x`
    __iadd__ = _inplace_operator("__iadd__")
    __iand__ = _inplace_operator("__iand__")
    __ifloordiv__ = _inplace_operator("__ifloordiv__")
    __ilshift__ = _inplace_operator("__ilshift__")
    __imod__ = _inplace_operator("__imod__")
    __imul__ = _inplace_operator("__imul__")
    __ior__ = _inplace_operator("__ior__")
    __ipow__ = _inplace_operator("__ipow__")
    __irshift__ = _inplace_operator("__irshift__")
    __isub__ = _inplace_operator("__isub__")
    __itruediv__ = _inplace_operator("__itruediv__")
    __ixor__ = _inplace_operator("__ixor__")
    if hasattr(FieldArray, "__imatmul__"):  # NumPy 1.24 does not support in-place matmul
        __imatmul__ = _inplace_operator("__imatmul__")


GF2.compile("auto")
