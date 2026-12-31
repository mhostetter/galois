"""
Resolve coefficient fields on demand because field initialization itself constructs polynomials.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .._fields._array import FieldArray


def default_field() -> type[FieldArray]:
    """Return GF2 without invoking the field factory or changing its configuration."""
    from .._fields._gf2 import GF2  # noqa: PLC0415

    return GF2


def get_field(order: int) -> type[FieldArray]:
    """Construct the coefficient field for a polynomial lookup or search."""
    from .._fields._factory import GF  # noqa: PLC0415

    return GF(order)
