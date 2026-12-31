"""
Compute exact integer products of canonical residues in [0, modulus), then reduce
the results into the original domain. The modulus need not be prime.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ._array import Array


def result_dtype(a: Array, b: Array) -> np.dtype:
    if np.object_ in (a.dtype, b.dtype):
        return np.dtype(object)
    return a.dtype if np.iinfo(a.dtype).max < np.iinfo(b.dtype).max else b.dtype


def product(a: Array, b: Array, function: Callable, modulus: int, n_sum: int | None = None) -> Array:
    domain = type(a)
    return_dtype = result_dtype(a, b)
    a = a.view(np.ndarray)
    b = b.view(np.ndarray)

    # Every partial sum is nonnegative and bounded by the sum of the largest possible products.
    # Use Python integers for the bound itself. BLAS can operate exactly up to the last consecutive
    # integer representable by each float type. Beyond that use int64 or Python integers.
    modulus = int(modulus)
    if n_sum is None:
        n_sum = 1 if len(a.shape) == 0 else max(a.shape)
    max_value = int(n_sum) * (modulus - 1) ** 2
    if max_value <= 2 ** (np.finfo(np.float32).nmant + 1):
        dtype = np.float32
    elif max_value <= 2 ** (np.finfo(np.float64).nmant + 1):
        dtype = np.float64
    elif max_value <= np.iinfo(np.int64).max:
        dtype = np.int64
    else:
        dtype = np.object_
    a = a.astype(dtype)
    b = b.astype(dtype)

    c = function(a, b)
    if dtype in (np.float32, np.float64):
        # Integer reduction is faster, and both exact floating-point ranges fit in int64.
        c = c.astype(np.int64)

    # Empty sums are already zero. Reducing their int64 zeros would force a potentially
    # object-sized modulus into int64 on NumPy 2.x.
    if n_sum != 0:
        c = c % modulus
    if np.isscalar(c):
        return domain._view(np.asarray(int(c), dtype=return_dtype))
    return domain._view(c.astype(return_dtype))
