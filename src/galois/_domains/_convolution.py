"""
Generic convolution with explicitly configured modular integer acceleration.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable
from typing import TYPE_CHECKING

import numba
import numpy as np
from numba import int64

from .._helper import verify_isinstance
from ._function import KernelFunction

if TYPE_CHECKING:
    from ._array import Array
    from ._dispatch import ExecutionMode


class Convolve(KernelFunction):
    """
    Convolve two 1-D arrays using domain arithmetic or exact integer reduction.
    """

    def __init__(self, domain: type[Array], *, modulus: int | None = None) -> None:
        super().__init__(domain)
        # Use Python integers for the coefficient bound even if given a NumPy scalar.
        self.modulus = None if modulus is None else int(modulus)

    def _cache_key(self, mode: ExecutionMode) -> Hashable:
        # Unlike matrix products, nested convolution captures the modulus too.
        return type(self), mode, self.modulus

    def __call__(self, a: Array, b: Array, mode: str = "full") -> Array:
        verify_isinstance(a, self.domain)
        verify_isinstance(b, self.domain)
        if not mode == "full":
            raise ValueError(f"Operation 'convolve' currently only supports mode of 'full', not {mode!r}.")
        if a.size == 0 or b.size == 0:
            raise ValueError("Convolution inputs must be non-empty.")
        dtype = a.dtype

        # Skip specialization altogether when native integer convolution is exact.
        # Nested compiled callers still need the general kernel below.
        # For canonical residues each coefficient sums at most min(a.size, b.size) products.
        p = self.modulus
        if p is not None and min(a.size, b.size) * (p - 1) ** 2 <= np.iinfo(np.int64).max:
            c = np.convolve(np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64))
            c %= p
        else:
            ufunc_mode = self.domain.ufunc_mode
            if ufunc_mode == "python-calculate":
                c = self.resolve(ufunc_mode)(a.view(np.ndarray), b.view(np.ndarray))
            else:
                c = self.resolve(ufunc_mode)(a.astype(np.int64), b.astype(np.int64))

        return self.domain._view(c.astype(dtype, copy=False))

    _SIGNATURE = numba.types.FunctionType(int64[:](int64[:], int64[:]))

    def _make_implementation(self, mode: ExecutionMode) -> Callable:
        # Compiled callers retain these dependencies even if the domain later changes modes.
        MODULUS = self.modulus
        MAX_PRODUCT = (MODULUS - 1) ** 2 if MODULUS is not None else 0
        ADD = self.domain._add.kernel.call_only(mode)
        MULTIPLY = self.domain._multiply.kernel.call_only(mode)

        def implementation(a, b):
            dtype = a.dtype

            if MODULUS is not None:
                # Nested callers keep their input dtype. Object arrays accumulate in Python integers.
                if dtype.kind == "O" or min(a.size, b.size) <= np.iinfo(dtype).max // MAX_PRODUCT:
                    return np.convolve(a, b) % MODULUS

            # Accumulate with domain operations when integer reduction is unavailable or unsafe.
            c = np.zeros(a.size + b.size - 1, dtype=dtype)
            for i in range(a.size):
                for j in range(b.size - 1, -1, -1):
                    c[i + j] = ADD(c[i + j], MULTIPLY(a[i], b[j]))

            return c

        return implementation
