"""
Dispatchers for convolution on algebraic arrays.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import numba
import numpy as np
from numba import int64

from .._helper import verify_isinstance
from ._dispatch import Dispatcher, ExecutionMode

if TYPE_CHECKING:
    from ._array import Array


class Function(Dispatcher):
    """
    Bind and compile general numerical functions with explicit mode-specific
    dependencies. Subclasses handle array conversion and invocation.
    """

    _SIGNATURE: numba.types.FunctionType
    _PARALLEL = False

    def __call__(self):
        """
        Invokes the function, either JIT-compiled or pure-Python, performing necessary input/output conversion.
        """
        raise NotImplementedError

    def _make_implementation(self, mode: ExecutionMode) -> Callable:
        """
        Bind dependencies for a single mode before compiling or invoking a kernel.
        """
        raise NotImplementedError

    @property
    def function(self):
        return self.resolve(self.field.ufunc_mode)

    def _make_kernel(self, mode: ExecutionMode) -> Callable:
        kernel = self._make_implementation(mode)
        if mode != "python-calculate":
            kernel = numba.njit(self._SIGNATURE.signature, parallel=self._PARALLEL)(kernel)
        return kernel


###############################################################################
# Ndarray function wrappers
###############################################################################


class convolve_jit(Function):
    """
    Function dispatcher to convolve two 1-D arrays.
    """

    def __call__(self, a: Array, b: Array, mode="full") -> Array:
        verify_isinstance(a, self.field)
        verify_isinstance(b, self.field)
        if not mode == "full":
            raise ValueError(f"Operation 'convolve' currently only supports mode of 'full', not {mode!r}.")
        if a.size == 0 or b.size == 0:
            raise ValueError("Convolution inputs must be non-empty.")
        dtype = a.dtype

        # Skip specialization altogether when native integer convolution is exact.
        # Nested compiled callers still need the general kernel below.
        p = self.field.characteristic
        if self.field._is_prime_field and min(a.size, b.size) * (p - 1) ** 2 <= np.iinfo(np.int64).max:
            c = np.convolve(np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64))
            c %= p
        else:
            ufunc_mode = self.field.ufunc_mode
            if ufunc_mode == "python-calculate":
                c = self.resolve(ufunc_mode)(a.view(np.ndarray), b.view(np.ndarray))
            else:
                c = self.resolve(ufunc_mode)(a.astype(np.int64), b.astype(np.int64))

        return self.field._view(c.astype(dtype, copy=False))

    _SIGNATURE = numba.types.FunctionType(int64[:](int64[:], int64[:]))

    def _make_implementation(self, mode):
        IS_PRIME_FIELD = self.field._is_prime_field
        CHARACTERISTIC = self.field.characteristic
        ADD = self.field._add.kernel.call_only(mode)
        MULTIPLY = self.field._multiply.kernel.call_only(mode)

        def implementation(a, b):
            dtype = a.dtype

            if IS_PRIME_FIELD:
                try:
                    max_sum = np.iinfo(dtype).max // (CHARACTERISTIC - 1) ** 2
                    n_sum = min(a.size, b.size)
                    overflow = n_sum > max_sum
                except:  # noqa: E722
                    # This happens when the dtype is np.object_
                    overflow = False

                if not overflow:
                    # Compute the result using native NumPy LAPACK/BLAS implementation since it is guaranteed to not
                    # overflow. Then reduce the result mod p.
                    c = np.convolve(a, b)
                    c = c % CHARACTERISTIC
                    return c

            # Fall-back brute force method
            c = np.zeros(a.size + b.size - 1, dtype=dtype)
            for i in range(a.size):
                for j in range(b.size - 1, -1, -1):
                    c[i + j] = ADD(c[i + j], MULTIPLY(a[i], b[j]))

            return c

        return implementation
