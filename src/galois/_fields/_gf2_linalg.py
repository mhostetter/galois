"""
Linear algebra over GF(2) with 64 elements packed into each word.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import TYPE_CHECKING

import numba
import numpy as np
from numba import uint64

from .._domains._function import KernelFunction
from .._domains._linalg import _check_square
from .._helper import verify_isinstance

if TYPE_CHECKING:
    from .._domains._dispatch import ExecutionMode
    from ._array import FieldArray

# np.packbits() stores the first element in the most significant bit of each byte. The position of each byte within a
# word depends on the CPU's byte order. Element j of a word is at bit j ^ _BIT_INDEX_MASK.
_BIT_INDEX_MASK = 7 if sys.byteorder == "little" else 63


class GF2Inverse(KernelFunction):
    """
    Invert square matrices by reducing [A | I] to [I | A^-1]. Rows are packed, so one XOR adds 64 elements.
    """

    def __call__(self, A: FieldArray) -> FieldArray:
        verify_isinstance(A, self.domain)
        n = _check_square(A)
        if A.size == 0:
            return A.copy()

        # Treat a single matrix as a batch of one. Pad A and I separately to whole words.
        matrices = A.view(np.ndarray).reshape(-1, n, n)
        n_bytes = (n + 7) // 8
        n_words = (n + 63) // 64
        words = np.zeros((matrices.shape[0], n, 2 * n_words), dtype=np.uint64)
        left, right = np.split(words.view(np.uint8), 2, axis=-1)
        left[..., :n_bytes] = np.packbits(matrices, axis=-1)
        right[..., :n_bytes] = np.packbits(np.eye(n, dtype=np.uint8), axis=-1)

        mode = self.domain.ufunc_mode
        if not self.resolve(mode)(words):
            raise np.linalg.LinAlgError("Singular matrix")

        inverse = np.unpackbits(right, axis=-1, count=n)
        return self.domain._view(inverse.reshape(A.shape).astype(A.dtype, copy=False))

    _SIGNATURE = numba.types.FunctionType(numba.boolean(uint64[:, :, ::1]))

    def _make_implementation(self, mode: ExecutionMode) -> Callable:
        BIT_INDEX_MASK = _BIT_INDEX_MASK

        def implementation(AI):
            """
            Reduce each matrix in place. Return False at the first singular matrix.
            """
            batch, n, _ = AI.shape
            for b in range(batch):
                A = AI[b]
                for j in range(n):
                    word = j // 64
                    bit = np.uint64((j % 64) ^ BIT_INDEX_MASK)

                    # Find the first available pivot and swap it into row j.
                    i = j
                    while i < n and not (A[i, word] >> bit) & np.uint64(1):
                        i += 1
                    if i == n:
                        return False

                    # Earlier words of the pivot row are already zero. Loops over slices start at zero, which lets
                    # Numba omit negative index checks and vectorize them.
                    pivot = A[j, word:]
                    if i != j:
                        row = A[i, word:]
                        for k in range(pivot.size):
                            value = row[k]
                            row[k] = pivot[k]
                            pivot[k] = value

                    for i in range(n):
                        if i != j and (A[i, word] >> bit) & np.uint64(1):
                            row = A[i, word:]
                            for k in range(pivot.size):
                                row[k] ^= pivot[k]
            return True

        return implementation
