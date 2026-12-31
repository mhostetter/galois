"""
Linear algebra over GF(2) with 64 elements packed into each word.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import numba
import numpy as np
from numba import uint64

from .._domains._function import KernelFunction
from .._domains._linalg import MatrixProduct, _check_square, _write_product
from .._helper import verify_isinstance

if TYPE_CHECKING:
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

    def _make_implementation(self, mode):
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


class GF2MatrixProduct(MatrixProduct):
    """
    Multiply matrices with packed rows. Row i of the product is the sum of the rows of B selected by row i of A.

    Vectors, stacks, and small or narrow products use BLAS, as in other prime fields.
    """

    # One XOR adds up to 64 columns, so packing gains less if the product has few columns. It also needs enough
    # multiplications to make up for packing. These limits are conservative, since packing is also faster for some
    # products below them. See benchmarks/linear_algebra.md.
    _MIN_COLUMNS = 128
    _MIN_MULTIPLICATIONS = 2**19

    def __call__(self, A: FieldArray, B: FieldArray, out=None, dtype=None, casting="same_kind") -> FieldArray:
        verify_isinstance(A, self.domain)
        verify_isinstance(B, self.domain)
        if not self._use_packed(A, B):
            return super().__call__(A, B, out=out, dtype=dtype, casting=casting)

        dtype = self.result_dtype(A, B) if dtype is None else self.domain._get_dtype(dtype)
        a, b = A.view(np.ndarray), B.view(np.ndarray)
        C = self._multiply(a, b)
        result = self.domain._view(C.astype(dtype, order="C", copy=False))
        return _write_product(result, out, core_dims=2, casting=casting)

    def _use_packed(self, A: FieldArray, B: FieldArray) -> bool:
        return (
            self.domain.ufunc_mode != "python-calculate"
            and A.ndim == B.ndim == 2
            and A.shape[1] == B.shape[0]
            and B.shape[1] >= self._MIN_COLUMNS
            and A.size * B.shape[1] >= self._MIN_MULTIPLICATIONS
        )

    def _multiply(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        mode = self.domain.ufunc_mode
        words = self.resolve(mode)(self._pack(a), self._pack(b))
        return np.unpackbits(words.view(np.uint8), axis=1, count=b.shape[1])

    @staticmethod
    def _pack(x: np.ndarray) -> np.ndarray:
        """
        Pack each row and pad it to whole words.
        """
        m, n = x.shape
        words = np.zeros((m, (n + 63) // 64), dtype=np.uint64)
        words.view(np.uint8)[:, : (n + 7) // 8] = np.packbits(x, axis=1)
        return words

    _SIGNATURE = numba.types.FunctionType(uint64[:, ::1](uint64[:, ::1], uint64[:, ::1]))
    _PARALLEL = False

    def _make_implementation(self, mode):
        BIT_INDEX_MASK = _BIT_INDEX_MASK

        def implementation(A, B):
            M, K, N = A.shape[0], B.shape[0], B.shape[1]
            C = np.zeros((M, N), dtype=np.uint64)
            for i in range(M):
                for j in range(K):
                    # Equivalent to "if A[i, j]: C[i] ^= B[j]". The mask is all ones if A[i, j] is 1, else zero, which
                    # avoids branching on each element of A.
                    bit = np.uint64((j % 64) ^ BIT_INDEX_MASK)
                    mask = np.uint64(0) - ((A[i, j // 64] >> bit) & np.uint64(1))
                    # Equivalent to "C[i] ^= B[j] & mask". Indexing each word avoids creating slices, which is slow for
                    # short rows.
                    for k in range(N):
                        C[i, k] ^= B[j, k] & mask
            return C

        return implementation
