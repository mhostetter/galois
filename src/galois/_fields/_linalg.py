"""
Finite-field elimination and factorization use the inverse of each nonzero pivot.
GF(2) has a separate packed implementation of matrix inversion in _gf2_linalg.
"""

from __future__ import annotations

import operator
from collections.abc import Callable
from typing import TYPE_CHECKING

import numba
import numpy as np
import numpy.typing as npt
from numba import int64

from .._domains._function import Function, KernelFunction
from .._domains._linalg import _check_square
from .._helper import verify_isinstance

if TYPE_CHECKING:
    from .._domains._dispatch import ExecutionMode
    from ._array import FieldArray

_NUMPY_1 = np.lib.NumpyVersion(np.__version__) < "2.0.0"


###############################################################################
# Matrix decomposition routines
###############################################################################


class RowReduce(KernelFunction):
    """
    Converts the matrix into its row-reduced echelon form using Gaussian elimination.
    """

    def __call__(self, A: FieldArray, ncols: int | None = None) -> tuple[FieldArray, int | np.ndarray]:
        R, ranks = self.eliminate(A, ncols, reduced=True)
        R = self.domain._view(R.reshape(A.shape).astype(A.dtype, copy=False))
        return R, ranks

    def eliminate(self, A: FieldArray, ncols: int | None, *, reduced: bool) -> tuple[np.ndarray, int | np.ndarray]:
        """
        Return the working array and pivot counts, optionally clearing entries above pivots.
        """
        verify_isinstance(A, self.domain)
        if A.ndim < 2:
            raise ValueError(f"Row reduction requires at least 2 dimensions, got {A.ndim}.")

        m, n = A.shape[-2:]
        ncols = n if ncols is None else operator.index(ncols)
        if not 0 <= ncols <= n:
            raise ValueError("The number of columns must be between zero and the matrix width.")

        # Treat a single matrix as a batch of one. Elimination modifies the copy in place.
        ranks = np.empty(A.shape[:-2], dtype=np.int64)
        mode = self.domain.ufunc_mode
        dtype = object if mode == "python-calculate" else np.int64
        R = A.view(np.ndarray).astype(dtype, order="C").reshape(ranks.size, m, n)
        self.resolve(mode)(R, ncols, ranks.ravel(), reduced)
        return R, ranks if A.ndim > 2 else ranks.item()

    _SIGNATURE = numba.types.FunctionType(numba.void(int64[:, :, ::1], int64, int64[::1], numba.boolean))
    _PARALLEL = True

    def _make_implementation(self, mode: ExecutionMode) -> Callable:
        MULTIPLY = self.domain._multiply.kernel.call_only(mode)
        RECIPROCAL = self.domain._reciprocal.kernel.call_only(mode)
        SUBTRACT = self.domain._subtract.kernel.call_only(mode)

        def implementation(A, ncols, ranks, reduced):
            batch, m, n = A.shape
            for b in numba.prange(batch):
                p = 0
                for j in range(ncols):
                    if p == m:
                        break

                    # Find the first available pivot and swap it into row p.
                    i = p
                    while i < m and A[b, i, j] == 0:
                        i += 1
                    if i == m:
                        continue

                    # Earlier columns are already zero in both rows.
                    inverse = RECIPROCAL(A[b, i, j])
                    for k in range(j, n):
                        value = A[b, i, k]
                        A[b, i, k] = A[b, p, k]
                        A[b, p, k] = MULTIPLY(value, inverse)

                    # Rank needs only forward elimination.
                    for i in range(0 if reduced else p + 1, m):
                        factor = A[b, i, j]
                        if i != p and factor != 0:
                            A[b, i, j] = 0
                            for k in range(j + 1, n):
                                A[b, i, k] = SUBTRACT(A[b, i, k], MULTIPLY(factor, A[b, p, k]))
                    p += 1
                ranks[b] = p

        return implementation


class LUFactor(KernelFunction):
    """
    Store L below the diagonal of U and track the row permutation by index.
    """

    def __call__(self, A: FieldArray, pivot: bool) -> tuple[FieldArray, npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        verify_isinstance(A, self.domain)
        if A.ndim < 2:
            raise ValueError(f"Expected a matrix or stack of matrices, got {A.shape}.")
        m, n = A.shape[-2:]
        swaps = np.zeros(A.shape[:-2], dtype=np.int64)
        indices = np.broadcast_to(np.arange(m, dtype=np.int64), (swaps.size, m)).copy()
        mode = self.domain.ufunc_mode
        dtype = object if mode == "python-calculate" else np.int64
        packed = A.view(np.ndarray).astype(dtype, order="C").reshape(swaps.size, m, n)
        self.resolve(mode)(packed, indices, swaps.ravel(), pivot)
        packed = self.domain._view(packed.reshape(A.shape).astype(A.dtype, copy=False))
        return packed, indices, swaps

    _SIGNATURE = numba.types.FunctionType(numba.void(int64[:, :, ::1], int64[:, ::1], int64[::1], numba.boolean))

    def _make_implementation(self, mode: ExecutionMode) -> Callable:
        MULTIPLY = self.domain._multiply.kernel.call_only(mode)
        RECIPROCAL = self.domain._reciprocal.kernel.call_only(mode)
        SUBTRACT = self.domain._subtract.kernel.call_only(mode)

        def implementation(A, indices, swaps, pivot):
            batch, m, n = A.shape
            for b in range(batch):
                for j in range(min(m - 1, n)):
                    i = j
                    while i < m and A[b, i, j] == 0:
                        i += 1
                    if i == m:
                        continue
                    if i != j:
                        if not pivot:
                            raise ValueError(
                                "The LU decomposition of 'A' does not exist. Use the PLU decomposition instead."
                            )
                        # Swap the entire packed row, including previously computed L entries.
                        for k in range(n):
                            A[b, j, k], A[b, i, k] = A[b, i, k], A[b, j, k]
                        indices[b, j], indices[b, i] = indices[b, i], indices[b, j]
                        swaps[b] += 1

                    inverse = RECIPROCAL(A[b, j, j])
                    for i in range(j + 1, m):
                        if A[b, i, j] == 0:
                            continue
                        factor = MULTIPLY(A[b, i, j], inverse)
                        A[b, i, j] = factor
                        for k in range(j + 1, n):
                            A[b, i, k] = SUBTRACT(A[b, i, k], MULTIPLY(factor, A[b, j, k]))

        return implementation


def _unpack_lu(packed: FieldArray) -> tuple[FieldArray, FieldArray]:
    """
    Expand packed factors, including the trailing identity for tall matrices.
    """
    m, n = packed.shape[-2:]
    L = type(packed).Zeros(packed.shape[:-2] + (m, m), dtype=packed.dtype)
    L[..., :, : min(m, n)] = np.tril(packed[..., :, :m], -1)
    rows = np.arange(m)
    L[..., rows, rows] = 1
    return L, type(packed)._view(np.triu(packed))


class LUDecompose(Function):
    """
    Decompose A = L U without pivoting.
    """

    def __call__(self, A: FieldArray) -> tuple[FieldArray, FieldArray]:
        packed, _, _ = LUFactor(self.domain)(A, pivot=False)
        return _unpack_lu(packed)


class PLUDecompose(Function):
    """
    Decompose A = P L U with partial pivoting.
    """

    def __call__(self, A: FieldArray) -> tuple[FieldArray, FieldArray, FieldArray, int | np.ndarray]:
        packed, indices, swaps = LUFactor(self.domain)(A, pivot=True)
        L, U = _unpack_lu(packed)
        m = A.shape[-2]
        P = self.domain.Zeros((swaps.size, m, m), dtype=A.dtype)
        P[np.arange(swaps.size)[:, None], indices, np.arange(m)] = 1
        return P.reshape(L.shape), L, U, swaps if A.ndim > 2 else swaps.item()


###############################################################################
# Matrix inversions, solutions, rank, etc
###############################################################################


class Determinant(Function):
    """
    Compute determinants from the packed diagonal and row swap parity.
    """

    def __call__(self, A: FieldArray) -> FieldArray:
        verify_isinstance(A, self.domain)
        n = _check_square(A)
        if n == 0:
            return self.domain.Ones(A.shape[:-2], dtype=A.dtype)
        if n == 1:
            return A[..., 0, 0].copy()
        if n == 2:
            return A[..., 0, 0] * A[..., 1, 1] - A[..., 0, 1] * A[..., 1, 0]
        if n == 3:
            return (
                A[..., 0, 0] * (A[..., 1, 1] * A[..., 2, 2] - A[..., 1, 2] * A[..., 2, 1])
                - A[..., 0, 1] * (A[..., 1, 0] * A[..., 2, 2] - A[..., 1, 2] * A[..., 2, 0])
                + A[..., 0, 2] * (A[..., 1, 0] * A[..., 2, 1] - A[..., 1, 1] * A[..., 2, 0])
            )

        packed, _, swaps = LUFactor(self.domain)(A, pivot=True)
        det = np.multiply.reduce(packed.diagonal(axis1=-2, axis2=-1), axis=-1)
        if self.domain.characteristic != 2:
            odd = swaps % 2 != 0
            det[odd] = -det[odd]
        return det


class _SingleRank(RowReduce):
    """
    Avoid launching a thread pool for a single rank computation.
    """

    _PARALLEL = False


class MatrixRank(Function):
    """
    Computes the rank of each matrix from its pivot count.
    """

    def __call__(self, A: FieldArray) -> int | np.ndarray:
        verify_isinstance(A, self.domain)
        if A.ndim < 2:
            return int(np.any(A != 0))
        kernel = _SingleRank if A.ndim == 2 else RowReduce
        _, rank = kernel(self.domain).eliminate(A, None, reduced=False)
        return rank


def _solve(A: FieldArray, B: FieldArray) -> FieldArray:
    """
    Reduce [A | B] to [I | X] with one pivot per column of A.
    """
    n = A.shape[-1]
    batch = np.broadcast_shapes(A.shape[:-2], B.shape[:-2])
    augmented = type(A).Zeros(batch + (n, n + B.shape[-1]), dtype=A.dtype)
    augmented[..., :n] = A
    augmented[..., n:] = B
    reduced, rank = RowReduce(type(A))(augmented, ncols=n)
    if np.any(rank != n):
        raise np.linalg.LinAlgError("Singular matrix")
    return reduced[..., n:]


class Inverse(Function):
    """
    Invert square matrices by augmenting each with the identity.
    """

    def __call__(self, A: FieldArray) -> FieldArray:
        verify_isinstance(A, self.domain)
        n = _check_square(A)
        return _solve(A, self.domain.Identity(n, dtype=A.dtype))


class Solve(Function):
    """
    Solve a broadcast stack of systems without forming inverses.
    """

    def __call__(self, A: FieldArray, b: FieldArray) -> FieldArray:
        verify_isinstance(A, self.domain)
        verify_isinstance(b, self.domain)
        n = _check_square(A)

        # NumPy 2.0 treats only a 1-D right-hand side as a vector.
        vector = b.ndim == (A.ndim - 1 if _NUMPY_1 else 1)
        if b.ndim < (1 if vector else 2) or b.shape[-1 if vector else -2] != n:
            raise ValueError(f"Incompatible shapes for solve: {A.shape} and {b.shape}.")
        X = _solve(A, b[..., None] if vector else b)
        return X[..., 0] if vector else X
