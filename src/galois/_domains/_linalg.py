"""
A module that contains Array mixin classes that override NumPy linear algebra functions. Additional functions not
included in NumPy are also included.
"""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING, Type

import numba
import numpy as np
from numba import int64

from .._helper import verify_isinstance
from ._function import Function, FunctionMixin

_NUMPY_1 = np.lib.NumpyVersion(np.__version__) < "2.0.0"

if TYPE_CHECKING:
    from ._array import Array


def _write_product(result: Array, out, *, strict=False, core_dims=0) -> Array:
    """Write the reduced field result only after all input reads are complete."""
    if isinstance(out, tuple):
        (out,) = out
    if out is None:
        return result
    verify_isinstance(out, np.ndarray)
    if isinstance(out, LinalgFunctionMixin) and type(out) is not type(result):
        raise TypeError("The output must belong to the same field as the inputs.")
    if strict and (out.shape != result.shape or out.dtype != result.dtype or not out.flags.c_contiguous):
        raise ValueError("The dot output must have the result shape and dtype and be C-contiguous.")
    if core_dims and out.shape[-core_dims:] != result.shape[-core_dims:]:
        raise ValueError("The output matrix dimensions do not match the product.")
    np.copyto(out.view(np.ndarray), result.view(np.ndarray), casting="same_kind")
    return out


def _lapack_linalg(field: Type[Array], a: Array, b: Array, function, n_sum=None) -> Array:
    """
    In prime fields GF(p), it's much more efficient to use LAPACK/BLAS implementations of linear algebra
    and then reduce modulo p rather than compute manually.
    """
    assert field._is_prime_field

    # Determine the return data-type which is the minimum of the two inputs' data-types
    if np.object_ in [a.dtype, b.dtype]:
        return_dtype = np.object_
    else:
        return_dtype = a.dtype if np.iinfo(a.dtype).max < np.iinfo(b.dtype).max else b.dtype

    a = a.view(np.ndarray)
    b = b.view(np.ndarray)

    # Determine the maximum possible integer summation. Find the smallest floating-point data type that can hold that
    # integer value. This enables the linear algebra to be computed using BLAS, which is faster than integer arithmetic.
    # The maximum integer that can be represented in a float64 is 2**(np.finfo(np.float64).nmant + 1). If
    # floating-point arithmetic is not possible, then np.int64 or np.object_ is used.
    if n_sum is None:
        n_sum = 1 if len(a.shape) == 0 else max(a.shape)
    max_value = n_sum * (field.characteristic - 1) ** 2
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

    # Compute result using native NumPy LAPACK/BLAS implementation
    c = function(a, b)

    if dtype in [np.float32, np.float64]:
        # Performing the modulo operation on an int is faster than a float. Convert back to int64 for the time
        # savings, if possible.
        c = c.astype(np.int64)

    c = c % field.characteristic  # Reduce the result mod p

    if np.isscalar(c):
        # TODO: Sometimes the scalar c is a float?
        c = field(int(c), dtype=return_dtype)
    else:
        c = field._view(c.astype(return_dtype))

    return c


###############################################################################
# Matrix products
###############################################################################


class dot_jit(Function):
    """
    Computes the dot product of two arrays.

    References:
        - https://numpy.org/doc/stable/reference/generated/numpy.dot.html
    """

    def __call__(self, a: Array, b: Array, out=None) -> Array:
        verify_isinstance(a, self.field)
        verify_isinstance(b, self.field)

        if self.field._is_prime_field:
            dot = _lapack_linalg(self.field, a, b, np.dot)
        elif a.ndim == 0 or b.ndim <= 1:
            dot = np.inner(a, b)
        elif a.ndim == b.ndim == 2:
            dot = a @ b
        else:
            # Contract the last axis of a with the penultimate axis of b.
            dot = np.inner(a, b.swapaxes(-1, -2))

        return _write_product(dot, out, strict=True)


class vdot_jit(Function):
    """
    Computes the vector dot product of two arrays.

    References:
        - https://numpy.org/doc/stable/reference/generated/numpy.vdot.html
    """

    def __call__(self, a: Array, b: Array) -> Array:
        verify_isinstance(a, self.field)
        verify_isinstance(b, self.field)

        if self.field._is_prime_field:
            return _lapack_linalg(self.field, a, b, np.vdot, n_sum=a.size)

        a = a.flatten()
        b = b.flatten().reshape(a.shape)  # This is done to mimic NumPy's error scenarios

        return np.sum(a * b, initial=0)


class inner_jit(Function):
    """
    Computes the inner product of two arrays.

    References:
        - https://numpy.org/doc/stable/reference/generated/numpy.inner.html#numpy.inner
    """

    def __call__(self, a: Array, b: Array) -> Array:
        verify_isinstance(a, self.field)
        verify_isinstance(b, self.field)

        if self.field._is_prime_field:
            return _lapack_linalg(self.field, a, b, np.inner)

        if a.ndim == 0 or b.ndim == 0:
            return a * b
        if not a.shape[-1] == b.shape[-1]:
            raise ValueError(
                f"Operation 'inner' requires 'a' and 'b' to have the same last dimension, not {a.shape} and {b.shape}."
            )

        if a.ndim == 1 or b.ndim == 1:
            return np.sum(a * b, axis=-1, initial=0)

        # Contract the last axes for every pair of rows, including when the last axes are empty.
        a_rows = a.reshape(np.prod(a.shape[:-1]), a.shape[-1])
        b_rows = b.reshape(np.prod(b.shape[:-1]), b.shape[-1])
        return (a_rows @ b_rows.T).reshape(a.shape[:-1] + b.shape[:-1])


class outer_jit(Function):
    """
    Computes the outer product of two arrays.

    References:
        - https://numpy.org/doc/stable/reference/generated/numpy.outer.html#numpy.outer
    """

    def __call__(self, a: Array, b: Array, out=None) -> Array:
        verify_isinstance(a, self.field)
        verify_isinstance(b, self.field)

        if self.field._is_prime_field:
            result = _lapack_linalg(self.field, a, b, np.outer, n_sum=1)
        else:
            result = np.multiply.outer(a.ravel(), b.ravel())
        return _write_product(result, out)


class kron_jit(Function):
    """
    Computes the Kronecker product of two arrays.

    References:
        - https://numpy.org/doc/stable/reference/generated/numpy.kron.html
    """

    def __call__(self, a: Array, b: Array) -> Array:
        verify_isinstance(a, self.field)
        verify_isinstance(b, self.field)

        nd = max(a.ndim, b.ndim)
        a_shape = (1,) * (nd - a.ndim) + a.shape
        b_shape = (1,) * (nd - b.ndim) + b.shape

        a_shape_interleaved = tuple(value for pair in zip(a_shape, (1,) * nd) for value in pair)
        b_shape_interleaved = tuple(value for pair in zip((1,) * nd, b_shape) for value in pair)
        a = a.reshape(a_shape_interleaved)
        b = b.reshape(b_shape_interleaved)

        return (a * b).reshape(tuple(x * y for x, y in zip(a_shape, b_shape)))


class matmul_jit(Function):
    """
    Computes the matrix multiplication of two matrices.

    np.matmul is technically a NumPy ufunc, so this JIT function will be called from matmul_ufunc.

    References:
        - https://numpy.org/doc/stable/reference/generated/numpy.matmul.html#numpy.matmul
    """

    def __call__(self, A: Array, B: Array, out=None, **kwargs) -> Array:
        verify_isinstance(A, self.field)
        verify_isinstance(B, self.field)
        if not (A.ndim >= 1 and B.ndim >= 1):
            raise ValueError(
                f"Operation 'matmul' requires both arrays have dimension at least 1, not {A.ndim}-D and {B.ndim}-D."
            )
        core_dims = int(A.ndim > 1) + int(B.ndim > 1)
        dtype = A.dtype if kwargs.get("dtype") is None else self.field._get_dtype(kwargs["dtype"])

        if self.field._is_prime_field:
            result = _lapack_linalg(self.field, A, B, np.matmul)
            if kwargs.get("dtype") is not None:
                result = result.astype(dtype, copy=False)
            return _write_product(result, out, core_dims=core_dims)

        # Handle 1-D semantics like np.matmul
        A_was_vec = A.ndim == 1
        B_was_vec = B.ndim == 1
        if A_was_vec:
            # (k,) -> (1, k), later we may drop the "M" dimension
            A = A.reshape(1, A.size)
        if B_was_vec:
            # (k,) -> (k, 1), later we may drop the "N" dimension
            B = B.reshape(B.size, 1)

        if A.ndim < 2 or B.ndim < 2:
            # After promoting 1-D to 2-D, both must be at least 2-D.
            raise ValueError(
                "Operation 'matmul' requires both arrays be at least 1-D. This should not occur after 1-D promotion."
            )
        M, K = A.shape[-2], A.shape[-1]
        K2, N = B.shape[-2], B.shape[-1]
        if K != K2:
            raise ValueError(
                f"Operation 'matmul' requires the last dimension of 'A' to match the "
                f"second-to-last dimension of 'B', not {A.shape} and {B.shape}."
            )

        # Broadcast batch dimensions
        batch_A = A.shape[:-2]
        batch_B = B.shape[:-2]
        try:
            # NumPy >= 1.20
            batch_shape = np.broadcast_shapes(batch_A, batch_B)
        except AttributeError:
            # Fallback for older NumPy
            batch_shape = np.broadcast(np.empty(batch_A), np.empty(batch_B)).shape
        A_b = np.broadcast_to(A, batch_shape + (M, K))
        B_b = np.broadcast_to(B, batch_shape + (K, N))

        # Flatten batch dimensions so the kernel sees (BATCH, M, K) and (BATCH, K, N)
        if batch_shape:
            BATCH = int(np.prod(batch_shape))
        else:
            BATCH = 1
            batch_shape = ()  # Make sure this is a tuple for later
        A_flat = A_b.reshape(BATCH, M, K)
        B_flat = B_b.reshape(BATCH, K, N)

        mode = self.field.ufunc_mode
        if mode != "python-calculate":
            C_flat = self.resolve(mode)(A_flat.astype(np.int64), B_flat.astype(np.int64))
            C_flat = C_flat.astype(dtype)
        else:
            C_flat = self.resolve(mode)(A_flat.view(np.ndarray), B_flat.view(np.ndarray)).astype(dtype, copy=False)
        C = C_flat.reshape(batch_shape + (M, N))
        C = self.field._view(C)

        # Apply np.matmul-style 1-D squeezing rules
        if A_was_vec and B_was_vec:
            # (k,) @ (k,) -> scalar with batch dimensions (here usually no batch)
            final_shape = batch_shape
        elif A_was_vec and not B_was_vec:
            # (k,) @ (..., k, N) -> (..., N)
            final_shape = batch_shape + (N,)
        elif not A_was_vec and B_was_vec:
            # (..., M, K) @ (K,) -> (..., M)
            final_shape = batch_shape + (M,)
        else:
            # (..., M, K) @ (..., K, N) -> (..., M, N)
            final_shape = batch_shape + (M, N)
        C = C.reshape(final_shape)

        return _write_product(C, out, core_dims=core_dims)

    _SIGNATURE = numba.types.FunctionType(int64[:, :, :](int64[:, :, :], int64[:, :, :]))
    _PARALLEL = True

    def _make_implementation(self, mode):
        ADD = self.field._add.call_only(mode)
        MULTIPLY = self.field._multiply.call_only(mode)

        def implementation(A, B):
            # A: (BATCH, M, K)
            # B: (BATCH, K, N)
            assert A.ndim == 3 and B.ndim == 3

            BATCH, M, K = A.shape
            BATCH2, K2, N = B.shape
            assert BATCH == BATCH2
            assert K == K2

            C = np.zeros((BATCH, M, N), dtype=A.dtype)

            # Parallelize across batch dimension (and optionally one of M/N if you want)
            for b in numba.prange(BATCH):
                for i in range(M):
                    for j in range(N):
                        acc = 0
                        for k in range(K):
                            acc = ADD(acc, MULTIPLY(A[b, i, k], B[b, k, j]))
                        C[b, i, j] = acc

            return C

        return implementation


###############################################################################
# Matrix decomposition routines
###############################################################################


class row_reduce_jit(Function):
    """
    Converts the matrix into its row-reduced echelon form using Gaussian elimination.
    """

    def __call__(self, A: Array, ncols: int | None = None) -> tuple[Array, int | np.ndarray]:
        R, ranks = self.eliminate(A, ncols, reduced=True)
        R = self.field._view(R.reshape(A.shape).astype(A.dtype, copy=False))
        return R, ranks

    def eliminate(self, A: Array, ncols: int | None, *, reduced: bool) -> tuple[np.ndarray, int | np.ndarray]:
        """Return the working array and pivot counts, optionally clearing entries above pivots."""
        verify_isinstance(A, self.field)
        if A.ndim < 2:
            raise ValueError(f"Row reduction requires at least 2 dimensions, got {A.ndim}.")

        m, n = A.shape[-2:]
        ncols = n if ncols is None else operator.index(ncols)
        if not 0 <= ncols <= n:
            raise ValueError("The number of columns must be between zero and the matrix width.")

        # Treat a single matrix as a batch of one. Elimination modifies the copy in place.
        ranks = np.empty(A.shape[:-2], dtype=np.int64)
        mode = self.field.ufunc_mode
        dtype = object if mode == "python-calculate" else np.int64
        R = A.view(np.ndarray).astype(dtype, order="C").reshape(ranks.size, m, n)
        self.resolve(mode)(R, ncols, ranks.ravel(), reduced)
        return R, ranks if A.ndim > 2 else ranks.item()

    _SIGNATURE = numba.types.FunctionType(numba.void(int64[:, :, ::1], int64, int64[::1], numba.boolean))
    _PARALLEL = True

    def _make_implementation(self, mode):
        MULTIPLY = self.field._multiply.call_only(mode)
        RECIPROCAL = self.field._reciprocal.call_only(mode)
        SUBTRACT = self.field._subtract.call_only(mode)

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


class lu_factor_jit(Function):
    """Store L below the diagonal of U and track the row permutation by index."""

    def __call__(self, A: Array, pivot: bool):
        verify_isinstance(A, self.field)
        if A.ndim < 2:
            raise ValueError(f"Expected a matrix or stack of matrices, got {A.shape}.")
        m, n = A.shape[-2:]
        swaps = np.zeros(A.shape[:-2], dtype=np.int64)
        indices = np.broadcast_to(np.arange(m, dtype=np.int64), (swaps.size, m)).copy()
        mode = self.field.ufunc_mode
        dtype = object if mode == "python-calculate" else np.int64
        packed = A.view(np.ndarray).astype(dtype, order="C").reshape(swaps.size, m, n)
        self.resolve(mode)(packed, indices, swaps.ravel(), pivot)
        packed = self.field._view(packed.reshape(A.shape).astype(A.dtype, copy=False))
        return packed, indices, swaps

    _SIGNATURE = numba.types.FunctionType(numba.void(int64[:, :, ::1], int64[:, ::1], int64[::1], numba.boolean))

    def _make_implementation(self, mode):
        MULTIPLY = self.field._multiply.call_only(mode)
        RECIPROCAL = self.field._reciprocal.call_only(mode)
        SUBTRACT = self.field._subtract.call_only(mode)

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


def _unpack_lu(packed: Array) -> tuple[Array, Array]:
    """Expand packed factors, including the trailing identity for tall matrices."""
    m, n = packed.shape[-2:]
    L = type(packed).Zeros(packed.shape[:-2] + (m, m), dtype=packed.dtype)
    L[..., :, : min(m, n)] = np.tril(packed[..., :, :m], -1)
    rows = np.arange(m)
    L[..., rows, rows] = 1
    return L, type(packed)._view(np.triu(packed))


class lu_decompose_jit(Function):
    """Decompose A = L U without pivoting."""

    def __call__(self, A: Array) -> tuple[Array, Array]:
        packed, _, _ = lu_factor_jit(self.field)(A, pivot=False)
        return _unpack_lu(packed)


class plu_decompose_jit(Function):
    """Decompose A = P L U with partial pivoting."""

    def __call__(self, A: Array) -> tuple[Array, Array, Array, int | np.ndarray]:
        packed, indices, swaps = lu_factor_jit(self.field)(A, pivot=True)
        L, U = _unpack_lu(packed)
        m = A.shape[-2]
        P = self.field.Zeros((swaps.size, m, m), dtype=A.dtype)
        P[np.arange(swaps.size)[:, None], indices, np.arange(m)] = 1
        return P.reshape(L.shape), L, U, swaps if A.ndim > 2 else swaps.item()


###############################################################################
# Matrix inversions, solutions, rank, etc
###############################################################################


class det_jit(Function):
    """Compute determinants from the packed diagonal and row swap parity."""

    def __call__(self, A: Array) -> Array:
        verify_isinstance(A, self.field)
        n = _check_square(A)
        if n == 0:
            return self.field.Ones(A.shape[:-2], dtype=A.dtype)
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

        packed, _, swaps = lu_factor_jit(self.field)(A, pivot=True)
        det = np.multiply.reduce(packed.diagonal(axis1=-2, axis2=-1), axis=-1)
        if self.field.characteristic != 2:
            odd = swaps % 2 != 0
            det[odd] = -det[odd]
        return det


class _single_rank_jit(row_reduce_jit):
    """Avoid launching a thread pool for a single rank computation."""

    _PARALLEL = False


class matrix_rank_jit(Function):
    """
    Computes the rank of each matrix from its pivot count.
    """

    def __call__(self, A: Array) -> int | np.ndarray:
        verify_isinstance(A, self.field)
        if A.ndim < 2:
            return int(np.any(A != 0))
        kernel = _single_rank_jit if A.ndim == 2 else row_reduce_jit
        _, rank = kernel(self.field).eliminate(A, None, reduced=False)
        return rank


def _check_square(A: Array) -> int:
    if A.ndim < 2 or A.shape[-2] != A.shape[-1]:
        raise np.linalg.LinAlgError(f"Argument 'A' must be square, not {A.shape}.")
    return A.shape[-1]


def _solve(A: Array, B: Array) -> Array:
    """Reduce [A | B] to [I | X] with one pivot per column of A."""
    n = A.shape[-1]
    batch = np.broadcast_shapes(A.shape[:-2], B.shape[:-2])
    augmented = type(A).Zeros(batch + (n, n + B.shape[-1]), dtype=A.dtype)
    augmented[..., :n] = A
    augmented[..., n:] = B
    reduced, rank = row_reduce_jit(type(A))(augmented, ncols=n)
    if np.any(rank != n):
        raise np.linalg.LinAlgError("Singular matrix")
    return reduced[..., n:]


class inv_jit(Function):
    """Invert square matrices by augmenting each with the identity."""

    def __call__(self, A: Array) -> Array:
        verify_isinstance(A, self.field)
        n = _check_square(A)
        return _solve(A, self.field.Identity(n, dtype=A.dtype))


class solve_jit(Function):
    """Solve a broadcast stack of systems without forming inverses."""

    def __call__(self, A: Array, b: Array) -> Array:
        verify_isinstance(A, self.field)
        verify_isinstance(b, self.field)
        n = _check_square(A)

        # NumPy 2.0 treats only a 1-D right-hand side as a vector.
        vector = b.ndim == (A.ndim - 1 if _NUMPY_1 else 1)
        if b.ndim < (1 if vector else 2) or b.shape[-1 if vector else -2] != n:
            raise ValueError(f"Incompatible shapes for solve: {A.shape} and {b.shape}.")
        X = _solve(A, b[..., None] if vector else b)
        return X[..., 0] if vector else X


###############################################################################
# Array mixin class
###############################################################################


class LinalgFunctionMixin(FunctionMixin):
    """
    A mixin base class that overrides NumPy linear algebra functions to perform self.field arithmetic (+, -, *, /),
    using *only* explicit calculation.
    """

    _OVERRIDDEN_FUNCTIONS = {
        **FunctionMixin._OVERRIDDEN_FUNCTIONS,
        **{
            np.dot: "_dot",
            np.vdot: "_vdot",
            np.inner: "_inner",
            np.outer: "_outer",
            np.kron: "_kron",
            # np.tensordot: "_tensordot",
            np.linalg.det: "_det",
            np.linalg.matrix_rank: "_matrix_rank",
            np.linalg.solve: "_solve",
            np.linalg.inv: "_inv",
        },
    }

    _dot: Function
    _vdot: Function
    _inner: Function
    _outer: Function
    _kron: Function
    _det: Function
    _matrix_rank: Function
    _solve: Function
    _inv: Function

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        cls._dot = dot_jit(cls)
        cls._vdot = vdot_jit(cls)
        cls._inner = inner_jit(cls)
        cls._outer = outer_jit(cls)
        cls._kron = kron_jit(cls)
        cls._det = det_jit(cls)
        cls._matrix_rank = matrix_rank_jit(cls)
        cls._solve = solve_jit(cls)
        cls._inv = inv_jit(cls)
