"""
Linear algebra operations on algebraic arrays.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Type

import numba
import numpy as np
from numba import int64

from .._helper import verify_isinstance
from ._function import Function
from ._meta import ArrayMeta

if TYPE_CHECKING:
    from ._array import Array


def _check_square(A: Array) -> int:
    if A.ndim < 2 or A.shape[-2] != A.shape[-1]:
        raise np.linalg.LinAlgError(f"Argument 'A' must be square, not {A.shape}.")
    return A.shape[-1]


def _write_product(result: Array, out, *, strict=False, core_dims=0, casting="same_kind") -> Array:
    """Write the reduced field result only after all input reads are complete."""
    if isinstance(out, tuple):
        (out,) = out
    if out is None:
        return result
    verify_isinstance(out, np.ndarray)
    if isinstance(type(out), ArrayMeta) and type(out) is not type(result):
        raise TypeError("The output must belong to the same field as the inputs.")
    if strict and (out.shape != result.shape or out.dtype != result.dtype or not out.flags.c_contiguous):
        raise ValueError("The dot output must have the result shape and dtype and be C-contiguous.")
    if core_dims and out.shape[-core_dims:] != result.shape[-core_dims:]:
        raise ValueError("The output matrix dimensions do not match the product.")
    np.copyto(out.view(np.ndarray), result.view(np.ndarray), casting=casting)
    return out


def _lapack_result_dtype(a: Array, b: Array) -> np.dtype:
    if np.object_ in (a.dtype, b.dtype):
        return np.dtype(object)
    return a.dtype if np.iinfo(a.dtype).max < np.iinfo(b.dtype).max else b.dtype


def _lapack_linalg(field: Type[Array], a: Array, b: Array, function, n_sum=None) -> Array:
    """
    In prime fields GF(p), it's much more efficient to use LAPACK/BLAS implementations of linear algebra
    and then reduce modulo p rather than compute manually.
    """
    assert field._is_prime_field

    return_dtype = _lapack_result_dtype(a, b)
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

    np.matmul is technically a NumPy ufunc, so this JIT function will be called from the Matmul operation.

    References:
        - https://numpy.org/doc/stable/reference/generated/numpy.matmul.html#numpy.matmul
    """

    def __call__(self, A: Array, B: Array, out=None, dtype=None, casting="same_kind") -> Array:
        verify_isinstance(A, self.field)
        verify_isinstance(B, self.field)
        if not (A.ndim >= 1 and B.ndim >= 1):
            raise ValueError(
                f"Operation 'matmul' requires both arrays have dimension at least 1, not {A.ndim}-D and {B.ndim}-D."
            )
        core_dims = int(A.ndim > 1) + int(B.ndim > 1)
        result_dtype = A.dtype if dtype is None else self.field._get_dtype(dtype)

        if self.field._is_prime_field:
            result = _lapack_linalg(self.field, A, B, np.matmul)
            if dtype is not None:
                result = result.astype(result_dtype, copy=False)
            return _write_product(result, out, core_dims=core_dims, casting=casting)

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
            C_flat = C_flat.astype(result_dtype)
        else:
            C_flat = self.resolve(mode)(A_flat.view(np.ndarray), B_flat.view(np.ndarray)).astype(
                result_dtype, copy=False
            )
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

        return _write_product(C, out, core_dims=core_dims, casting=casting)

    _SIGNATURE = numba.types.FunctionType(int64[:, :, :](int64[:, :, :], int64[:, :, :]))
    _PARALLEL = True

    def _make_implementation(self, mode):
        ADD = self.field._add.kernel.call_only(mode)
        MULTIPLY = self.field._multiply.kernel.call_only(mode)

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
