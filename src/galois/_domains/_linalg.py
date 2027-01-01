"""
Shared matrix products using domain arithmetic or explicitly configured modular products.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numba
import numpy as np
from numba import int64

from .._helper import verify_isinstance
from . import _modular_linalg
from ._function import Function, KernelFunction
from ._meta import ArrayMeta

if TYPE_CHECKING:
    from ..typing import DTypeLike
    from ._array import Array
    from ._dispatch import ExecutionMode


def _check_square(A: Array) -> int:
    if A.ndim < 2 or A.shape[-2] != A.shape[-1]:
        raise np.linalg.LinAlgError(f"Argument 'A' must be square, not {A.shape}.")
    return A.shape[-1]


def _write_product(
    result: Array,
    out: np.ndarray | tuple[np.ndarray | None] | None,
    *,
    strict: bool = False,
    core_dims: int = 0,
    casting: str = "same_kind",
) -> np.ndarray:
    """
    Write the result only after all input reads are complete.
    """
    if isinstance(out, tuple):
        (out,) = out
    if out is None:
        return result
    verify_isinstance(out, np.ndarray)
    if isinstance(type(out), ArrayMeta) and type(out) is not type(result):
        raise TypeError("The output must belong to the same domain as the inputs.")
    if strict and (out.shape != result.shape or out.dtype != result.dtype or not out.flags.c_contiguous):
        raise ValueError("The dot output must have the result shape and dtype and be C-contiguous.")
    if core_dims and out.shape[-core_dims:] != result.shape[-core_dims:]:
        raise ValueError("The output matrix dimensions do not match the product.")
    np.copyto(out.view(np.ndarray), result.view(np.ndarray), casting=casting)
    return out


class _Product(Function):
    """
    Use domain arithmetic unless the domain explicitly selects integer reduction.
    """

    def __init__(self, domain: type[Array], *, modulus: int | None = None) -> None:
        super().__init__(domain)
        self.modulus = modulus


class Dot(_Product):
    """
    Computes the dot product of two arrays.

    References:
        - https://numpy.org/doc/stable/reference/generated/numpy.dot.html
    """

    def __call__(self, a: Array, b: Array, out: np.ndarray | None = None) -> np.ndarray:
        verify_isinstance(a, self.domain)
        verify_isinstance(b, self.domain)

        if self.modulus is not None:
            dot = _modular_linalg.product(a, b, np.dot, self.modulus)
        elif a.ndim == 0 or b.ndim <= 1:
            dot = np.inner(a, b)
        elif a.ndim == b.ndim == 2:
            dot = a @ b
        else:
            # Contract the last axis of a with the penultimate axis of b.
            dot = np.inner(a, b.swapaxes(-1, -2))

        return _write_product(dot, out, strict=True)


class VDot(_Product):
    """
    Computes the vector dot product of two arrays.

    References:
        - https://numpy.org/doc/stable/reference/generated/numpy.vdot.html
    """

    def __call__(self, a: Array, b: Array) -> Array:
        verify_isinstance(a, self.domain)
        verify_isinstance(b, self.domain)

        if self.modulus is not None:
            return _modular_linalg.product(a, b, np.vdot, self.modulus, n_sum=a.size)

        a = a.flatten()
        b = b.flatten().reshape(a.shape)  # This is done to mimic NumPy's error scenarios

        return np.sum(a * b, initial=0)


class Inner(_Product):
    """
    Computes the inner product of two arrays.

    References:
        - https://numpy.org/doc/stable/reference/generated/numpy.inner.html#numpy.inner
    """

    def __call__(self, a: Array, b: Array) -> Array:
        verify_isinstance(a, self.domain)
        verify_isinstance(b, self.domain)

        if self.modulus is not None:
            return _modular_linalg.product(a, b, np.inner, self.modulus)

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


class Outer(_Product):
    """
    Computes the outer product of two arrays.

    References:
        - https://numpy.org/doc/stable/reference/generated/numpy.outer.html#numpy.outer
    """

    def __call__(self, a: Array, b: Array, out: np.ndarray | None = None) -> np.ndarray:
        verify_isinstance(a, self.domain)
        verify_isinstance(b, self.domain)

        if self.modulus is not None:
            result = _modular_linalg.product(a, b, np.outer, self.modulus, n_sum=1)
        else:
            result = np.multiply.outer(a.ravel(), b.ravel())
        return _write_product(result, out)


class Kron(Function):
    """
    Computes the Kronecker product of two arrays.

    References:
        - https://numpy.org/doc/stable/reference/generated/numpy.kron.html
    """

    def __call__(self, a: Array, b: Array) -> Array:
        verify_isinstance(a, self.domain)
        verify_isinstance(b, self.domain)

        nd = max(a.ndim, b.ndim)
        a_shape = (1,) * (nd - a.ndim) + a.shape
        b_shape = (1,) * (nd - b.ndim) + b.shape

        a_shape_interleaved = tuple(value for pair in zip(a_shape, (1,) * nd) for value in pair)
        b_shape_interleaved = tuple(value for pair in zip((1,) * nd, b_shape) for value in pair)
        a = a.reshape(a_shape_interleaved)
        b = b.reshape(b_shape_interleaved)

        return (a * b).reshape(tuple(x * y for x, y in zip(a_shape, b_shape)))


class MatrixProduct(KernelFunction):
    """
    Computes the matrix multiplication of two matrices.

    The Matmul ufunc delegates here after validating the NumPy call.

    References:
        - https://numpy.org/doc/stable/reference/generated/numpy.matmul.html#numpy.matmul
    """

    def __init__(self, domain: type[Array], *, modulus: int | None = None) -> None:
        super().__init__(domain)
        self.modulus = modulus

    def result_dtype(self, a: Array, b: Array) -> np.dtype:
        if self.modulus is not None:
            return _modular_linalg.result_dtype(a, b)
        return a.dtype

    def __call__(
        self,
        A: Array,
        B: Array,
        out: np.ndarray | tuple[np.ndarray | None] | None = None,
        dtype: DTypeLike | None = None,
        casting: str = "same_kind",
    ) -> np.ndarray:
        verify_isinstance(A, self.domain)
        verify_isinstance(B, self.domain)
        if not (A.ndim >= 1 and B.ndim >= 1):
            raise ValueError(
                f"Operation 'matmul' requires both arrays have dimension at least 1, not {A.ndim}-D and {B.ndim}-D."
            )
        core_dims = int(A.ndim > 1) + int(B.ndim > 1)
        result_dtype = A.dtype if dtype is None else self.domain._get_dtype(dtype)

        if self.modulus is not None:
            result = _modular_linalg.product(A, B, np.matmul, self.modulus)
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

        mode = self.domain.ufunc_mode
        if mode != "python-calculate":
            C_flat = self.resolve(mode)(A_flat.astype(np.int64), B_flat.astype(np.int64))
            C_flat = C_flat.astype(result_dtype)
        else:
            C_flat = self.resolve(mode)(A_flat.view(np.ndarray), B_flat.view(np.ndarray)).astype(
                result_dtype, copy=False
            )
        C = C_flat.reshape(batch_shape + (M, N))
        C = self.domain._view(C)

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

    def _make_implementation(self, mode: ExecutionMode) -> Callable:
        ADD = self.domain._add.kernel.call_only(mode)
        MULTIPLY = self.domain._multiply.kernel.call_only(mode)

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
