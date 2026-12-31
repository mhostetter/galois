"""
A module containing polynomial arithmetic for polynomials with dense coefficients.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numba
import numpy as np
from numba import int64

from .._domains import Array
from .._domains._function import KernelFunction
from .._helper import verify_isinstance

if TYPE_CHECKING:
    from collections.abc import Callable

    from .._domains._dispatch import ExecutionMode


class Add(KernelFunction):
    """
    Computes polynomial addition of two polynomials.

    Algorithm:
        c(x) = a(x) + b(x)
    """

    def __call__(self, a: Array, b: Array) -> Array:
        verify_isinstance(a, self.domain)
        verify_isinstance(b, self.domain)
        assert a.ndim == 1 and b.ndim == 1
        dtype = a.dtype

        mode = self.domain.ufunc_mode
        if mode != "python-calculate":
            r = self.resolve(mode)(a.astype(np.int64), b.astype(np.int64))
            r = r.astype(dtype)
        else:
            r = self.resolve(mode)(a.view(np.ndarray), b.view(np.ndarray))
        r = self.domain._view(r)

        return r

    _SIGNATURE = numba.types.FunctionType(int64[:](int64[:], int64[:]))

    def _make_implementation(self, mode: ExecutionMode) -> Callable:
        ADD = self.domain._add.kernel.call_only(mode)

        def implementation(a, b):
            dtype = a.dtype
            c = np.zeros(max(a.size, b.size), dtype=dtype)
            c[-a.size :] = a
            c[-b.size :] = ADD(c[-b.size :], b)
            return c

        return implementation


def negative(a: Array) -> Array:
    """
    c(x) = -a(x)
    a(x) + -a(x) = 0
    """
    return -a


def subtract(a: Array, b: Array) -> Array:
    """
    c(x) = a(x) - b(x)
    """
    field = type(a)

    # c(x) = a(x) - b(x)
    c = field.Zeros(max(a.size, b.size))
    c[-a.size :] = a
    c[-b.size :] -= b

    return c


class Subtract(KernelFunction):
    """
    Computes polynomial subtraction of two polynomials.

    Algorithm:
        c(x) = a(x) - b(x)
    """

    def __call__(self, a: Array, b: Array) -> Array:
        verify_isinstance(a, self.domain)
        verify_isinstance(b, self.domain)
        assert a.ndim == 1 and b.ndim == 1
        dtype = a.dtype

        mode = self.domain.ufunc_mode
        if mode != "python-calculate":
            r = self.resolve(mode)(a.astype(np.int64), b.astype(np.int64))
            r = r.astype(dtype)
        else:
            r = self.resolve(mode)(a.view(np.ndarray), b.view(np.ndarray))
        r = self.domain._view(r)

        return r

    _SIGNATURE = numba.types.FunctionType(int64[:](int64[:], int64[:]))

    def _make_implementation(self, mode: ExecutionMode) -> Callable:
        SUBTRACT = self.domain._subtract.kernel.call_only(mode)

        def implementation(a, b):
            dtype = a.dtype
            c = np.zeros(max(a.size, b.size), dtype=dtype)
            c[-a.size :] = a
            c[-b.size :] = SUBTRACT(c[-b.size :], b)
            return c

        return implementation


def multiply(a: Array, b: Array) -> Array:
    """
    c(x) = a(x) * b(x)
    c(x) = a(x) * b = a(x) + ... + a(x)
    """
    # c(x) = a(x) * b(x)
    if a.ndim == 0 or b.ndim == 0:
        return a * b

    return np.convolve(a, b)


class Divmod(KernelFunction):
    """
    Computes polynomial division with remainder of two polynomials.

    Algorithm:
        a(x) = q(x)*b(x) + r(x)
    """

    def __call__(self, a: Array, b: Array) -> tuple[Array, Array]:
        verify_isinstance(a, self.domain)
        verify_isinstance(b, self.domain)

        a_degree = a.size - 1
        b_degree = b.size - 1

        # TODO: Merge all of this into `implementation()`
        if b_degree == 0:
            q, r = a // b, self.domain([0])
        elif a_degree == 0 and a[0] == 0:
            q, r = self.domain([0]), self.domain([0])
        elif a_degree < b_degree:
            q, r = self.domain([0]), a
        else:
            assert 1 <= a.ndim <= 2 and b.ndim == 1
            dtype = a.dtype
            a_1d = a.ndim == 1
            a = np.atleast_2d(a)
            # TODO: Do not support 2D -- it is no longer needed

            q_degree = a.shape[-1] - b.shape[-1]
            r_degree = b.shape[-1] - 1

            mode = self.domain.ufunc_mode
            if mode != "python-calculate":
                qr = self.resolve(mode)(a.astype(np.int64), b.astype(np.int64))
                qr = qr.astype(dtype)
            else:
                qr = self.resolve(mode)(a.view(np.ndarray), b.view(np.ndarray))
            qr = self.domain._view(qr)

            q = qr[:, 0 : q_degree + 1]
            r = qr[:, q_degree + 1 : q_degree + 1 + r_degree + 1]

            if a_1d:
                q = q.reshape(q.size)
                r = r.reshape(r.size)

        return q, r

    _SIGNATURE = numba.types.FunctionType(int64[:, :](int64[:, :], int64[:]))

    def _make_implementation(self, mode: ExecutionMode) -> Callable:
        SUBTRACT = self.domain._subtract.kernel.call_only(mode)
        MULTIPLY = self.domain._multiply.kernel.call_only(mode)
        RECIPROCAL = self.domain._reciprocal.kernel.call_only(mode)

        def implementation(a, b):
            assert a.ndim == 2 and b.ndim == 1
            assert a.shape[-1] >= b.shape[-1]

            q_degree = a.shape[1] - b.shape[-1]
            qr = a.copy()
            inv_lead = 1 if b[0] == 1 else RECIPROCAL(b[0])

            for k in range(a.shape[0]):
                for i in range(q_degree + 1):
                    if qr[k, i] > 0:
                        q = MULTIPLY(qr[k, i], inv_lead)
                        for j in range(1, b.size):
                            qr[k, i + j] = SUBTRACT(qr[k, i + j], MULTIPLY(q, b[j]))
                        qr[k, i] = q

            return qr

        return implementation


class FloorDivide(KernelFunction):
    """
    Computes polynomial division without remainder of two polynomials.

    Algorithm:
        a(x) = q(x)*b(x) + r(x)
    """

    def __call__(self, a: Array, b: Array) -> Array:
        verify_isinstance(a, self.domain)
        verify_isinstance(b, self.domain)
        assert a.ndim == 1 and b.ndim == 1
        dtype = a.dtype

        mode = self.domain.ufunc_mode
        if mode != "python-calculate":
            q = self.resolve(mode)(a.astype(np.int64), b.astype(np.int64))
            q = q.astype(dtype)
        else:
            q = self.resolve(mode)(a.view(np.ndarray), b.view(np.ndarray))
        q = self.domain._view(q)

        return q

    _SIGNATURE = numba.types.FunctionType(int64[:](int64[:], int64[:]))

    def _make_implementation(self, mode: ExecutionMode) -> Callable:
        SUBTRACT = self.domain._subtract.kernel.call_only(mode)
        MULTIPLY = self.domain._multiply.kernel.call_only(mode)
        RECIPROCAL = self.domain._reciprocal.kernel.call_only(mode)

        def implementation(a, b):
            if b.size == 1 and b[0] == 0:
                raise ZeroDivisionError("Cannot divide a polynomial by zero.")

            if a.size < b.size:
                return np.array([0], dtype=a.dtype)

            q_degree = a.size - b.size
            q = np.zeros(q_degree + 1, dtype=a.dtype)
            aa = a[0 : q_degree + 1].copy()
            inv_lead = 1 if b[0] == 1 else RECIPROCAL(b[0])

            for i in range(q_degree + 1):
                if aa[i] > 0:
                    q[i] = MULTIPLY(aa[i], inv_lead)
                    N = min(b.size, q_degree + 1 - i)  # We don't need to subtract in the "remainder" range
                    for j in range(1, N):
                        aa[i + j] = SUBTRACT(aa[i + j], MULTIPLY(q[i], b[j]))

            return q

        return implementation


class Remainder(KernelFunction):
    """
    Computes the modular division of two polynomials.

    Algorithm:
        a(x) = q(x)*b(x) + r(x)
    """

    def __call__(self, a: Array, b: Array) -> Array:
        verify_isinstance(a, self.domain)
        verify_isinstance(b, self.domain)
        assert a.ndim == 1 and b.ndim == 1
        dtype = a.dtype

        mode = self.domain.ufunc_mode
        if mode != "python-calculate":
            r = self.resolve(mode)(a.astype(np.int64), b.astype(np.int64))
            r = r.astype(dtype)
        else:
            r = self.resolve(mode)(a.view(np.ndarray), b.view(np.ndarray))
        r = self.domain._view(r)

        return r

    _SIGNATURE = numba.types.FunctionType(int64[:](int64[:], int64[:]))

    def _make_implementation(self, mode: ExecutionMode) -> Callable:
        PYTHON_CALCULATE = mode == "python-calculate"
        SUBTRACT = self.domain._subtract.kernel.call_only(mode)
        MULTIPLY = self.domain._multiply.kernel.call_only(mode)
        RECIPROCAL = self.domain._reciprocal.kernel.call_only(mode)

        def implementation(a, b):
            if b.size == 1 and b[0] == 0:
                raise ZeroDivisionError("Cannot divide a polynomial by zero.")

            if a.size < b.size:
                return a.copy()

            if b.size == 1:
                return np.array([0], dtype=a.dtype)

            q_degree = a.size - b.size
            r_degree = b.size - 1
            # Shift the remainder as we subtract each multiple of the divisor.
            r = a[:r_degree].copy()
            inv_lead = 1 if b[0] == 1 else RECIPROCAL(b[0])
            if PYTHON_CALCULATE:
                # Dispatch the Python ufuncs once per row instead of once per coefficient.
                for i in range(q_degree + 1):
                    lead = r[0]
                    r[:-1] = r[1:]
                    r[-1] = a[i + r_degree]
                    if lead != 0:
                        q = MULTIPLY(lead, inv_lead)
                        r[:] = SUBTRACT(r, MULTIPLY(q, b[1:]))
            else:
                # Fuse the shift and subtraction without temporary arrays in compiled code.
                for i in range(q_degree + 1):
                    if r[0] == 0:
                        for j in range(r_degree - 1):
                            r[j] = r[j + 1]
                        r[-1] = a[i + r_degree]
                    else:
                        q = MULTIPLY(r[0], inv_lead)
                        for j in range(r_degree - 1):
                            r[j] = SUBTRACT(r[j + 1], MULTIPLY(q, b[j + 1]))
                        r[-1] = SUBTRACT(a[i + r_degree], MULTIPLY(q, b[-1]))

            # Trim leading zeros to reduce computations in future calls
            if r.size > 1:
                idxs = np.nonzero(r)[0]
                if idxs.size > 0:
                    r = r[idxs[0] :]
                else:
                    r = r[-1:]

            return r

        return implementation


class Power(KernelFunction):
    """
    Performs modular exponentiation on the polynomial f(x).

    Algorithm:
        d(x) = a(x)^b % c(x)
    """

    def __call__(self, a: Array, b: int, c: Array | None = None) -> Array:
        verify_isinstance(a, self.domain)
        verify_isinstance(b, int)
        verify_isinstance(c, self.domain, optional=True)
        assert a.ndim == 1 and c.ndim == 1 if c is not None else True
        dtype = a.dtype

        # Scaling the modulus preserves remainders. Normalize once to avoid repeated inversions
        # in Python, but skip this work if the power cannot reach the degree of the modulus.
        if self.domain.ufunc_mode == "python-calculate" and c is not None and 0 < c.size - 1 <= (a.size - 1) * b:
            if c[0] != 1:
                c = c * np.reciprocal(c[0])

        # Convert the integer b into a vector of int64 [MSWord, ..., LSWord] so arbitrarily large exponents may be
        # passed into the JIT-compiled version. Each element of b_vec is a 63-bit word.
        b_vec = []  # Pop on LSWord -> MSWord
        while b >= 2**63:
            q, r = divmod(b, 2**63)
            b_vec.append(r)
            b = q
        b_vec.append(b)
        b_vec = np.array(b_vec[::-1], dtype=np.int64)  # Make vector MSWord -> LSWord

        mode = self.domain.ufunc_mode
        if mode != "python-calculate":
            c_ = np.array([], dtype=np.int64) if c is None else c.astype(np.int64)
            z = self.resolve(mode)(a.astype(np.int64), b_vec, c_)
            z = z.astype(dtype)
        else:
            c_ = np.array([], dtype=dtype) if c is None else c.view(np.ndarray)
            z = self.resolve(mode)(a.view(np.ndarray), b_vec, c_)
        z = self.domain._view(z)

        return z

    _SIGNATURE = numba.types.FunctionType(int64[:](int64[:], int64[:], int64[:]))

    def _make_implementation(self, mode: ExecutionMode) -> Callable:
        POLY_MULTIPLY = self.domain._convolve.resolve(mode)
        POLY_MOD = Remainder(self.domain).resolve(mode)

        def implementation(a, b_vec, c):
            """
            b is a vector of int64 [MSWord, ..., LSWord] so that arbitrarily large exponents may be passed
            """
            if b_vec.size == 1 and b_vec[0] == 0:
                return np.array([1], dtype=a.dtype)

            result_s = a.copy()  # The "squaring" part
            result_m = np.array([1], dtype=a.dtype)  # The "multiplicative" part

            # Loop from LSWord to MSWord
            for i in range(b_vec.size - 1, -1, -1):
                j = 0  # Bit counter -- make sure we iterate through 63 bits on all but the most-significant word
                while j < 63:
                    if i == 0 and b_vec[i] <= 1:
                        # This is the MSB and we already accounted for the most-significant bit -- can exit now
                        break

                    if b_vec[i] % 2 == 0:
                        result_s = POLY_MULTIPLY(result_s, result_s)
                        if c.size > 0:
                            result_s = POLY_MOD(result_s, c)
                        b_vec[i] //= 2
                        j += 1
                    else:
                        result_m = POLY_MULTIPLY(result_m, result_s)
                        if c.size > 0:
                            result_m = POLY_MOD(result_m, c)
                        b_vec[i] -= 1

            result = POLY_MULTIPLY(result_s, result_m)
            if c.size > 0:
                result = POLY_MOD(result, c)

            return result

        return implementation


class EvaluateElementwise(KernelFunction):
    """
    Evaluates the polynomial f(x) elementwise at xi.
    """

    def __call__(self, coeffs: Array, x: Array) -> Array:
        dtype = x.dtype
        shape = x.shape
        x = np.atleast_1d(x.flatten())

        mode = self.domain.ufunc_mode
        if mode != "python-calculate":
            y = self.resolve(mode)(coeffs.astype(np.int64), x.astype(np.int64))
            y = y.astype(dtype)
        else:
            y = self.resolve(mode)(coeffs.view(np.ndarray), x.view(np.ndarray))
        y = self.domain._view(y)
        y = y.reshape(shape)

        return y

    _SIGNATURE = numba.types.FunctionType(int64[:](int64[:], int64[:]))
    _PARALLEL = True

    def _make_implementation(self, mode: ExecutionMode) -> Callable:
        ADD = self.domain._add.kernel.call_only(mode)
        MULTIPLY = self.domain._multiply.kernel.call_only(mode)

        def implementation(coeffs, values):
            y = np.zeros(values.size, dtype=values.dtype)
            for i in numba.prange(values.size):
                y[i] = coeffs[0]
                for j in range(1, coeffs.size):
                    y[i] = ADD(coeffs[j], MULTIPLY(y[i], values[i]))

            return y

        return implementation


class Roots(KernelFunction):
    """
    Finds the roots of the polynomial f(x).
    """

    def __call__(self, nonzero_degrees: np.ndarray, nonzero_coeffs: Array) -> Array:
        verify_isinstance(nonzero_degrees, np.ndarray)
        verify_isinstance(nonzero_coeffs, self.domain)
        dtype = nonzero_coeffs.dtype

        mode = self.domain.ufunc_mode
        if mode != "python-calculate":
            roots = self.resolve(mode)(
                nonzero_degrees.astype(np.int64), nonzero_coeffs.astype(np.int64), int(self.domain.primitive_element)
            )[0, :]
            roots = roots.astype(dtype)
        else:
            roots = self.resolve(mode)(
                nonzero_degrees.view(np.ndarray), nonzero_coeffs.view(np.ndarray), int(self.domain.primitive_element)
            )[0, :]
        roots = self.domain._view(roots)
        idxs = np.argsort(roots)

        return roots[idxs]

    _SIGNATURE = numba.types.FunctionType(int64[:, :](int64[:], int64[:], int64))

    def _make_implementation(self, mode: ExecutionMode) -> Callable:
        ORDER = self.domain.order
        ADD = self.domain._add.kernel.call_only(mode)
        MULTIPLY = self.domain._multiply.kernel.call_only(mode)
        POWER = self.domain._power.kernel.call_only(mode)

        def implementation(nonzero_degrees, nonzero_coeffs, primitive_element):  # pragma: no cover
            N = nonzero_degrees.size
            lambda_vector = nonzero_coeffs.copy()
            alpha_vector = np.zeros(N, dtype=nonzero_coeffs.dtype)
            for i in range(N):
                alpha_vector[i] = POWER(primitive_element, nonzero_degrees[i])
            degree = np.max(nonzero_degrees)
            roots = []
            powers = []

            # Test if 0 is a root
            if nonzero_degrees[-1] != 0:
                roots.append(0)
                powers.append(
                    nonzero_degrees[-1]
                )  # 0 has multiplicity equal to the lowest degree of x that is non-zero

            # Test if 1 is a root
            _sum = 0
            for i in range(N):
                _sum = ADD(_sum, lambda_vector[i])
            if _sum == 0:
                roots.append(1)
                powers.append(0)

            # Test if the powers of alpha are roots
            for i in range(1, ORDER - 1):
                _sum = 0
                for j in range(N):
                    lambda_vector[j] = MULTIPLY(lambda_vector[j], alpha_vector[j])
                    _sum = ADD(_sum, lambda_vector[j])
                if _sum == 0:
                    root = POWER(primitive_element, i)
                    roots.append(root)
                    powers.append(i)
                if len(roots) == degree:
                    break

            return np.array([roots, powers])

        return implementation
