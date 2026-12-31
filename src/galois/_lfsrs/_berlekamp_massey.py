"""
The Berlekamp-Massey algorithm.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, overload

import numba
import numpy as np
from numba import int64
from typing_extensions import Literal

from .._domains._function import KernelFunction
from .._fields import FieldArray
from .._helper import export, verify_isinstance
from .._polys import Poly
from ._fibonacci import FLFSR
from ._galois import GLFSR

if TYPE_CHECKING:
    from collections.abc import Callable

    from .._domains._dispatch import ExecutionMode


@overload
def berlekamp_massey(sequence: FieldArray, output: Literal["characteristic"] = "characteristic") -> Poly: ...


@overload
def berlekamp_massey(sequence: FieldArray, output: Literal["connection"]) -> Poly: ...


@overload
def berlekamp_massey(sequence: FieldArray, output: Literal["fibonacci"]) -> FLFSR: ...


@overload
def berlekamp_massey(sequence: FieldArray, output: Literal["galois"]) -> GLFSR: ...


@export
def berlekamp_massey(sequence, output="characteristic"):
    r"""
    Finds the characteristic polynomial $c(x)$ of the input linear recurrent sequence using the
    Berlekamp-Massey algorithm.

    Arguments:
        sequence: A linear recurrent sequence $y$ in $\mathrm{GF}(p^m)$.
        output: The output object type.

            - `"characteristic"` (default): Returns the characteristic polynomial $c(x)$ that generates the linear
              recurrent sequence. This is equivalent to the minimal polynomial. The characteristic polynomial is the
              reciprocal of the connection polynomial, $c(x) = x^{n} C(x^{-1})$.
            - `"connection"`: Returns the connection polynomial $C(x)$ that generates the linear recurrent
              sequence. The connection polynomial is equivalent to the feedback polynomial $f(x)$ of an LFSR.
            - `"fibonacci"`: Returns a Fibonacci LFSR whose next $n$ outputs produce $y$.
            - `"galois"`: Returns a Galois LFSR whose next $n$ outputs produce $y$.

    Returns:
        The characteristic (minimal) polynomial $c(x)$, the connection polynomial $C(x)$, a Fibonacci LFSR,
        or a Galois LFSR, depending on the value of `output`.

    Notes:
        The characteristic polynomial of a linear recurrent sequence is defined as

        $$
        c(x) &= x^{n} + a_1 x^{n-1} + a_2 x^{n-2} + \dots + a_{n} \\
        &= x^{n} f(x^{-1}).
        $$

        The connection polynomial $C(x)$ is defined as

        $$
        C(x) &= 1 + a_1 x + a_2 x^2 + \dots + a_{n} x^{n} \\
        &= f(x) = x^{n} c(x^{-1}),
        $$

        where $C(0) = f(0) = 1$ and the degree $n$ equals the length of the shift register. The associated output
        sequence $y[t]$ satisfies the linear recurrence

        $$
        y[t] + a_1 y[t-1] + a_2 y[t-2] + \dots + a_{n} y[t-n] = 0.
        $$

        For a linear recurrent sequence with order $n$, at least $2n$ output symbols are required to determine the
        minimal polynomial.

    References:
        - Gardner, D. 2019. “Applications of the Galois Model LFSR in Cryptography”. https://hdl.handle.net/2134/21932.
        - Sachs, J. Linear Feedback Shift Registers for the Uninitiated, Part VI: Sing Along with the
          Berlekamp-Massey Algorithm. https://www.embeddedrelated.com/showarticle/1099.php
        - https://crypto.stanford.edu/~mironov/cs359/massey.pdf

    Examples:
        The sequence below is a degree-4 linear recurrent sequence over $\mathrm{GF}(7)$.

        .. ipython:: python

            GF = galois.GF(7)
            y = GF([5, 5, 1, 3, 1, 4, 6, 6, 5, 5])

        The characteristic polynomial is $c(x) = x^4 + x^2 + 3x + 5$ over $\mathrm{GF}(7)$.

        .. ipython:: python

            galois.berlekamp_massey(y)

        The connection (feedback) polynomial is $C(x) = 5x^4 + 3x^3 + x^2 + 1$ over $\mathrm{GF}(7)$.

        .. ipython:: python

            galois.berlekamp_massey(y, output="connection")

        Use the Berlekamp-Massey algorithm to return equivalent Fibonacci LFSR that reproduces the sequence.

        .. ipython:: python

            lfsr = galois.berlekamp_massey(y, output="fibonacci")
            print(lfsr)
            z = lfsr.step(y.size); z
            assert np.array_equal(y, z)

        Use the Berlekamp-Massey algorithm to return equivalent Galois LFSR that reproduces the sequence.

        .. ipython:: python

            lfsr = galois.berlekamp_massey(y, output="galois")
            print(lfsr)
            z = lfsr.step(y.size); z
            assert np.array_equal(y, z)

    Group:
        linear-sequences
    """
    verify_isinstance(sequence, FieldArray)
    verify_isinstance(output, str)
    if not sequence.ndim == 1:
        raise ValueError(f"Argument 'sequence' must be 1-D, not {sequence.ndim}-D.")
    if not output in ["characteristic", "connection", "fibonacci", "galois"]:
        raise ValueError(
            f"Argument 'output' must be in ['characteristic', 'connection', 'fibonacci', 'galois'], not {output!r}."
        )

    field = type(sequence)
    coeffs = BerlekampMassey(field)(sequence)  # Connection polynomial coefficients, degree-descending
    connection_poly = Poly(coeffs, field=field)
    L = coeffs.size - 1  # The linear complexity, which may exceed deg C(x)

    if output == "characteristic":
        # c(x) = x^L C(x^{-1}), which has degree exactly L
        return Poly(coeffs[::-1], field=field)
    if output == "connection":
        return connection_poly

    if connection_poly.degree != L:
        raise ValueError(
            f"The sequence has linear complexity {L}, but its connection polynomial {connection_poly} has degree "
            f"{connection_poly.degree} (a zero final tap), which cannot be represented as an LFSR."
        )

    # The first n outputs are the Fibonacci state reversed
    state = sequence[0 : connection_poly.degree][::-1]
    fibonacci_lfsr = FLFSR(connection_poly, state=state)
    if output == "fibonacci":
        return fibonacci_lfsr
    else:
        return fibonacci_lfsr.to_galois_lfsr()


class BerlekampMassey(KernelFunction):
    """
    Finds the connection polynomial C(x) (in degree-descending order) of the input linear recurrent sequence
    using the Berlekamp-Massey algorithm.
    """

    def __call__(self, sequence: FieldArray) -> FieldArray:
        mode = self.domain.ufunc_mode
        if mode != "python-calculate":
            coeffs = self.resolve(mode)(sequence.astype(np.int64))
            coeffs = coeffs.astype(sequence.dtype)
        else:
            coeffs = self.resolve(mode)(sequence.view(np.ndarray))
        coeffs = self.domain._view(coeffs)

        return coeffs

    _SIGNATURE = numba.types.FunctionType(int64[:](int64[:]))

    def _make_implementation(self, mode: ExecutionMode) -> Callable:
        ADD = self.domain._add.kernel.call_only(mode)
        SUBTRACT = self.domain._subtract.kernel.call_only(mode)
        MULTIPLY = self.domain._multiply.kernel.call_only(mode)
        RECIPROCAL = self.domain._reciprocal.kernel.call_only(mode)

        def implementation(sequence):  # pragma: no cover
            S = sequence  # The input sequence, S = S0 + S1*x + S2*x^2 + ...
            C = np.zeros(S.size + 1, dtype=S.dtype)  # Linear complexity can be as large as S.size
            C[0] = 1  # The current connection polynomial C(x) = 1
            B = np.zeros(S.size + 1, dtype=S.dtype)
            B[0] = 1  # The best connection polynomial B(x) = 1
            L = 0  # The current linear complexity
            m = 1  # The number of steps since last update
            b = 1  # The last discrepancy

            for n in range(0, S.size):
                d = 0  # The discrepancy at step n, d = Sn*1 + C1*Sn-1 + ... + CL*Sn-L
                for i in range(0, L + 1):
                    d = ADD(d, MULTIPLY(S[n - i], C[i]))

                if d == 0:
                    # The current C(x) is still valid, no update needed
                    m += 1
                else:
                    # The current recurrence fails, need to update C(x)
                    if 2 * L > n:
                        # There is room to adjust C(x) without increasing its degree
                        # Update C(x) := C(x) - d/b * x^m * B(x)
                        d_over_b = MULTIPLY(d, RECIPROCAL(b))
                        for i in range(m, S.size + 1):
                            C[i] = SUBTRACT(C[i], MULTIPLY(d_over_b, B[i - m]))

                        # fixed_d = 0
                        # for i in range(0, L + 1):
                        #     fixed_d = ADD(fixed_d, MULTIPLY(S[n - i], C[i]))
                        # assert fixed_d == 0, "Berlekamp-Massey algorithm failure: discrepancy should be zero after update."

                        m += 1
                    else:
                        # The current recurrence is too short. A longer recurrence is needed. Update L and B(x) = C(x).
                        T = C.copy()
                        d_over_b = MULTIPLY(d, RECIPROCAL(b))
                        for i in range(m, S.size + 1):
                            C[i] = SUBTRACT(C[i], MULTIPLY(d_over_b, B[i - m]))
                        L = n + 1 - L  # New new linear complexity
                        B = T.copy()
                        b = d  # Last discrepancy
                        m = 1  # Reset steps since last update

            # C is the connection polynomial C(x) = 1 + C1*x + C2*x^2 + ... + CL*x^L
            # NOTE: Do not trim trailing zeros. C_L may be 0 when the linear complexity L exceeds deg C(x)
            # (e.g. sequences with a transient prefix such as [1, 0, 0, ...]). The length L + 1 must be kept so
            # that the characteristic polynomial x^L C(1/x) has the correct degree L.
            C = C[: L + 1]

            return C[::-1]  # Return C(x) coefficients in degree-descending order (leading coefficient may be 0)

        return implementation
