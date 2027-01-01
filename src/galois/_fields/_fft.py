"""
Finite-field discrete Fourier transforms.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Hashable
from typing import TYPE_CHECKING

import numba
import numpy as np
import numpy.typing as npt
from numba import int64

from .._domains._function import KernelFunction
from .._helper import verify_isinstance
from .._prime import factors as _factors

if TYPE_CHECKING:
    from .._domains._dispatch import ExecutionMode
    from ._array import FieldArray


class FFT(KernelFunction):
    """
    Compute the discrete Fourier transform over the field.
    """

    _direction = "forward"

    def __call__(self, x: FieldArray, n: int | None = None, axis: int = -1, norm: str | None = None) -> FieldArray:
        verify_isinstance(x, self.domain)
        norm = "backward" if norm is None else norm
        if not axis == -1:
            raise ValueError("The FFT is only implemented on 1-D arrays.")
        if not norm in ["forward", "backward"]:
            raise ValueError("DFT normalization can only be applied to the forward or backward transform, not 'ortho'.")
        dtype = x.dtype

        if n is None:
            n = x.size
        elif n < x.size:
            x = x[:n]
        elif n > x.size:
            x = np.append(x, self.domain.Zeros(n - x.size))

        # The inverse uses the reciprocal root and shares the forward kernel.
        omega = self.domain.primitive_root_of_unity(n)
        if self._direction == "backward":
            omega = omega**-1
        factors = self._prime_factors(n)

        # Both branches copy the input because the mixed-radix stages reuse it as a work buffer.
        mode = self.domain.ufunc_mode
        if mode != "python-calculate":
            y = self.resolve(mode)(x.astype(np.int64), np.int64(omega), factors)
            y = y.astype(dtype)
        else:
            y = self.resolve(mode)(x.view(np.ndarray).copy(), int(omega), factors)
        y = self.domain._view(y)

        # Divide by n in the selected direction so that IDFT(DFT(x)) = x.
        if self._direction == norm:
            y /= self.domain(n % self.domain.characteristic)

        return y

    @staticmethod
    @functools.lru_cache(None)
    def _prime_factors(length: int) -> npt.NDArray[np.int64]:
        """
        Returns the prime factors of `length` with multiplicity, e.g. 176 → (2,2,2,2,11).
        """
        if length == 1:
            factors = []
        else:
            primes, multiplicities = _factors(length)
            factors = [prime for prime, multiplicity in zip(primes, multiplicities) for _ in range(multiplicity)]

        factors = np.array(factors, dtype=np.int64)
        factors.flags.writeable = False  # Make it read-only for safety, since we will reuse it

        return factors

    _SIGNATURE = numba.types.FunctionType(
        int64[:](
            int64[:],
            int64,
            numba.types.Array(int64, 1, "C", readonly=True),  # Tell Numba that this is a read-only array
        )
    )

    def _make_implementation(self, mode: ExecutionMode) -> Callable:
        ADD = self.domain._add.kernel.call_only(mode)
        SUBTRACT = self.domain._subtract.kernel.call_only(mode)
        MULTIPLY = self.domain._multiply.kernel.call_only(mode)
        POWER = self.domain._power.kernel.call_only(mode)

        def implementation(array, omega, factors):
            """
            Compute the (mixed-radix) FFT of `array` using an iterative Cooley-Tukey style algorithm.

            This routine is written to operate over an abstract algebraic domain (finite fields, rings, etc.)
            by using the primitive operations `ADD/SUBTRACT/MULTIPLY/POWER` instead of Python arithmetic.

            Arguments:
                array:
                    1-D input of length N.
                omega:
                    A primitive N-th root of unity in the domain (so omega**N = 1, and no smaller positive
                    power equals 1).
                factors:
                    A factorization of N into small radices (e.g., for N = 2**k, factors = [2, 2, ..., 2]).
                    The algorithm consumes these radices from the end (reverse order), which matches the
                    indexing/layout used in the referenced implementation.

            Returns:
                The FFT of the input, same shape/dtype as `array` (1-D).

            Notes:
                The algorithm proceeds in stages. At each stage with radix `r`:

                    - We assume we already have many independent FFTs of length `m` (initially m = 1).
                    - We "stitch" groups of `r` such FFTs together to form FFTs of length `m*r`.

                Let:
                    N = len(array)
                    r = radix for this stage
                    m = current block length (FFT size already computed per block)
                    q = N / (m*r) = number of blocks after grouping

                We view the data as 3-D to make the grouping explicit:

                    in_view  has shape (r, q, m)
                    out_view has shape (q, r, m)

                For each fixed (qi, b) pair we combine `r` values:

                    x_k = in_view[k, qi, b],   k = 0..r-1

                into `r` outputs stored as:

                    out_view[qi, f, b],        f = 0..r-1

                The combination uses twiddle factors derived from omega. In this implementation,
                the twiddle “step” for the stage is:

                    twiddle_step = omega^( N / (m*r) ) = omega^q

                and a running twiddle value `twiddle` is updated by multiplying by `twiddle_step` in the same
                order as the original reference implementation.

            References:
                - https://dsp-book.narod.ru/FFTBB/0270_PDF_C15.pdf
            """
            # Ensure a contiguous working buffer (important for predictable reshapes)
            in_buffer = np.ascontiguousarray(array)

            # Allocate the second buffer once and ping-pong between them each stage
            out_buffer = np.empty_like(in_buffer)

            N = in_buffer.size  # Total FFT size
            m = 1  # Size of FFT blocks already computed

            # The reference implementation consumes radices from the end.
            # (This affects how reshapes map onto the conceptual decomposition.)
            for index in range(len(factors)):
                # NOTE: Micro-optimization to iterate through factors in reversed order, ~index evaluates to -index-1.
                r = factors[~index]  # Current radix

                q = N // (m * r)  # Number of blocks at this stage
                # Invariant: N == m * r * q

                twiddle = 1  # Running twiddle factor (advances by omega^q each step)
                twiddle_step = POWER(omega, q)  # Twiddle step for this stage: omega^(N / (m*r)) = omega^q

                # Reinterpret the flat buffers as 3-D views to express the Cooley–Tukey grouping:
                #   in_view[k, qi, b]  : k-th subblock (0..r-1), within block qi, at offset b
                #   out_view[qi, f, b] : output f (0..r-1) for block qi, at offset b
                in_view = in_buffer.reshape((r, q, m))
                out_view = out_buffer.reshape((q, r, m))

                # Note:
                #     Although the twiddle factor mathematically depends only on the output index f
                #     (twiddle = omega^(q * f)), we advance it imperatively here to match the memory
                #     layout induced by the reshape (r, q, m) → (q, r, m). The update schedule is
                #     therefore tied to the loop nesting and must not be reordered.

                if r == 2:
                    # Radix-2 "butterfly":
                    #   y0 = x0 + twiddle * x1
                    #   y1 = x0 - twiddle * x1
                    #
                    # The running `twiddle` is advanced by `twiddle_step` in the same nested-loop
                    # order as the reference implementation.
                    for b in range(m):
                        for qi in range(q):
                            x0 = in_view[0, qi, b]
                            x1 = MULTIPLY(in_view[1, qi, b], twiddle)

                            out_view[qi, 0, b] = ADD(x0, x1)
                            out_view[qi, 1, b] = SUBTRACT(x0, x1)

                        twiddle = MULTIPLY(twiddle, twiddle_step)

                else:
                    # General radix-r combine.
                    #
                    # For each (qi, b) we have r inputs: x_0..x_{r-1}.
                    # Each output is computed by evaluating a polynomial in twiddle:
                    #
                    #   y = x_0 + x_1 * twiddle + x_2 * twiddle^2 + ... + x_{r-1} * twiddle^{r-1}
                    #
                    # This is evaluated using Horner's rule (minimizes multiplications):
                    #
                    #   (((x_{r-1} * twiddle + x_{r-2}) * twiddle + x_{r-3}) ... * twiddle + x_0)
                    #
                    # The running `twiddle` is advanced by `twiddle_step` in the same nested-loop
                    # order as the reference implementation.
                    for f in range(r):
                        for b in range(m):
                            for qi in range(q):
                                acc = in_view[r - 1, qi, b]
                                for k in range(r - 2, -1, -1):
                                    acc = ADD(MULTIPLY(acc, twiddle), in_view[k, qi, b])
                                out_view[qi, f, b] = acc

                            twiddle = MULTIPLY(twiddle, twiddle_step)

                # After this stage, block FFT size grows by `r`
                m *= r

                # Ping-pong buffers: next stage reads from what we just wrote
                in_buffer, out_buffer = out_buffer, in_buffer

            return in_buffer.ravel()

        return implementation


class IFFT(FFT):
    """
    Compute the inverse discrete Fourier transform over the field.
    """

    _direction = "backward"

    def _cache_key(self, mode: ExecutionMode) -> Hashable:
        # Direction only changes the root supplied by the Python wrapper.
        return FFT, mode
