"""
Fibonacci linear feedback shift registers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numba
import numpy as np
from numba import int64
from typing_extensions import Self

from .._domains._function import KernelFunction
from .._fields import FieldArray
from .._helper import export, verify_isinstance
from .._options import printoptions
from .._polys import Poly
from ..typing import ArrayLike
from ._base import _LFSR

if TYPE_CHECKING:
    from collections.abc import Callable

    from .._domains._dispatch import ExecutionMode
    from ._galois import GLFSR


class FibonacciLFSRStepForward(KernelFunction):
    """
    Steps the Fibonacci LFSR `steps` forward.

    .. code-block:: text
        :caption: Fibonacci LFSR Configuration

           y[t]
            +--------------+<-------------+<-------------+<-------------+
            |              ^              ^              ^              |
            |              | -a_1         | -a_2         | -a_{n-1}     | -a_n
            |              | T[0]         | T[1]         | T[n-2]       | T[n-1]
            |  +--------+  |  +--------+  |              |  +--------+  |
            +->|  S[0]  |--+->|  S[1]  |--+---  ...   ---+->| S[n-1] |--+--> y[t-n]
               +--------+     +--------+                    +--------+
                 y[t-1]         y[t-2]                        y[t-n]

    Arguments:
        taps: The set of taps T = [-a_1, -a_2, ..., -a_{n-1}, -a_n].
        state: The state vector [S_0, S_1, ..., S_{n-2}, S_{n-1}]. State will be modified in-place.
        steps: The number of output symbols to produce.

    Returns:
        The output sequence of size `steps`.
    """

    def __call__(self, taps: FieldArray, state: FieldArray, steps: int) -> tuple[FieldArray, np.ndarray]:
        mode = self.domain.ufunc_mode
        if mode != "python-calculate":
            state_ = state.astype(np.int64)  # NOTE: This will be modified
            y = self.resolve(mode)(taps.astype(np.int64), state_, steps)
            y = y.astype(state.dtype)
        else:
            state_ = state.view(np.ndarray)  # NOTE: This will be modified
            y = self.resolve(mode)(taps.view(np.ndarray), state_, steps)
        y = self.domain._view(y)

        return y, state_

    _SIGNATURE = numba.types.FunctionType(int64[:](int64[:], int64[:], int64))

    def _make_implementation(self, mode: ExecutionMode) -> Callable:
        ADD = self.domain._add.kernel.call_only(mode)
        MULTIPLY = self.domain._multiply.kernel.call_only(mode)

        def implementation(taps, state, steps):
            n = taps.size
            y = np.zeros(steps, dtype=state.dtype)  # The output array

            for i in range(steps):
                f = 0  # The feedback value
                for j in range(n):
                    f = ADD(f, MULTIPLY(state[j], taps[j]))

                y[i] = state[-1]  # Output is popped off the shift register
                state[1:] = state[0:-1]  # Shift state rightward
                state[0] = f  # Insert feedback value at leftmost position

            return y

        return implementation


class FibonacciLFSRStepBackward(KernelFunction):
    """
    Steps the Fibonacci LFSR `steps` backward.

    .. code-block:: text
        :caption: Fibonacci LFSR Configuration

           y[t]
            +--------------+<-------------+<-------------+<-------------+
            |              ^              ^              ^              |
            |              | -a_1         | -a_2         | -a_{n-1}     | -a_n
            |              | T[0]         | T[1]         | T[n-2]       | T[n-1]
            |  +--------+  |  +--------+  |              |  +--------+  |
            +->|  S[0]  |--+->|  S[1]  |--+---  ...   ---+->| S[n-1] |--+--> y[t-n]
               +--------+     +--------+                    +--------+
                 y[t-1]         y[t-2]                        y[t-n]

    Arguments:
        taps: The set of taps T = [-a_1, -a_2, ..., -a_{n-1}, -a_n].
        state: The state vector [S_0, S_1, ..., S_{n-2}, S_{n-1}]. State will be modified in-place.
        steps: The number of output symbols to produce.

    Returns:
        The output sequence of size `steps`.
    """

    def __call__(self, taps: FieldArray, state: FieldArray, steps: int) -> tuple[FieldArray, np.ndarray]:
        mode = self.domain.ufunc_mode
        if mode != "python-calculate":
            state_ = state.astype(np.int64)  # NOTE: This will be modified
            y = self.resolve(mode)(taps.astype(np.int64), state_, steps)
            y = y.astype(state.dtype)
        else:
            state_ = state.view(np.ndarray)  # NOTE: This will be modified
            y = self.resolve(mode)(taps.view(np.ndarray), state_, steps)
        y = self.domain._view(y)

        return y, state_

    _SIGNATURE = numba.types.FunctionType(int64[:](int64[:], int64[:], int64))

    def _make_implementation(self, mode: ExecutionMode) -> Callable:
        SUBTRACT = self.domain._subtract.kernel.call_only(mode)
        MULTIPLY = self.domain._multiply.kernel.call_only(mode)
        RECIPROCAL = self.domain._reciprocal.kernel.call_only(mode)

        def implementation(taps, state, steps):
            n = taps.size
            y = np.zeros(steps, dtype=state.dtype)  # The output array

            for i in range(steps):
                f = state[0]  # The feedback value
                state[0:-1] = state[1:]  # Shift state leftward

                s = f  # The unknown previous state value
                for j in range(n - 1):
                    s = SUBTRACT(s, MULTIPLY(state[j], taps[j]))
                s = MULTIPLY(s, RECIPROCAL(taps[n - 1]))

                y[i] = s  # The previous output was the last value in the shift register
                state[-1] = s  # Assign recovered state to the leftmost position

            return y

        return implementation


@export
class FLFSR(_LFSR):
    r"""
    A Fibonacci linear-feedback shift register (LFSR).

    Notes:
        A Fibonacci LFSR is defined by its feedback (connection) polynomial

        $$
        f(x) = 1 + a_1 x + a_2 x^2 + \dots + a_{n} x^{n},
        $$

        where $f(0) = 1$ and the degree $n$ equals the length of the shift register. The associated output sequence
        $y[t]$ satisfies the linear recurrence

        $$
        y[t] + a_1 y[t-1] + a_2 y[t-2] + \dots + a_{n} y[t-n] = 0.
        $$

        The characteristic polynomial of the sequence is the reciprocal of the feedback polynomial

        $$
        c(x) &= x^{n} + a_1 x^{n-1} + a_2 x^{n-2} + \dots + a_{n} \\
        &= x^{n} f(x^{-1}).
        $$

        In the Fibonacci configuration, the shift register is arranged so that its taps implement the recurrence
        directly. The taps are simply the feedback coefficients $[-a_1, -a_2, \dots, -a_n]$ in a fixed left-to-right
        order that matches the chosen shift direction.

        .. container:: lfsr-diagram

            .. image:: /figures/flfsr.svg
                :alt: Fibonacci LFSR shifting right and summing the weighted register values along the feedback path.

        The state vector is stored left-to-right as $S = [S_0, S_1, \dots, S_{n-1}]$.

    References:
        - Gardner, D. 2019. “Applications of the Galois Model LFSR in Cryptography”. figshare.
          https://hdl.handle.net/2134/21932.

    See Also:
        berlekamp_massey

    Examples:
        .. md-tab-set::

            .. md-tab-item:: GF(2)

                Create a Fibonacci LFSR from a degree-4 primitive characteristic polynomial over
                $\mathrm{GF}(2)$.

                .. ipython:: python

                    feedback_poly = galois.primitive_poly(2, 4).reverse(); feedback_poly
                    lfsr = galois.FLFSR(feedback_poly)
                    print(lfsr)

                Step the Fibonacci LFSR and produce 10 output symbols.

                .. ipython:: python

                    lfsr.state
                    lfsr.step(10)
                    lfsr.state

            .. md-tab-item:: GF(p)

                Create a Fibonacci LFSR from a degree-4 primitive characteristic polynomial over
                $\mathrm{GF}(7)$.

                .. ipython:: python

                    feedback_poly = galois.primitive_poly(7, 4).reverse(); feedback_poly
                    lfsr = galois.FLFSR(feedback_poly)
                    print(lfsr)

                Step the Fibonacci LFSR and produce 10 output symbols.

                .. ipython:: python

                    lfsr.state
                    lfsr.step(10)
                    lfsr.state

            .. md-tab-item:: GF(2^m)

                Create a Fibonacci LFSR from a degree-4 primitive characteristic polynomial over
                $\mathrm{GF}(2^3)$.

                .. ipython:: python

                    feedback_poly = galois.primitive_poly(2**3, 4).reverse(); feedback_poly
                    lfsr = galois.FLFSR(feedback_poly)
                    print(lfsr)

                Step the Fibonacci LFSR and produce 10 output symbols.

                .. ipython:: python

                    lfsr.state
                    lfsr.step(10)
                    lfsr.state

            .. md-tab-item:: GF(p^m)

                Create a Fibonacci LFSR from a degree-4 primitive characteristic polynomial over
                $\mathrm{GF}(3^3)$.

                .. ipython:: python

                    feedback_poly = galois.primitive_poly(3**3, 4).reverse(); feedback_poly
                    lfsr = galois.FLFSR(feedback_poly)
                    print(lfsr)

                Step the Fibonacci LFSR and produce 10 output symbols.

                .. ipython:: python

                    lfsr.state
                    lfsr.step(10)
                    lfsr.state

    Group:
        linear-sequences
    """

    _forward_kernel = FibonacciLFSRStepForward
    _backward_kernel = FibonacciLFSRStepBackward

    @staticmethod
    def _taps_from_characteristic_poly(characteristic_poly: Poly) -> FieldArray:
        return -characteristic_poly.coeffs[1:]

    def __init__(
        self,
        feedback_poly: Poly,
        state: ArrayLike | None = None,
    ) -> None:
        r"""
        Constructs a Fibonacci LFSR from its feedback polynomial $f(x)$.

        Arguments:
            feedback_poly: The feedback polynomial $f(x) = 1 + a_1 x + a_2 x^2 + \dots + a_{n} x^{n}$.
            state: The initial state vector $S = [S_0, S_1, \dots, S_{n-2}, S_{n-1}]$. The default is `None`
                which corresponds to all ones.

        See Also:
            irreducible_poly, primitive_poly

        Notes:
            A Fibonacci LFSR may be constructed from its characteristic polynomial $c(x)$ by passing in its
            reciprocal as the feedback polynomial. This is because $f(x) = x^n c(x^{-1})$.
        """
        super().__init__(feedback_poly, state=state)

    @classmethod
    def Taps(cls, taps: FieldArray, state: ArrayLike | None = None) -> Self:
        r"""
        Constructs a Fibonacci LFSR from its taps $T = [-a_1, -a_2, \dots, -a_n]$.

        Arguments:
            taps: The shift register taps $T = [-a_1, -a_2, \dots, -a_n]$.
            state: The initial state vector $S = [S_0, S_1, \dots, S_{n-2}, S_{n-1}]$. The default is `None`
                which corresponds to all ones.

        Returns:
            A Fibonacci LFSR with taps $T = [-a_1, -a_2, \dots, -a_n]$.

        Examples:
            .. ipython:: python

                characteristic_poly = galois.primitive_poly(7, 4); characteristic_poly
                taps = -characteristic_poly.coeffs[1:]; taps
                lfsr = galois.FLFSR.Taps(taps)
                print(lfsr)
        """
        verify_isinstance(taps, FieldArray)
        feedback_poly = Poly(np.append(1, -taps)[::-1])
        return cls(feedback_poly, state=state)

    def __repr__(self) -> str:
        """
        A terse representation of the Fibonacci LFSR.

        Examples:
            .. ipython:: python

                feedback_poly = galois.primitive_poly(7, 4).reverse(); feedback_poly
                lfsr = galois.FLFSR(feedback_poly)
                lfsr
        """
        with printoptions(coeffs="asc"):
            return f"<Fibonacci LFSR: f(x) = {self.feedback_poly} over {self.field.name}>"

    def __str__(self) -> str:
        """
        A formatted string of relevant properties of the Fibonacci LFSR.

        Examples:
            .. ipython:: python

                feedback_poly = galois.primitive_poly(7, 4).reverse(); feedback_poly
                lfsr = galois.FLFSR(feedback_poly)
                print(lfsr)
        """
        string = "Fibonacci LFSR:"
        string += f"\n  field: {self.field.name}"
        with printoptions(coeffs="asc"):
            string += f"\n  feedback_poly: {self.feedback_poly}"
        string += f"\n  characteristic_poly: {self.characteristic_poly}"
        string += f"\n  taps: {self.taps}"
        string += f"\n  order: {self.order}"
        string += f"\n  state: {self.state}"
        string += f"\n  initial_state: {self.initial_state}"

        return string

    def reset(self, state: ArrayLike | None = None) -> None:
        r"""
        Resets the Fibonacci LFSR state to the specified state.

        Arguments:
            state: The state vector $S = [S_0, S_1, \dots, S_{n-2}, S_{n-1}]$. The default is `None` which
                corresponds to the initial state.

        Examples:
            Step the Fibonacci LFSR 10 steps to modify its state.

            .. ipython:: python

                feedback_poly = galois.primitive_poly(7, 4).reverse(); feedback_poly
                lfsr = galois.FLFSR(feedback_poly); lfsr
                lfsr.state
                lfsr.step(10)
                lfsr.state

            Reset the Fibonacci LFSR state.

            .. ipython:: python

                lfsr.reset()
                lfsr.state

            Create an Fibonacci LFSR and view its initial state.

            .. ipython:: python

                feedback_poly = galois.primitive_poly(7, 4).reverse(); feedback_poly
                lfsr = galois.FLFSR(feedback_poly); lfsr
                lfsr.state

            Reset the Fibonacci LFSR state to a new state.

            .. ipython:: python

                lfsr.reset([1, 2, 3, 4])
                lfsr.state
        """
        return super().reset(state)

    def step(self, steps: int = 1) -> FieldArray:
        """
        Produces the next `steps` output symbols.

        Arguments:
            steps: The direction and number of output symbols to produce. The default is 1. If negative, the
                Fibonacci LFSR will step backwards.

        Returns:
            An array of output symbols of type :attr:`field` with size `abs(steps)`.

        Examples:
            Step the Fibonacci LFSR one output at a time. Notice the first $n$ outputs of a Fibonacci LFSR are
            its state reversed.

            .. ipython:: python

                feedback_poly = galois.primitive_poly(7, 4).reverse(); feedback_poly
                lfsr = galois.FLFSR(feedback_poly, state=[1, 2, 3, 4]); lfsr
                lfsr.state, lfsr.step()
                lfsr.state, lfsr.step()
                lfsr.state, lfsr.step()
                lfsr.state, lfsr.step()
                lfsr.state, lfsr.step()
                # Ending state
                lfsr.state

            Step the Fibonacci LFSR 5 steps in one call. This is more efficient than iterating one output at a time.

            .. ipython:: python

                feedback_poly = galois.primitive_poly(7, 4).reverse(); feedback_poly
                lfsr = galois.FLFSR(feedback_poly, state=[1, 2, 3, 4]); lfsr
                lfsr.state
                lfsr.step(5)
                # Ending state
                lfsr.state

            Step the Fibonacci LFSR 5 steps backward. Notice the output sequence is the reverse of the original
            sequence. Also notice the ending state is the same as the initial state.

            .. ipython:: python

                lfsr.step(-5)
                lfsr.state
        """
        return super().step(steps)

    def to_galois_lfsr(self) -> GLFSR:
        r"""
        Converts the Fibonacci LFSR to a Galois LFSR that produces the same output sequence.

        Returns:
            An equivalent Galois LFSR.

        Notes:
            Let $Y(x)$ be the polynomial formed from the next $n$ outputs of the Fibonacci LFSR,
            where $n$ is the order.

            $$Y(x) = y[0] x^{n-1} + y[1] x^{n-2} + \dots + y[n-1]$$

            Here we take $y[0], ..., y[n-1]$ to be the next $n$ outputs, which in this implementation are exactly the
            current state reversed.

            Let $P(x)$ be the characteristic polynomial of the LFSR. In the Galois model, the state polynomial
            $G(x)$ represents the element

            $$G(x) = g_0 + g_1 x + \dots + g_{n-1} x^{n-1} \in \mathrm{GF}(q)[x] / (P(x)),$$

            and one clock of the LFSR corresponds to multiplication by $x$ modulo $P(x)$.
            Write $\operatorname{quo}(A, B)$ for the quotient in polynomial division of $A$ by $B$.

            $$G_{t+1}(x) = x G_t(x) \bmod P(x)$$

            $$y[t] = \operatorname{quo}(x G_t(x), P(x))$$

            If we start from an initial Galois state $G_0(x)$ and clock $n$ times, we have

            $$x^n G_0(x) = Y(x) P(x) + G_n(x),$$

            where $\deg(G_n) < n$. Taking the polynomial quotient by $x^n$ and using
            $\operatorname{quo}(G_n(x), x^n) = 0$, we obtain

            $$G_0(x) = \operatorname{quo}(Y(x) P(x), x^n).$$

            This method constructs $Y(x)$ from the Fibonacci state, computes $G_0(x)$ from the formula above,
            and then uses the coefficients of $G_0(x)$ as the initial state of an equivalent Galois LFSR.

        Examples:
            Create a Fibonacci LFSR with a given initial state.

            .. ipython:: python

                feedback_poly = galois.primitive_poly(7, 4).reverse(); feedback_poly
                fibonacci_lfsr = galois.FLFSR(feedback_poly, state=[1, 2, 3, 4])
                print(fibonacci_lfsr)

            Convert the Fibonacci LFSR to an equivalent Galois LFSR. Notice the initial state is different.

            .. ipython:: python

                galois_lfsr = fibonacci_lfsr.to_galois_lfsr()
                print(galois_lfsr)

            Step both LFSRs and see that their output sequences are identical.

            .. ipython:: python

                fibonacci_lfsr.step(10)
                galois_lfsr.step(10)
        """
        from ._galois import GLFSR  # noqa: PLC0415 - Avoid a circular import.

        n = self.order

        # Y(x): output-block polynomial.
        # The Fibonacci state S = [S_0, ..., S_{n-1}] holds the next n outputs in *reverse* order: [y[n-1], ..., y[0]].
        # Reversing gives the coefficients [y[0], ..., y[n-1]] in descending order.
        Y = Poly(self.state[::-1])

        # P(x): characteristic polynomial of the LFSR.
        P = self.characteristic_poly

        # x: the monomial x in GF(q)[x].
        x = Poly([1, 0], field=self.field)

        # G_0(x) is the polynomial quotient of Y(x) P(x) by x^n.
        G0_poly = Y * P // (x**n)

        # Extract the first n coefficients of G_0(x) in ascending order:
        #   G_0(x) = g_0 + g_1 x + ... + g_{n-1} x^{n-1}.
        g0 = G0_poly.coefficients(n, order="asc")

        # Construct the equivalent Galois LFSR with feedback polynomial f(x)
        # (same feedback/connection polynomial) and initial state g0.
        return GLFSR(self.feedback_poly, state=g0)

    @property
    def field(self) -> type[FieldArray]:
        """
        The :class:`~galois.FieldArray` subclass for the finite field that defines the linear arithmetic.

        Examples:
            .. ipython:: python

                feedback_poly = galois.primitive_poly(7, 4).reverse(); feedback_poly
                lfsr = galois.FLFSR(feedback_poly); lfsr
                lfsr.field
        """
        return super().field

    @property
    def feedback_poly(self) -> Poly:
        r"""
        The feedback polynomial $f(x) = 1 + a_1 x + a_2 x^2 + \dots + a_{n} x^{n}$.

        Notes:
            The feedback polynomial is the reciprocal of the characteristic polynomial $f(x) = x^n c(x^{-1})$.

        Examples:
            .. ipython:: python

                feedback_poly = galois.primitive_poly(7, 4).reverse(); feedback_poly
                lfsr = galois.FLFSR(feedback_poly); lfsr
                lfsr.feedback_poly
                assert lfsr.feedback_poly == lfsr.characteristic_poly.reverse()

        Group:
            Polynomials

        Order:
            61
        """
        return super().feedback_poly

    @property
    def characteristic_poly(self) -> Poly:
        r"""
        The characteristic polynomial $c(x) = x^{n} + a_1 x^{n-1} + a_2 x^{n-2} + \dots + a_{n}$.

        Notes:
            The characteristic polynomial is the reciprocal of the feedback polynomial $c(x) = x^n f(x^{-1})$.

        Examples:
            .. ipython:: python

                feedback_poly = galois.primitive_poly(7, 4).reverse(); feedback_poly
                lfsr = galois.FLFSR(feedback_poly); lfsr
                lfsr.characteristic_poly
                assert lfsr.characteristic_poly == lfsr.feedback_poly.reverse()

        Group:
            Polynomials

        Order:
            61
        """
        return super().characteristic_poly

    @property
    def taps(self) -> FieldArray:
        r"""
        The shift register taps $T = [-a_1, -a_2, \dots, -a_{n-1}, -a_n]$. The taps of the shift register define
        the linear recurrence relation.

        Examples:
            .. ipython:: python

                characteristic_poly = galois.primitive_poly(7, 4); characteristic_poly
                taps = -characteristic_poly.coeffs[1:]; taps
                lfsr = galois.FLFSR.Taps(taps)
                print(lfsr)
        """
        return super().taps

    @property
    def order(self) -> int:
        """
        The order of the linear recurrence and linear recurrent sequence. The order of a sequence is defined by the
        degree of the connection, feedback, and characteristic polynomials that generate it.
        """
        return super().order

    @property
    def initial_state(self) -> FieldArray:
        r"""
        The initial state vector $S = [S_0, S_1, \dots, S_{n-2}, S_{n-1}]$.

        Examples:
            .. ipython:: python

                feedback_poly = galois.primitive_poly(7, 4).reverse(); feedback_poly
                lfsr = galois.FLFSR(feedback_poly, state=[1, 2, 3, 4]); lfsr
                lfsr.initial_state

            The initial state is unaffected as the Fibonacci LFSR is stepped.

            .. ipython:: python

                lfsr.step(10)
                lfsr.initial_state

        Group:
            State

        Order:
            62
        """
        return super().initial_state

    @property
    def state(self) -> FieldArray:
        r"""
        The current state vector $S = [S_0, S_1, \dots, S_{n-2}, S_{n-1}]$.

        Examples:
            .. ipython:: python

                feedback_poly = galois.primitive_poly(7, 4).reverse(); feedback_poly
                lfsr = galois.FLFSR(feedback_poly, state=[1, 2, 3, 4]); lfsr
                lfsr.state

            The current state is modified as the Fibonacci LFSR is stepped.

            .. ipython:: python

                lfsr.step(10)
                lfsr.state

        Group:
            State

        Order:
            62
        """
        return super().state
