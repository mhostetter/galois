"""
Galois linear feedback shift registers.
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
    from ._fibonacci import FLFSR


class GaloisLFSRStepForward(KernelFunction):
    """
    Steps the Galois LFSR `steps` forward.

    .. code-block:: text
        :caption: Galois LFSR Configuration

        +--------------+<-------------+<-------------+<-------------+
        |              |              |              |              |
        | -a_n         | -a_{n-1}     | -a_{n-2}     | -a_1         |
        | T[0]         | T[1]         | T[2]         | T[n-1]       |
        |  +--------+  v  +--------+  v              v  +--------+  |
        +->|  S[0]  |--+->|  S[1]  |--+---  ...   ---+->| S[n-1] |--+--> y[t]
           +--------+     +--------+                    +--------+
                                                          y[t+1]

    Arguments:
        taps: The set of taps T = [-a_n, -a_{n-1}, ..., -a_2, -a_1].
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
                f = state[n - 1]  # The feedback value
                y[i] = f  # The output

                if f == 0:
                    state[1:] = state[0:-1]
                    state[0] = 0
                else:
                    for j in range(n - 1, 0, -1):
                        state[j] = ADD(state[j - 1], MULTIPLY(f, taps[j]))
                    state[0] = MULTIPLY(f, taps[0])

            return y

        return implementation


class GaloisLFSRStepBackward(KernelFunction):
    """
    Steps the Galois LFSR `steps` backward.

    .. code-block:: text
        :caption: Galois LFSR Configuration

        +--------------+<-------------+<-------------+<-------------+
        |              |              |              |              |
        | -a_n         | -a_{n-1}     | -a_{n-2}     | -a_1         |
        | T[0]         | T[1]         | T[2]         | T[n-1]       |
        |  +--------+  v  +--------+  v              v  +--------+  |
        +->|  S[0]  |--+->|  S[1]  |--+---  ...   ---+->| S[n-1] |--+--> y[t]
           +--------+     +--------+                    +--------+
                                                          y[t+1]

    Arguments:
        taps: The set of taps T = [-a_n, -a_{n-1}, ..., -a_2, -a_1].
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
                f = MULTIPLY(state[0], RECIPROCAL(taps[0]))  # The feedback value

                for j in range(0, n - 1):
                    state[j] = SUBTRACT(state[j + 1], MULTIPLY(f, taps[j + 1]))

                state[n - 1] = f
                y[i] = f  # The output

            return y

        return implementation


@export
class GLFSR(_LFSR):
    r"""
    A Galois linear-feedback shift register (LFSR).

    Notes:
        A Galois LFSR is defined by its feedback (connection) polynomial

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

        In the Galois configuration, the shift register is arranged so that its taps implement the recurrence
        directly. The taps are simply the feedback coefficients $[-a_n, -a_{n-1}, \dots, -a_1]$ in a fixed left-to-right
        order that matches the chosen shift direction.

        .. container:: lfsr-diagram

            .. image:: /figures/glfsr.svg
                :alt: Galois LFSR shifting right with the output fed back through a multiplier at each stage.

        The shift register taps $T$ are defined left-to-right as $T = [T_0, T_1, \dots, T_{n-2}, T_{n-1}]$.
        The state vector $S$ is also defined left-to-right as $S = [S_0, S_1, \dots, S_{n-2}, S_{n-1}]$.

    References:
        - Gardner, D. 2019. “Applications of the Galois Model LFSR in Cryptography”. figshare.
          https://hdl.handle.net/2134/21932.

    See Also:
        berlekamp_massey

    Examples:
        .. md-tab-set::

            .. md-tab-item:: GF(2)

                Create a Galois LFSR from a degree-4 primitive characteristic polynomial over $\mathrm{GF}(2)$.

                .. ipython:: python

                    feedback_poly = galois.primitive_poly(2, 4).reverse(); feedback_poly
                    lfsr = galois.GLFSR(feedback_poly)
                    print(lfsr)

                Step the Galois LFSR and produce 10 output symbols.

                .. ipython:: python

                    lfsr.state
                    lfsr.step(10)
                    lfsr.state

            .. md-tab-item:: GF(p)

                Create a Galois LFSR from a degree-4 primitive characteristic polynomial over
                $\mathrm{GF}(7)$.

                .. ipython:: python

                    feedback_poly = galois.primitive_poly(7, 4).reverse(); feedback_poly
                    lfsr = galois.GLFSR(feedback_poly)
                    print(lfsr)

                Step the Galois LFSR and produce 10 output symbols.

                .. ipython:: python

                    lfsr.state
                    lfsr.step(10)
                    lfsr.state

            .. md-tab-item:: GF(2^m)

                Create a Galois LFSR from a degree-4 primitive characteristic polynomial over
                $\mathrm{GF}(2^3)$.

                .. ipython:: python

                    feedback_poly = galois.primitive_poly(2**3, 4).reverse(); feedback_poly
                    lfsr = galois.GLFSR(feedback_poly)
                    print(lfsr)

                Step the Galois LFSR and produce 10 output symbols.

                .. ipython:: python

                    lfsr.state
                    lfsr.step(10)
                    lfsr.state

            .. md-tab-item:: GF(p^m)

                Create a Galois LFSR from a degree-4 primitive characteristic polynomial over
                $\mathrm{GF}(3^3)$.

                .. ipython:: python

                    feedback_poly = galois.primitive_poly(3**3, 4).reverse(); feedback_poly
                    lfsr = galois.GLFSR(feedback_poly)
                    print(lfsr)

                Step the Galois LFSR and produce 10 output symbols.

                .. ipython:: python

                    lfsr.state
                    lfsr.step(10)
                    lfsr.state

    Group:
        linear-sequences
    """

    _forward_kernel = GaloisLFSRStepForward
    _backward_kernel = GaloisLFSRStepBackward

    @staticmethod
    def _taps_from_characteristic_poly(characteristic_poly: Poly) -> FieldArray:
        return -characteristic_poly.coeffs[1:][::-1]

    def __init__(
        self,
        feedback_poly: Poly,
        state: ArrayLike | None = None,
    ) -> None:
        r"""
        Constructs a Galois LFSR from its feedback polynomial $f(x)$.

        Arguments:
            feedback_poly: The feedback polynomial $f(x) = 1 + a_1 x + a_2 x^2 + \dots + a_{n} x^{n}$.
            state: The initial state vector $S = [S_0, S_1, \dots, S_{n-2}, S_{n-1}]$. The default is `None`
                which corresponds to all ones.

        See Also:
            irreducible_poly, primitive_poly

        Notes:
            A Galois LFSR may be constructed from its characteristic polynomial $c(x)$ by passing in its
            reciprocal as the feedback polynomial. This is because $f(x) = x^n c(x^{-1})$.
        """
        super().__init__(feedback_poly, state=state)

    @classmethod
    def Taps(cls, taps: FieldArray, state: ArrayLike | None = None) -> Self:
        r"""
        Constructs a Galois LFSR from its taps $T = [-a_n, \dots, -a_2, -a_1]$.

        Arguments:
            taps: The shift register taps $T = [-a_n, \dots, -a_2, -a_1]$.
            state: The initial state vector $S = [S_0, S_1, \dots, S_{n-2}, S_{n-1}]$. The default is `None`
                which corresponds to all ones.

        Returns:
            A Galois LFSR with taps $T = [-a_n, \dots, -a_2, -a_1]$.

        Examples:
            .. ipython:: python

                characteristic_poly = galois.primitive_poly(7, 4); characteristic_poly
                taps = -characteristic_poly.coeffs[1:]; taps
                lfsr = galois.GLFSR.Taps(taps)
                print(lfsr)
        """
        verify_isinstance(taps, FieldArray)
        feedback_poly = Poly(np.append(1, -taps)).reverse()
        return cls(feedback_poly, state=state)

    def __repr__(self) -> str:
        """
        A terse representation of the Galois LFSR.

        Examples:
            .. ipython:: python

                feedback_poly = galois.primitive_poly(7, 4).reverse(); feedback_poly
                lfsr = galois.GLFSR(feedback_poly)
                lfsr
        """
        with printoptions(coeffs="asc"):
            return f"<Galois LFSR: f(x) = {self.feedback_poly} over {self.field.name}>"

    def __str__(self) -> str:
        """
        A formatted string of relevant properties of the Galois LFSR.

        Examples:
            .. ipython:: python

                feedback_poly = galois.primitive_poly(7, 4).reverse(); feedback_poly
                lfsr = galois.GLFSR(feedback_poly)
                print(lfsr)
        """
        string = "Galois LFSR:"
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
        Resets the Galois LFSR state to the specified state.

        Arguments:
            state: The state vector $S = [S_0, S_1, \dots, S_{n-2}, S_{n-1}]$. The default is `None` which
                corresponds to the initial state.

        Examples:
            Step the Galois LFSR 10 steps to modify its state.

            .. ipython:: python

                feedback_poly = galois.primitive_poly(7, 4).reverse(); feedback_poly
                lfsr = galois.GLFSR(feedback_poly); lfsr
                lfsr.state
                lfsr.step(10)
                lfsr.state

            Reset the Galois LFSR state.

            .. ipython:: python

                lfsr.reset()
                lfsr.state

            Create an Galois LFSR and view its initial state.

            .. ipython:: python

                feedback_poly = galois.primitive_poly(7, 4).reverse(); feedback_poly
                lfsr = galois.GLFSR(feedback_poly); lfsr
                lfsr.state

            Reset the Galois LFSR state to a new state.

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
                Galois LFSR will step backwards.

        Returns:
            An array of output symbols of type :attr:`field` with size `abs(steps)`.

        Examples:
            Step the Galois LFSR one output at a time.

            .. ipython:: python

                feedback_poly = galois.primitive_poly(7, 4).reverse(); feedback_poly
                lfsr = galois.GLFSR(feedback_poly, state=[1, 2, 3, 4]); lfsr
                lfsr.state, lfsr.step()
                lfsr.state, lfsr.step()
                lfsr.state, lfsr.step()
                lfsr.state, lfsr.step()
                lfsr.state, lfsr.step()
                # Ending state
                lfsr.state

            Step the Galois LFSR 5 steps in one call. This is more efficient than iterating one output at a time.

            .. ipython:: python

                feedback_poly = galois.primitive_poly(7, 4).reverse(); feedback_poly
                lfsr = galois.GLFSR(feedback_poly, state=[1, 2, 3, 4]); lfsr
                lfsr.state
                lfsr.step(5)
                # Ending state
                lfsr.state

            Step the Galois LFSR 5 steps backward. Notice the output sequence is the reverse of the original sequence.
            Also notice the ending state is the same as the initial state.

            .. ipython:: python

                lfsr.step(-5)
                lfsr.state
        """
        return super().step(steps)

    def to_fibonacci_lfsr(self) -> FLFSR:
        r"""
        Converts the Galois LFSR to a Fibonacci LFSR that produces the same output.

        Returns:
            An equivalent Fibonacci LFSR.

        Notes:
            To construct an equivalent Fibonacci LFSR, we use the fact that a Fibonacci LFSR with
            feedback polynomial $f(x)$ and initial state

            $$S = [y[n-1], \dots, y[1], y[0]]$$

            will produce the sequence $y[0], y[1], \dots, y[n-1], \dots$.

            This method therefore:

            1. Takes the next $n$ outputs $y[0], \dots, y[n-1]$ of the Galois LFSR.
            2. Forms the Fibonacci initial state $S = [y[n-1], \dots, y[0]]$.
            3. Constructs a Fibonacci LFSR with the same feedback polynomial $f(x)$ and state $S$.

            The Galois LFSR is stepped forward $n$ times to obtain these outputs and then stepped
            backward $n$ times, so its state is unchanged.

        Examples:
            Create a Galois LFSR with a given initial state.

            .. ipython:: python

                feedback_poly = galois.primitive_poly(7, 4).reverse(); feedback_poly
                galois_lfsr = galois.GLFSR(feedback_poly, state=[1, 2, 3, 4])
                print(galois_lfsr)

            Convert the Galois LFSR to an equivalent Fibonacci LFSR. Notice the initial state is different.

            .. ipython:: python

                fibonacci_lfsr = galois_lfsr.to_fibonacci_lfsr()
                print(fibonacci_lfsr)

            Step both LFSRs and see that their output sequences are identical.

            .. ipython:: python

                galois_lfsr.step(10)
                fibonacci_lfsr.step(10)
        """
        from ._fibonacci import FLFSR  # noqa: PLC0415 - Avoid a circular import.

        output = self.step(self.order)
        state = output[::-1]
        self.step(-self.order)

        # Create a new object so the initial state is set properly
        return FLFSR(self.feedback_poly, state=state)

    @property
    def field(self) -> type[FieldArray]:
        """
        The :class:`~galois.FieldArray` subclass for the finite field that defines the linear arithmetic.

        Examples:
            .. ipython:: python

                feedback_poly = galois.primitive_poly(7, 4).reverse(); feedback_poly
                lfsr = galois.GLFSR(feedback_poly); lfsr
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
                lfsr = galois.GLFSR(feedback_poly); lfsr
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
                lfsr = galois.GLFSR(feedback_poly); lfsr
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
        The shift register taps $T = [-a_n, \dots, -a_2, -a_1]$. The taps of the shift register define
        the linear recurrence relation.

        Examples:
            .. ipython:: python

                characteristic_poly = galois.primitive_poly(7, 4); characteristic_poly
                taps = -characteristic_poly.coeffs[1:]; taps
                lfsr = galois.GLFSR.Taps(taps)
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
                lfsr = galois.GLFSR(feedback_poly, state=[1, 2, 3, 4]); lfsr
                lfsr.initial_state

            The initial state is unaffected as the Galois LFSR is stepped.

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
                lfsr = galois.GLFSR(feedback_poly, state=[1, 2, 3, 4]); lfsr
                lfsr.state

            The current state is modified as the Galois LFSR is stepped.

            .. ipython:: python

                lfsr.step(10)
                lfsr.state

        Group:
            State

        Order:
            62
        """
        return super().state
