"""
Shared behavior for linear feedback shift registers.
"""

from __future__ import annotations

import numpy as np

from .._domains._function import KernelFunction
from .._fields import FieldArray
from .._helper import verify_isinstance
from .._polys import Poly
from ..typing import ArrayLike


class _LFSR:
    r"""
    A linear-feedback shift register base object.
    """

    _forward_kernel: type[KernelFunction]
    _backward_kernel: type[KernelFunction]

    def __init__(
        self,
        feedback_poly: Poly,
        state: ArrayLike | None = None,
    ) -> None:
        verify_isinstance(feedback_poly, Poly)
        if not feedback_poly.coeffs[-1] == 1:
            raise ValueError(f"Argument 'feedback_poly' must have a 0-th degree term of 1, not {feedback_poly}.")

        self._field = feedback_poly.field
        self._feedback_poly = feedback_poly
        self._characteristic_poly = feedback_poly.reverse()
        self._order = feedback_poly.degree
        self._taps = self._taps_from_characteristic_poly(self.characteristic_poly)

        if state is None:
            state = self.field.Ones(self.order)

        self._initial_state = self._verify_and_convert_state(state)
        self._state = self.initial_state.copy()

    @staticmethod
    def _taps_from_characteristic_poly(characteristic_poly: Poly) -> FieldArray:
        raise NotImplementedError

    def _verify_and_convert_state(self, state: ArrayLike) -> FieldArray:
        verify_isinstance(state, (tuple, list, np.ndarray, FieldArray))

        state = self.field(state)  # Coerce array-like object to field array

        if not state.size == self.order:
            raise ValueError(
                f"Argument 'state' must have size equal to the degree of the characteristic polynomial, "
                f"not {state.size} and {self.characteristic_poly.degree}."
            )

        return state

    def reset(self, state: ArrayLike | None = None) -> None:
        state = self.initial_state if state is None else state
        self._state = self._verify_and_convert_state(state)

    def step(self, steps: int = 1) -> FieldArray:
        verify_isinstance(steps, int)

        if steps == 0:
            return self.field([])

        if steps < 0 and self.characteristic_poly.coeffs[-1] == 0:
            raise ValueError(
                "Can only step the shift register backwards if the a_n tap is non-zero, "
                f"not c(x) = {self.characteristic_poly}."
            )

        kernel = self._forward_kernel if steps > 0 else self._backward_kernel
        y, state = kernel(self.field)(self.taps, self.state, abs(steps))
        self._state[:] = state[:]
        return y[0] if y.size == 1 else y

    @property
    def field(self) -> type[FieldArray]:
        return self._field

    @property
    def feedback_poly(self) -> Poly:
        return self._feedback_poly

    @property
    def characteristic_poly(self) -> Poly:
        return self._characteristic_poly

    @property
    def taps(self) -> FieldArray:
        return self._taps

    @property
    def order(self) -> int:
        return self._order

    @property
    def initial_state(self) -> FieldArray:
        return self._initial_state.copy()

    @property
    def state(self) -> FieldArray:
        return self._state.copy()
