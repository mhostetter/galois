"""
Lazy scalar arithmetic for NumPy operations and numerical functions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numba
import numpy as np
from typing_extensions import Literal

from ._dispatch import Dispatcher, ExecutionMode


@dataclass(frozen=True, eq=False)
class _Specialization:
    """
    Keep the selected factory and its cache identity together. Callable instances
    may be unhashable or compare equal even when they implement different arithmetic.
    """

    factory: Callable
    arity: Literal[1, 2]
    mode: ExecutionMode

    def __hash__(self):
        return hash((id(self.factory), self.arity, self.mode))

    def __eq__(self, other):
        return (
            isinstance(other, _Specialization)
            and self.factory is other.factory
            and self.arity == other.arity
            and self.mode == other.mode
        )


class ScalarKernel(Dispatcher):
    """
    Resolve native arithmetic or build a scalar ufunc with mode-bound dependencies.
    The owning domain fixes the arithmetic and isolates field-specific lookup tables.
    Within that cache only the factory, arity and effective mode affect the generated
    code. NumPy operation semantics are independent of this specialization.
    """

    def __init__(self, field, *, arity: Literal[1, 2], native=None, calculate=None, lookup=None):
        super().__init__(field)
        if arity not in (1, 2):
            raise ValueError("Scalar arithmetic requires an arity of one or two.")
        if native is not None and (calculate is not None or lookup is not None):
            raise ValueError("Native arithmetic cannot be combined with scalar factories.")
        if native is None and calculate is None:
            raise ValueError("Scalar arithmetic requires a calculation factory or a native ufunc.")

        self._native = native
        self._keys = {}
        if calculate is not None:
            for mode in ("python-calculate", "jit-calculate"):
                self._keys[mode] = _Specialization(calculate, arity, mode)
            if lookup is not None:
                self._keys["jit-lookup"] = _Specialization(lookup, arity, "jit-lookup")

    @property
    def native(self):
        return self._native

    @property
    def calculate(self):
        if self._native is None:
            return self._keys["jit-calculate"].factory
        return None

    def resolve(self, mode: ExecutionMode) -> Callable:
        if self._native is not None:
            return self._native
        # Normalize before Dispatcher selects both the cache owner and the key.
        if mode == "jit-lookup" and mode not in self._keys:
            mode = "jit-calculate"
        return super().resolve(mode)

    def call_only(self, mode: ExecutionMode) -> Callable:
        # Force Python integers for native ufunc calls in Python kernels (issue #358).
        if self._native is not None and mode == "python-calculate":
            return lambda *args, **kwargs: self._native(*args, **kwargs, dtype=np.object_)
        return self.resolve(mode)

    def _cache_key(self, mode: ExecutionMode) -> _Specialization:
        return self._keys[mode]

    def _make_kernel(self, mode: ExecutionMode) -> Callable:
        spec = self._keys[mode]
        scalar = spec.factory(self.field, mode)
        if mode == "python-calculate":
            return np.frompyfunc(scalar, spec.arity, 1)

        signature = "int64(int64)" if spec.arity == 1 else "int64(int64, int64)"
        cache = mode == "jit-calculate" and getattr(spec.factory, "_cache_on_disk", False)
        return numba.vectorize([signature], nopython=True, cache=cache)(scalar)
