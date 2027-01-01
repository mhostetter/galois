"""
Lazy scalar arithmetic for NumPy operations and numerical functions.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numba
import numpy as np
from typing_extensions import Literal

from ._dispatch import ExecutionMode, KernelDispatcher

if TYPE_CHECKING:
    from ._array import Array


def _cacheable(factory: Callable) -> Callable:
    """
    Mark self-contained scalar factories without wrapping them. Numba hashes
    closure values but cannot track all transitive dependencies.
    """
    factory._cache_on_disk = True
    return factory


@dataclass(frozen=True, eq=False)
class _Specialization:
    """
    Keep the selected factory and its cache identity together. Callable instances
    may be unhashable or compare equal even when they implement different arithmetic.
    """

    factory: Callable
    arity: Literal[1, 2]
    mode: ExecutionMode
    reorderable: bool = False
    _hash: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # Avoid constructing and hashing a new tuple on every warm resolution.
        object.__setattr__(self, "_hash", hash((id(self.factory), self.arity, self.mode, self.reorderable)))

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, _Specialization)
            and self.factory is other.factory
            and self.arity == other.arity
            and self.mode == other.mode
            and self.reorderable == other.reorderable
        )

    @property
    def signature(self) -> str:
        return "int64(int64)" if self.arity == 1 else "int64(int64, int64)"


class _ScalarCallable(KernelDispatcher):
    """
    Build scalar dependencies independently of vectorized ufuncs. Numba can
    discard exceptions raised inside a nested ufunc, but direct calls to an
    njit function propagate them to the enclosing kernel.
    """

    def __init__(self, domain: type[Array], keys: dict[ExecutionMode, _Specialization]) -> None:
        super().__init__(domain)
        self._keys = keys

    def _cache_key(self, mode: ExecutionMode) -> Hashable:
        return type(self), self._keys[mode]

    def _make_kernel(self, mode: ExecutionMode) -> Callable:
        spec = self._keys[mode]
        scalar = spec.factory(self.domain, mode)
        if mode == "python-calculate":
            return scalar
        # Compile before publication. Only the vectorized form uses the disk cache.
        return numba.njit(spec.signature)(scalar)


class ScalarKernel(KernelDispatcher):
    """
    Resolve native arithmetic or build a scalar ufunc with mode-bound dependencies.
    The owning domain fixes the arithmetic and isolates lookup tables.
    Within that cache only the factory, arity, effective mode and reorderability affect
    the generated ufunc. Other NumPy operation semantics are independent of this specialization.
    A reorderable ufunc may be reduced over more than one axis at once.
    """

    def __init__(
        self,
        domain: type[Array],
        *,
        arity: Literal[1, 2],
        native: np.ufunc | None = None,
        calculate: Callable | None = None,
        lookup: Callable | None = None,
        reorderable: bool = False,
    ) -> None:
        super().__init__(domain)
        if type(arity) is not int or arity not in (1, 2):
            raise ValueError("Scalar arithmetic requires an arity of one or two.")
        if native is not None and (calculate is not None or lookup is not None):
            raise ValueError("Native arithmetic cannot be combined with scalar factories.")
        if native is None and calculate is None:
            raise ValueError("Scalar arithmetic requires a calculation factory or a native ufunc.")

        if native is not None:
            if not isinstance(native, np.ufunc):
                raise TypeError("Native arithmetic requires a NumPy ufunc.")
            if native.nin != arity or native.nout != 1:
                raise ValueError("Native ufunc must match the scalar arity and have one output.")
        if native is None and (not callable(calculate) or (lookup is not None and not callable(lookup))):
            raise TypeError("Scalar factories must be callable.")

        self._native = native
        self._keys: dict[ExecutionMode, _Specialization] = {}
        if calculate is not None:
            for mode in ("python-calculate", "jit-calculate"):
                self._keys[mode] = _Specialization(calculate, arity, mode, reorderable)
            if lookup is not None:
                self._keys["jit-lookup"] = _Specialization(lookup, arity, "jit-lookup", reorderable)
            self._scalar = _ScalarCallable(domain, self._keys)

    @property
    def arity(self) -> Literal[1, 2]:
        return self._native.nin if self._native is not None else self._keys["jit-calculate"].arity

    @property
    def native(self) -> np.ufunc | None:
        return self._native

    @property
    def calculate(self) -> Callable | None:
        if self._native is None:
            return self._keys["jit-calculate"].factory
        return None

    @property
    def lookup(self) -> Callable | None:
        if "jit-lookup" in self._keys:
            return self._keys["jit-lookup"].factory
        return None

    def resolve(self, mode: ExecutionMode) -> Callable:
        """
        Resolve an explicit execution mode without changing the domain's active mode.
        Native ufuncs serve every mode. Without a lookup factory, jit-lookup uses
        jit-calculate. For a lookup factory, the caller must first initialize the
        domain's lookup tables through domain.compile("jit-lookup").
        """
        if self._native is not None:
            return self._native
        # Normalize before KernelDispatcher selects both the cache owner and the key.
        if mode == "jit-lookup" and mode not in self._keys:
            mode = "jit-calculate"
        # Avoid super() binding overhead on every warm scalar kernel lookup.
        return KernelDispatcher.resolve(self, mode)

    def resolve_scalar(self, mode: ExecutionMode) -> Callable:
        """
        Resolve a scalar dependency for direct calls inside another kernel.
        Return the Python function or a compiled scalar with the same mode
        fallback and lookup preparation requirements as resolve(). Native
        operations retain their scalar calling convention.
        """
        if self._native is not None:
            return self.call_only(mode)
        if mode == "jit-lookup" and mode not in self._keys:
            mode = "jit-calculate"
        return self._scalar.resolve(mode)

    def call_only(self, mode: ExecutionMode) -> Callable:
        # Force Python integers for native ufunc calls in Python kernels (issue #358).
        if self._native is not None and mode == "python-calculate":
            return lambda *args, **kwargs: self._native(*args, **kwargs, dtype=np.object_)
        return self.resolve(mode)

    def _cache_key(self, mode: ExecutionMode) -> _Specialization:
        return self._keys[mode]

    def _make_kernel(self, mode: ExecutionMode) -> Callable:
        spec = self._keys[mode]
        scalar = spec.factory(self.domain, mode)
        if mode == "python-calculate":
            # Passing identity=None, unlike omitting it, marks the ufunc as reorderable
            options = {"identity": None} if spec.reorderable else {}
            return np.frompyfunc(scalar, spec.arity, 1, **options)

        cache = mode == "jit-calculate" and getattr(spec.factory, "_cache_on_disk", False)
        options = {"identity": "reorderable"} if spec.reorderable else {}
        return numba.vectorize([spec.signature], nopython=True, cache=cache, **options)(scalar)
