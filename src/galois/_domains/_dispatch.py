"""
Synchronization shared by domain factories and kernel builders.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable
from functools import wraps
from threading import RLock
from typing import TYPE_CHECKING

from typing_extensions import Literal

if TYPE_CHECKING:
    from ._array import Array

ExecutionMode = Literal["jit-lookup", "jit-calculate", "python-calculate"]

# Building a kernel can recursively request other kernels or a prime subfield.
# Only construction and mode changes need synchronization. Never lock execution.
_build_lock = RLock()


def synchronized_build(func: Callable) -> Callable:
    """
    Serialize changes to the class and kernel caches, including recursive builds.
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        with _build_lock:
            return func(*args, **kwargs)

    return wrapper


class KernelDispatcher:
    """
    Synchronize kernel construction and publication within the owning domain.
    Every captured value affecting arithmetic must be determined by the cache owner,
    the key, or explicit runtime arguments. Override _cache_key for additional dependencies,
    such as the extension field of a BCH decoder. Lookup tables belong to one domain.
    Fields may share calculation caches across generators only when their defining
    arithmetic agrees and any generator dependence is supplied at runtime.

    Bind nested dependencies using the selected mode, so a later class configuration
    change cannot affect a resolved callable. Recursive builds take a reentrant lock
    and publish only completed kernels. Warm calls need no lock. These process-local
    caches are independent of optional Numba disk caching for self-contained kernels.
    """

    def __init__(self, domain: type[Array]) -> None:
        self.domain = domain

    def _cache_key(self, mode: ExecutionMode) -> Hashable:
        return type(self), mode

    def resolve(self, mode: ExecutionMode) -> Callable:
        cache = self.domain._lookup_kernel_cache if mode == "jit-lookup" else self.domain._calculate_kernel_cache
        key = self._cache_key(mode)
        kernel = cache.get(key)
        if kernel is None:
            kernel = self._build(cache, key, mode)
        return kernel

    @synchronized_build
    def _build(self, cache: dict[Hashable, Callable], key: Hashable, mode: ExecutionMode) -> Callable:
        # Another thread may have built the kernel while we waited.
        if key not in cache:
            cache[key] = self._make_kernel(mode)
        return cache[key]

    def _make_kernel(self, mode: ExecutionMode) -> Callable:
        raise NotImplementedError
