"""
Synchronization shared by domain factories and kernel builders.
"""

from functools import wraps
from threading import RLock

# Building a kernel can recursively request other kernels or a prime subfield.
# Only construction and mode changes need synchronization. Never lock execution.
_build_lock = RLock()


def synchronized_build(func):
    """
    Serialize changes to the class and kernel caches, including recursive builds.
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        with _build_lock:
            return func(*args, **kwargs)

    return wrapper


class Dispatcher:
    """
    Cache kernels by dispatcher type and execution mode within the owning domain.
    Dependencies must use the same mode snapshot as the outer operation.
    """

    def __init__(self, field):
        self.field = field

    def _cache_key(self, mode):
        return type(self), mode

    def resolve(self, mode):
        cache = self.field._kernel_cache if mode == "jit-lookup" else self.field._calculate_cache
        key = self._cache_key(mode)
        kernel = cache.get(key)
        if kernel is None:
            kernel = self._build(cache, key, mode)
        return kernel

    @synchronized_build
    def _build(self, cache, key, mode):
        # Another thread may have built the kernel while we waited.
        if key not in cache:
            cache[key] = self._make_kernel(mode)
        return cache[key]

    def _make_kernel(self, mode):
        raise NotImplementedError
