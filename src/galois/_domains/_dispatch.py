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
