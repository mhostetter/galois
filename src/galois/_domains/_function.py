"""
Shared numerical function dispatch and compilation.
"""

from __future__ import annotations

from typing import Callable

import numba

from ._dispatch import ExecutionMode, KernelDispatcher


class Function(KernelDispatcher):
    """
    Bind and compile general numerical functions with explicit mode-specific
    dependencies. Subclasses handle array conversion and invocation.
    """

    _SIGNATURE: numba.types.FunctionType
    _PARALLEL = False

    def __call__(self):
        """
        Invokes the function, either JIT-compiled or pure-Python, performing necessary input/output conversion.
        """
        raise NotImplementedError

    def _make_implementation(self, mode: ExecutionMode) -> Callable:
        """
        Bind dependencies for a single mode before compiling or invoking a kernel.
        """
        raise NotImplementedError

    @property
    def function(self):
        return self.resolve(self.domain.ufunc_mode)

    def _make_kernel(self, mode: ExecutionMode) -> Callable:
        kernel = self._make_implementation(mode)
        if mode != "python-calculate":
            kernel = numba.njit(self._SIGNATURE.signature, parallel=self._PARALLEL)(kernel)
        return kernel
