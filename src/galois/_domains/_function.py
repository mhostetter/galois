"""
Shared numerical function dispatch and compilation.
"""

from __future__ import annotations

from collections.abc import Callable

import numba

from ._dispatch import ExecutionMode, KernelDispatcher


class Function:
    """
    Bind a numerical operation to a domain. Subclasses implement the operation
    directly or delegate to other operations without building their own kernel.
    """

    def __init__(self, domain):
        self.domain = domain


class KernelFunction(KernelDispatcher):
    """
    Build a numerical kernel with dependencies bound to one execution mode.
    Subclasses handle array conversion and invoke the resolved Python or Numba kernel.
    """

    _SIGNATURE: numba.types.FunctionType
    _PARALLEL = False

    def _make_implementation(self, mode: ExecutionMode) -> Callable:
        """
        Bind dependencies for a single mode before compiling or invoking a kernel.
        """
        raise NotImplementedError

    def _make_kernel(self, mode: ExecutionMode) -> Callable:
        kernel = self._make_implementation(mode)
        if mode != "python-calculate":
            kernel = numba.njit(self._SIGNATURE.signature, parallel=self._PARALLEL)(kernel)
        return kernel
