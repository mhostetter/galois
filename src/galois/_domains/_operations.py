"""
Shared NumPy dispatch policy. Native operations may need domain views restored,
while explicitly unsupported operations must never run on integer representatives.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Type

import numpy as np

from ._ufunc import UFunc

if TYPE_CHECKING:
    from ._array import Array
    from ._function import Function


# These operations need explicit domain semantics. Falling back to ndarray would
# compute with the integer representatives, even for reductions and in-place writes.
DOMAIN_UFUNCS = frozenset(
    {
        np.add,
        np.negative,
        np.subtract,
        np.multiply,
        np.reciprocal,
        np.floor_divide,
        np.true_divide,
        np.divmod,
        np.remainder,
        np.power,
        np.square,
        np.log,
        np.sqrt,
        np.matmul,
    }
)
DOMAIN_FUNCTIONS = frozenset(
    {
        np.convolve,
        np.fft.fft,
        np.fft.ifft,
        np.dot,
        np.vdot,
        np.inner,
        np.outer,
        np.kron,
        np.linalg.det,
        np.linalg.matrix_rank,
        np.linalg.solve,
        np.linalg.inv,
    }
)

UNSUPPORTED_UFUNCS = frozenset(
    {
        # Unary
        np.invert,
        np.log2,
        np.log10,
        np.exp,
        np.expm1,
        np.exp2,
        np.sin,
        np.cos,
        np.tan,
        np.sinh,
        np.cosh,
        np.tanh,
        np.arcsin,
        np.arccos,
        np.arctan,
        np.arcsinh,
        np.arccosh,
        np.arctanh,
        np.degrees,
        np.radians,
        np.deg2rad,
        np.rad2deg,
        np.floor,
        np.ceil,
        np.trunc,
        np.rint,
        # Binary
        np.hypot,
        np.arctan2,
        np.logaddexp,
        np.logaddexp2,
        np.fmod,
        np.modf,
        np.fmin,
        np.fmax,
    }
)

UFUNCS_REQUIRING_VIEW = frozenset(
    {
        np.bitwise_and,
        np.bitwise_or,
        np.bitwise_xor,
        np.left_shift,
        np.right_shift,
        np.positive,
    }
)

UNSUPPORTED_FUNCTIONS = frozenset(
    {
        # Unary
        np.packbits,
        np.unpackbits,
        np.unwrap,
        np.around,
        np.round,
        np.fix,
        np.gradient,
        np.i0,
        np.sinc,
        np.angle,
        np.real,
        np.imag,
        np.conj,
        np.conjugate,
        # Binary
        np.lib.scimath.logn,
        np.cross,
        np.trapz if np.lib.NumpyVersion(np.__version__) < "2.4.0" else np.trapezoid,
    }
)

FUNCTIONS_REQUIRING_VIEW = frozenset({np.concatenate, np.broadcast_to, np.trace})


def initialize_operations(
    domain: Type[Array], ufuncs: dict[np.ufunc, UFunc], functions: dict[Callable, Function]
) -> None:
    """
    Install the domain's own operation maps and a helper for native NumPy calls.
    """
    domain._native = UFunc(domain)
    domain._ufuncs = ufuncs
    domain._functions = functions
