"""
Shared NumPy dispatch policy. Native operations may need domain views restored,
while explicitly unsupported operations must never run on integer representatives.
"""

import numpy as np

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
