"""
Shared NumPy dispatch policy. Only the native operations listed here may run on the integer
representatives, and some need domain views restored. Every other NumPy operation is
unsupported unless the domain registers an implementation.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from ._ufunc import UFunc

if TYPE_CHECKING:
    from ._array import Array


_UMATH = np.core.umath if np.lib.NumpyVersion(np.__version__) < "2.0.0" else np._core.umath


def _resolve(names: str) -> frozenset[Callable]:
    """
    Look up NumPy functions by dotted name, skipping those absent from the installed version.
    """
    functions = set()
    for name in names.split():
        function = np
        for attribute in name.split("."):
            function = getattr(function, attribute, None)
        if function is not None:
            functions.add(function)
    return frozenset(functions)


# Every ufunc shipped with NumPy, including those added by future versions. Ufuncs from
# other sources, such as np.frompyfunc() or numba.vectorize(), are the caller's choice.
NUMPY_UFUNCS = frozenset(
    value for namespace in (np, _UMATH) for value in vars(namespace).values() if isinstance(value, np.ufunc)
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

# These ufuncs compare elements, select them, or act on their bits. None does arithmetic on the
# integer representatives. NumPy's testing functions need np.absolute, which leaves them unchanged.
NATIVE_UFUNCS = UFUNCS_REQUIRING_VIEW | _resolve(
    """
    equal not_equal less less_equal greater greater_equal maximum minimum
    logical_and logical_or logical_xor logical_not isfinite isinf isnan signbit absolute bitwise_count
    """
)
NATIVE_UFUNCS |= {_UMATH.clip}

# These functions rearrange, select, order, count or describe elements, or reduce to registered
# operations. Any other NumPy function could compute with the integer representatives, so it
# raises an error unless the domain registers an implementation.
NATIVE_FUNCTIONS = _resolve(
    """
    array asarray asanyarray ascontiguousarray asfortranarray require copy astype
    arange empty eye full identity ones tri zeros frombuffer fromfile fromfunction fromiter fromstring
    genfromtxt loadtxt empty_like full_like ones_like zeros_like

    ndim shape size can_cast min_scalar_type result_type iscomplexobj isrealobj may_share_memory shares_memory
    array2string array_repr array_str save savez savez_compressed savetxt

    reshape ravel resize squeeze expand_dims atleast_1d atleast_2d atleast_3d
    transpose matrix_transpose swapaxes moveaxis rollaxis broadcast_arrays broadcast_to
    flip fliplr flipud roll rot90 fft.fftshift fft.ifftshift lib.stride_tricks.sliding_window_view
    concatenate stack hstack vstack dstack column_stack row_stack block append
    split array_split hsplit vsplit dsplit unstack tile repeat pad delete insert trim_zeros
    diag diagflat diagonal fill_diagonal tril triu meshgrid ix_
    diag_indices_from tril_indices_from triu_indices_from ravel_multi_index unravel_index
    linalg.diagonal linalg.matrix_transpose

    take take_along_axis put put_along_axis putmask place copyto
    choose compress extract select where piecewise apply_along_axis apply_over_axes

    all any alltrue sometrue array_equal array_equiv isin in1d iscomplex isneginf isposinf
    nonzero flatnonzero argwhere count_nonzero bincount digitize
    histogram histogram2d histogramdd histogram_bin_edges
    amax amin max min nanmax nanmin argmax argmin nanargmax nanargmin clip
    sort msort argsort lexsort partition argpartition searchsorted
    unique unique_all unique_counts unique_inverse unique_values
    intersect1d setdiff1d setxor1d union1d nan_to_num real_if_close

    sum prod product cumsum cumprod cumproduct cumulative_sum cumulative_prod
    nansum nanprod nancumsum nancumprod diff ediff1d trace polyadd polysub
    linalg.matmul linalg.matrix_power linalg.multi_dot linalg.outer linalg.trace
    """
)

FUNCTIONS_REQUIRING_VIEW = frozenset({np.concatenate, np.broadcast_to, np.trace})


def is_unsupported_ufunc(ufunc: np.ufunc) -> bool:
    """
    Determine whether an unregistered ufunc could compute with the integer representatives.
    """
    return ufunc in NUMPY_UFUNCS and ufunc not in NATIVE_UFUNCS


def is_unsupported_function(func: Callable) -> bool:
    """
    Determine whether an unregistered function could compute with the integer representatives.
    Other libraries that adopt the NumPy protocol decide for themselves.
    """
    module = getattr(func, "__module__", None) or "numpy"
    return module.split(".")[0] == "numpy" and func not in NATIVE_FUNCTIONS


def initialize_operations(
    domain: type[Array], ufuncs: dict[np.ufunc, UFunc], functions: dict[Callable, Callable]
) -> None:
    """
    Install the domain's own operation maps and a helper for native NumPy calls.
    """
    domain._native = UFunc(domain)
    domain._ufuncs = ufuncs
    domain._functions = functions
