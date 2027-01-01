"""
Shared ufuncs validate NumPy calls, convert domain arrays and handle masks and outputs.
Each domain configures its operations with native ufuncs or scalar factories.
Kernels resolve scalar arithmetic lazily for the execution mode captured at dispatch.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
from typing_extensions import Literal

from ._kernel import ScalarKernel
from ._meta import ArrayMeta

_NUMPY_121 = np.lib.NumpyVersion(np.__version__) < "1.22.0"

if TYPE_CHECKING:
    from ._array import Array
    from ._linalg import MatrixProduct


class UFunc:
    """
    Validate NumPy calls and handle array conversion, masks and output buffers.
    """

    _INTEGER_OUTPUT = False
    _MASKED_FALLBACK = True
    _supports_native_masking = False

    def __init__(self, domain: type[Array]) -> None:
        self.domain = domain

    def __call__(self, ufunc: np.ufunc, method: str, inputs: tuple | list, kwargs: dict, meta: dict):
        """
        Invokes the ufunc, either JIT-compiled or pure-Python, performing necessary verification and conversions.
        """
        raise NotImplementedError

    ###############################################################################
    # Input/output verification
    ###############################################################################

    _CALL_KWARGS = frozenset(("out", "where"))
    _METHOD_KWARGS = {
        "reduce": frozenset(("axis", "out", "keepdims", "initial", "where")),
        "accumulate": frozenset(("axis", "out")),
        "reduceat": frozenset(("axis", "out")),
        "at": frozenset(),
    }

    def _normalize_kwargs(self, ufunc: np.ufunc, method: str, inputs: tuple | list, kwargs: dict, meta: dict) -> None:
        """
        Validate public options before adding private loop arguments. NumPy gives
        us a private kwargs dict, so accepted defaults can be removed in place.
        """
        call = method in ("__call__", "outer")
        allowed = self._CALL_KWARGS if call else self._METHOD_KWARGS[method]
        if "where" in kwargs and "where" in allowed:
            mask = kwargs["where"]
            if isinstance(mask, np.ndarray) and mask.dtype.kind != "b":
                raise TypeError(f"np.{ufunc.__name__}() requires a boolean array for 'where', not {mask.dtype}.")
            # Masked calls with just an optional destination need no loop options stripped.
            if len(kwargs) == 1 or (len(kwargs) == 2 and "out" in kwargs):
                return

        for key, value in kwargs.items():
            if key in allowed:
                continue
            name = ufunc.__name__ if method == "__call__" else f"{ufunc.__name__}.{method}"
            if key == "dtype" and method != "at":
                supported = value is None
            elif call and key in ("signature", "sig"):
                supported = value is None
            elif call and key == "order":
                supported = isinstance(value, str) and value == "K"
            elif call and key == "subok":
                supported = value is True
            elif call and key == "casting":
                supported = isinstance(value, str) and value in ("same_kind", "unsafe")
                if supported and value == "same_kind":
                    self._check_casting(ufunc, inputs, kwargs, meta)
            elif call and key == "extobj":
                supported = False
            else:
                raise TypeError(f"np.{name}() received an unexpected keyword argument {key!r}.")

            if not supported:
                raise NotImplementedError(f"np.{name}() does not support {key}={value!r} on {self.domain.name} arrays.")

        if call:
            if "dtype" not in allowed:
                kwargs.pop("dtype", None)
            for key in ("signature", "sig", "order", "subok"):
                kwargs.pop(key, None)
        elif method == "reduce" and kwargs.get("initial") is np._NoValue:
            del kwargs["initial"]

    def _result_dtype(self, inputs: tuple | list, kwargs: dict, meta: dict) -> np.dtype:
        if self._INTEGER_OUTPUT and meta["dtype"] != np.object_:
            return np.dtype(np.int64)
        return meta["dtype"]

    def _check_casting(self, ufunc: np.ufunc, inputs: tuple | list, kwargs: dict, meta: dict) -> None:
        # Apply same_kind to visible storage, independent of the int64/object loop.
        dtype = self._result_dtype(inputs, kwargs, meta)
        for x in inputs:
            if isinstance(x, self.domain) and not np.can_cast(x.dtype, dtype, casting="same_kind"):
                raise TypeError(f"np.{ufunc.__name__}() cannot cast {x.dtype} to {dtype} with casting='same_kind'.")
        for out in kwargs.get("out", ()):
            if isinstance(out, np.ndarray) and not np.can_cast(dtype, out.dtype, casting="same_kind"):
                raise TypeError(f"np.{ufunc.__name__}() cannot cast {dtype} to {out.dtype} with casting='same_kind'.")

    def _verify_unary_method_not_reduction(self, ufunc: np.ufunc, method: str) -> None:
        if method in ["reduce", "accumulate", "reduceat", "outer"]:
            raise ValueError(
                f"Ufunc method {method!r} is not supported on {ufunc.__name__!r}. "
                "Reduction methods are only supported on binary functions."
            )

    def _verify_binary_method_not_reduction(self, ufunc: np.ufunc, method: str) -> None:
        if method in ["reduce", "accumulate", "reduceat"]:
            raise ValueError(
                f"Ufunc method {method!r} is not supported on {ufunc.__name__!r} because it takes inputs "
                f"with type {self.domain!r} array and integer array. Different types do not support reduction."
            )

    def _verify_method_only_call(self, ufunc: np.ufunc, method: str) -> None:
        if not method == "__call__":
            raise ValueError(
                f"Ufunc method {method!r} is not supported on {ufunc.__name__!r}. Only '__call__' is supported."
            )

    def _verify_operands_in_same_domain(self, ufunc: np.ufunc, inputs: tuple | list, meta: dict) -> None:
        if len(meta["non_domain_operands"]) > 0:
            raise TypeError(
                f"Operation {ufunc.__name__!r} requires both operands to be instances of {self.domain!r}, "
                f"not {[type(inputs[i]) for i in meta['operands']]}."
            )

    def _verify_operands_in_domain_or_int(self, ufunc: np.ufunc, inputs: tuple | list, meta: dict) -> None:
        for i in meta["non_domain_operands"]:
            if isinstance(inputs[i], (int, np.integer)):
                pass
            elif isinstance(inputs[i], np.ndarray):
                if self.domain.dtypes == [np.object_]:
                    if not (inputs[i].dtype == np.object_ or np.issubdtype(inputs[i].dtype, np.integer)):
                        raise ValueError(
                            f"Operation {ufunc.__name__!r} requires operands with type np.ndarray to have "
                            f"integer dtype, not {inputs[i].dtype}."
                        )
                else:
                    if not np.issubdtype(inputs[i].dtype, np.integer):
                        raise ValueError(
                            f"Operation {ufunc.__name__!r} requires operands with type np.ndarray to have "
                            f"integer dtype, not {inputs[i].dtype}."
                        )
            else:
                raise TypeError(
                    f"Operation {ufunc.__name__!r} requires operands that are not {self.domain!r} arrays to be "
                    f"integers or an integer np.ndarray, not {type(inputs[i])}."
                )

    def _verify_operands_first_domain_second_int(self, ufunc: np.ufunc, inputs: tuple | list, meta: dict) -> None:
        if len(meta["operands"]) == 1:
            return

        if not isinstance(inputs[0], self.domain):
            raise TypeError(
                f"Operation {ufunc.__name__!r} requires the first operand to be a {self.domain!r} array, "
                f"not {type(inputs[0])}."
            )
        if isinstance(inputs[meta["operands"][1]], self.domain):
            raise TypeError(
                f"Operation {ufunc.__name__!r} requires the second operand to be an integer array, "
                f"not {type(inputs[meta['operands'][1]])}."
            )

        second = inputs[meta["operands"][1]]
        if isinstance(second, (int, np.integer)):
            return

        if isinstance(second, np.ndarray):
            if self.domain.dtypes == [np.object_]:
                if not (second.dtype == np.object_ or np.issubdtype(second.dtype, np.integer)):
                    raise ValueError(
                        f"Operation {ufunc.__name__!r} requires operands with type np.ndarray to have integer dtype, "
                        f"not {second.dtype}."
                    )
            else:
                if not np.issubdtype(second.dtype, np.integer):
                    raise ValueError(
                        f"Operation {ufunc.__name__!r} requires operands with type np.ndarray to have integer dtype, "
                        f"not {second.dtype}."
                    )
        else:
            raise TypeError(
                f"Operation {ufunc.__name__!r} requires the second operand to be an integer or integer np.ndarray, "
                f"not {type(second)}."
            )

    ###############################################################################
    # Input/output conversion
    ###############################################################################

    @staticmethod
    def _broadcast_shape(method: str, inputs: tuple | list, where, outputs: tuple = ()) -> tuple[int, ...]:
        shapes = [np.shape(x) for x in inputs]
        if method == "outer":
            shapes = [shapes[0] + shapes[1]]
        shapes.extend(out.shape for out in outputs if out is not None)
        shape = np.broadcast_shapes(*shapes, np.shape(where))
        for out in outputs:
            if out is not None and out.shape != shape:
                raise ValueError(f"Output shape {out.shape} does not match the broadcast shape {shape}.")
        return shape

    def _call_masked(self, ufunc: np.ufunc, method: str, inputs: tuple | list, kwargs: dict, meta: dict):
        # Numba vectorize rejects NumPy's masked iterator. Native overrides already support it.
        if not self._supports_native_masking:
            meta["mode"] = "python-calculate"
        if "out" not in kwargs:
            shape = self._broadcast_shape(method, inputs, kwargs["where"])
            if self._INTEGER_OUTPUT:
                dtype = object if meta["dtype"] == np.object_ else np.int64
                kwargs["out"] = (np.zeros(shape, dtype=dtype),)
            else:
                kwargs["out"] = (self.domain.Zeros(shape, dtype=meta["dtype"]),)

        out = kwargs["out"][0]
        meta["out"] = out
        # NumPy 1.21.0 can segfault casting masked frompyfunc results into numeric
        # buffers, even for ordinary broadcast calls with explicitly reshaped inputs.
        if _NUMPY_121 and not self._supports_native_masking and out.dtype != np.object_:
            buffer = np.zeros(out.shape, dtype=object)
            kwargs["out"] = (buffer,)
            self(ufunc, method, inputs, kwargs, meta)
            np.copyto(np.asarray(out), buffer, where=kwargs["where"], casting="unsafe")
            return out
        return self(ufunc, method, inputs, kwargs, meta)

    def _output_maximum(self) -> int:
        """
        Return the largest value an integer output buffer must represent.
        """
        return self.domain.order - 1

    def _validate_outputs(
        self, ufunc: np.ufunc, outputs: tuple, inputs: tuple | list, meta: dict | None = None
    ) -> None:
        if not isinstance(inputs[0], self.domain) and not any(isinstance(x, self.domain) for x in inputs[1:]):
            raise TypeError(f"Operation {ufunc.__name__!r} requires a {self.domain!r} input.")
        for out in outputs:
            if out is None:
                continue
            if type(out) is self.domain and not self._INTEGER_OUTPUT:
                pass
            elif not isinstance(out, np.ndarray):
                raise TypeError("The output must be a NumPy array.")
            elif isinstance(type(out), ArrayMeta):
                expected = "an ordinary integer array" if self._INTEGER_OUTPUT else repr(self.domain)
                raise TypeError(f"Operation {ufunc.__name__!r} requires output of type {expected}, not {type(out)!r}.")
            elif out.dtype.kind != "O":
                maximum = self._output_maximum()
                if out.dtype.kind not in "iu" or np.iinfo(out.dtype).max < maximum:
                    raise TypeError(f"Output dtype {out.dtype} must represent integers from 0 to {maximum}.")
            # Numba can ignore output strides when buffering narrower inputs for an int64 loop.
            if not out.flags.c_contiguous and meta is not None and out.dtype == np.int64:
                meta["mode"] = "python-calculate"
            if not out.flags.writeable:
                raise ValueError("The output array is read-only.")

    def _view_inputs_as_ndarray(self, inputs: tuple | list, kwargs: dict) -> tuple[list, dict]:
        # Strip domain types to prevent recursive NumPy dispatch.
        inputs = [x.view(np.ndarray) if isinstance(x, self.domain) else x for x in inputs]
        if "out" in kwargs:
            # Composite operations split multiple outputs before invoking scalar kernels.
            out = kwargs["out"][0]
            if isinstance(out, self.domain):
                kwargs["out"] = (out.view(np.ndarray),)
        return inputs, kwargs

    def _view_output_as_domain(self, output, meta: dict) -> np.ndarray | None:
        if output is None:
            return None
        if "out" in meta:
            return meta["out"]
        if isinstance(output, np.ndarray):
            return self.domain._view(output.astype(meta["dtype"], copy=False))
        return self.domain(output, dtype=meta["dtype"])


###############################################################################
# Arithmetic operations
###############################################################################


class ScalarUFunc(UFunc):
    """
    Bind a NumPy operation to a lazy scalar kernel of the required arity.
    """

    arity: Literal[1, 2]
    _REORDERABLE = False  # Set for associative and commutative operations

    def __init__(
        self,
        domain: type[Array],
        *,
        native: np.ufunc | None = None,
        calculate: Callable | None = None,
        lookup: Callable | None = None,
    ) -> None:
        super().__init__(domain)
        self.kernel = ScalarKernel(
            domain,
            arity=self.arity,
            native=native,
            calculate=calculate,
            lookup=lookup,
            reorderable=self._REORDERABLE,
        )

    @property
    def _supports_native_masking(self) -> bool:
        return self.kernel.native is not None


class _AdditiveUFunc(ScalarUFunc):
    """
    Coefficient-vector arithmetic needs the original array shapes and storage dtype.
    """

    def __init__(self, domain: type[Array], *, array_call: Callable | None = None, **kwargs) -> None:
        super().__init__(domain, **kwargs)
        self.array_call = array_call

    def _call_additive(self, ufunc: np.ufunc, method: str, inputs: tuple | list, kwargs: dict, meta: dict):
        # Coefficient-vector conversion copies out and adds an axis to mask shapes.
        if (
            self.array_call is not None
            and meta["mode"] != "jit-lookup"
            and method == "__call__"
            and "out" not in kwargs
            and "where" not in kwargs
        ):
            return self.array_call(self.domain, ufunc, inputs, kwargs, meta["dtype"])
        inputs, kwargs = self._view_inputs_as_ndarray(inputs, kwargs)
        output = getattr(self.kernel.resolve(meta["mode"]), method)(*inputs, **kwargs)
        return self._view_output_as_domain(output, meta)


class Add(_AdditiveUFunc):
    """
    Default addition ufunc.
    """

    arity = 2
    _REORDERABLE = True

    def __call__(self, ufunc: np.ufunc, method: str, inputs: tuple | list, kwargs: dict, meta: dict):
        self._verify_operands_in_same_domain(ufunc, inputs, meta)
        return self._call_additive(ufunc, method, inputs, kwargs, meta)


class Negative(_AdditiveUFunc):
    """
    Default additive inverse ufunc.
    """

    arity = 1

    def __call__(self, ufunc: np.ufunc, method: str, inputs: tuple | list, kwargs: dict, meta: dict):
        self._verify_unary_method_not_reduction(ufunc, method)
        return self._call_additive(ufunc, method, inputs, kwargs, meta)


class Subtract(_AdditiveUFunc):
    """
    Default subtraction ufunc.
    """

    arity = 2

    def __call__(self, ufunc: np.ufunc, method: str, inputs: tuple | list, kwargs: dict, meta: dict):
        self._verify_operands_in_same_domain(ufunc, inputs, meta)
        return self._call_additive(ufunc, method, inputs, kwargs, meta)


class Multiply(ScalarUFunc):
    """
    Default multiplication ufunc.
    """

    arity = 2
    _REORDERABLE = True

    def __call__(self, ufunc: np.ufunc, method: str, inputs: tuple | list, kwargs: dict, meta: dict):
        if len(meta["non_domain_operands"]) > 0:
            # Scalar multiplication
            self._verify_operands_in_domain_or_int(ufunc, inputs, meta)
        inputs, kwargs = self._view_inputs_as_ndarray(inputs, kwargs)
        if meta["non_domain_operands"]:
            i = meta["non_domain_operands"][0]  # Scalar multiplicand
            if meta["dtype"] == np.object_:
                # Need to explicitly cast to np.object_ in NumPy v2.0 or the integer will overflow
                inputs[i] = np.mod(inputs[i], self.domain.characteristic, dtype=np.object_)
            else:
                inputs[i] = np.mod(inputs[i], self.domain.characteristic)
        output = getattr(self.kernel.resolve(meta["mode"]), method)(*inputs, **kwargs)
        output = self._view_output_as_domain(output, meta)
        return output


class Reciprocal(ScalarUFunc):
    """
    Default multiplicative inverse ufunc.
    """

    arity = 1

    def __call__(self, ufunc: np.ufunc, method: str, inputs: tuple | list, kwargs: dict, meta: dict):
        self._verify_unary_method_not_reduction(ufunc, method)
        inputs, kwargs = self._view_inputs_as_ndarray(inputs, kwargs)
        output = getattr(self.kernel.resolve(meta["mode"]), method)(*inputs, **kwargs)
        output = self._view_output_as_domain(output, meta)
        return output


class Divide(ScalarUFunc):
    """
    Default division ufunc.
    """

    arity = 2

    def __call__(self, ufunc: np.ufunc, method: str, inputs: tuple | list, kwargs: dict, meta: dict):
        self._verify_operands_in_same_domain(ufunc, inputs, meta)
        inputs, kwargs = self._view_inputs_as_ndarray(inputs, kwargs)
        if method == "__call__" and "where" not in kwargs:
            # When dividing two arrays, instead multiply by the reciprocal. This is vastly
            # more efficient when the denominator is a scalar or smaller (broadcasted) array.
            inputs[1] = self.domain._reciprocal.kernel.resolve(meta["mode"])(inputs[1])
            output = getattr(self.domain._multiply.kernel.resolve(meta["mode"]), method)(*inputs, **kwargs)
        else:
            output = getattr(self.kernel.resolve(meta["mode"]), method)(*inputs, **kwargs)
        output = self._view_output_as_domain(output, meta)
        return output


class Power(ScalarUFunc):
    """
    Default exponentiation ufunc.
    """

    arity = 2

    def __call__(self, ufunc: np.ufunc, method: str, inputs: tuple | list, kwargs: dict, meta: dict):
        self._verify_binary_method_not_reduction(ufunc, method)
        self._verify_operands_first_domain_second_int(ufunc, inputs, meta)
        inputs, kwargs = self._view_inputs_as_ndarray(inputs, kwargs)
        output = getattr(self.kernel.resolve(meta["mode"]), method)(*inputs, **kwargs)
        output = self._view_output_as_domain(output, meta)
        return output


class Square(UFunc):
    """
    Default squaring ufunc.

    NOTE: This does not need its own implementation. Instead, it invokes other ufuncs.
    """

    def __call__(self, ufunc: np.ufunc, method: str, inputs: tuple | list, kwargs: dict, meta: dict):
        self._verify_unary_method_not_reduction(ufunc, method)
        inputs = list(inputs) + [2]
        inputs, kwargs = self._view_inputs_as_ndarray(inputs, kwargs)
        output = getattr(self.domain._power.kernel.resolve(meta["mode"]), method)(*inputs, **kwargs)
        output = self._view_output_as_domain(output, meta)
        return output


class Matmul(UFunc):
    """
    Validate NumPy matrix product options before dispatching to the configured product.
    """

    _MASKED_FALLBACK = False

    _CALL_KWARGS = frozenset(("out", "dtype"))

    def _result_dtype(self, inputs: tuple | list, kwargs: dict, meta: dict) -> np.dtype:
        if kwargs.get("dtype") is not None:
            return self.domain._get_dtype(kwargs["dtype"])
        if len(inputs) == 2 and not meta["non_domain_operands"]:
            return self._product.result_dtype(*inputs)
        return meta["dtype"]

    def _normalize_kwargs(self, ufunc: np.ufunc, method: str, inputs: tuple | list, kwargs: dict, meta: dict) -> None:
        if "axes" in kwargs:
            # NumPy passes explicit trailing core dimensions for ndarray.__imatmul__.
            axes = kwargs.pop("axes")
            left = (-1,) if np.ndim(inputs[0]) == 1 else (-2, -1)
            right = (-1,) if np.ndim(inputs[1]) == 1 else (-2, -1)
            core_dims = int(len(left) == 2) + int(len(right) == 2)
            result = tuple(range(-core_dims, 0))
            if not (
                isinstance(axes, list)
                and all(isinstance(axis, tuple) and all(isinstance(i, int) for i in axis) for axis in axes)
                and axes == [left, right, result]
            ):
                raise NotImplementedError(f"np.matmul() does not support axes={axes!r} on {self.domain.name} arrays.")
        super()._normalize_kwargs(ufunc, method, inputs, kwargs, meta)

    def __init__(self, domain: type[Array], *, product: MatrixProduct) -> None:
        super().__init__(domain)
        self._product = product

    def __call__(self, ufunc: np.ufunc, method: str, inputs: tuple | list, kwargs: dict, meta: dict):
        self._verify_method_only_call(ufunc, method)
        return self._product(*inputs, **kwargs)
