"""
A module that defines the abstract base class Array.
"""

from __future__ import annotations

import abc
import contextlib
import random
from contextvars import ContextVar
from typing import Generator

import numpy as np
import numpy.typing as npt
from typing_extensions import Literal, Self

from .._helper import export, verify_isinstance, verify_literal
from ..typing import ArrayLike, DTypeLike, ElementLike, IterableLike, ShapeLike
from . import _function, _linalg
from ._dispatch import synchronized_build
from ._lookup import build_lookup_tables
from ._meta import ArrayMeta
from ._ufunc import ScalarUFunc, UFunc

_NUMPY_1 = np.lib.NumpyVersion(np.__version__) < "2.0.0"
_trusted_view = ContextVar("_trusted_view", default=None)


@export
class Array(np.ndarray, metaclass=ArrayMeta):
    r"""
    An abstract :class:`~numpy.ndarray` subclass over a Galois field or Galois ring.

    .. abstract::

        :class:`~galois.Array` is an abstract base class for :class:`~galois.FieldArray` and cannot be
        instantiated directly.

    Both NumPy protocols dispatch through operations registered by each concrete domain.
    Operations resolve cached kernels for the selected arithmetic mode. Unregistered operations
    follow NumPy's native dispatch unless explicitly unsupported.

    Group:
        arrays
    """

    # Domain-bound operations used by NumPy and composite kernels.
    _add: ScalarUFunc
    _negative: ScalarUFunc
    _subtract: ScalarUFunc
    _multiply: ScalarUFunc
    _reciprocal: ScalarUFunc
    _divide: ScalarUFunc
    _power: ScalarUFunc
    _log: ScalarUFunc
    _sqrt: UFunc

    _divmod: UFunc
    _remainder: UFunc
    _square: UFunc
    _matmul: UFunc

    _UNSUPPORTED_UFUNCS = frozenset(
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

    _UFUNCS_REQUIRING_VIEW = frozenset(
        {
            np.bitwise_and,
            np.bitwise_or,
            np.bitwise_xor,
            np.left_shift,
            np.right_shift,
            np.positive,
        }
    )

    _UNSUPPORTED_FUNCTIONS = frozenset(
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

    _FUNCTIONS_REQUIRING_VIEW = frozenset({np.concatenate, np.broadcast_to, np.trace})

    @classmethod
    def _register_operations(cls):
        """
        Bind operations once during class construction, before the factory publishes the domain.
        """
        cls._native = UFunc(cls)
        cls._ufuncs = {
            np.add: cls._add,
            np.negative: cls._negative,
            np.subtract: cls._subtract,
            np.multiply: cls._multiply,
            np.reciprocal: cls._reciprocal,
            np.floor_divide: cls._divide,
            np.true_divide: cls._divide,
            np.divmod: cls._divmod,
            np.remainder: cls._remainder,
            np.power: cls._power,
            np.square: cls._square,
            np.log: cls._log,
            np.sqrt: cls._sqrt,
            np.matmul: cls._matmul,
        }

        cls._convolve = _function.convolve_jit(cls)
        cls._fft = _function.fft_jit(cls)
        cls._ifft = _function.ifft_jit(cls)
        cls._functions = {
            np.convolve: cls._convolve,
            np.fft.fft: cls._fft,
            np.fft.ifft: cls._ifft,
            np.dot: _linalg.dot_jit(cls),
            np.vdot: _linalg.vdot_jit(cls),
            np.inner: _linalg.inner_jit(cls),
            np.outer: _linalg.outer_jit(cls),
            np.kron: _linalg.kron_jit(cls),
            np.linalg.det: _linalg.det_jit(cls),
            np.linalg.matrix_rank: _linalg.matrix_rank_jit(cls),
            np.linalg.solve: _linalg.solve_jit(cls),
            np.linalg.inv: _linalg.inv_jit(cls),
        }

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        """
        Override the standard NumPy ufunc calls with the new finite field ufuncs.
        """
        field = type(self)

        dispatcher = field._ufuncs.get(ufunc)
        if dispatcher is not None:
            # The second input to at/reduceat contains indices, not operands.
            operands = range(len(inputs))
            if method in ("at", "reduceat"):
                operands = (0, 2) if len(inputs) == 3 else (0,)
            meta = {
                "operands": operands,
                "non_field_operands": [i for i in operands if not isinstance(inputs[i], field)],
                "dtype": self.dtype,
                "mode": field.ufunc_mode,
            }
            # Let other array implementations negotiate before applying field-only rules.
            for i in meta["non_field_operands"]:
                if type(inputs[i]) is not int and _has_foreign_ufunc(inputs[i]):
                    return NotImplemented
            if kwargs:
                outputs = kwargs.get("out", ())
                for out in outputs:
                    if type(out) is not field and _has_foreign_ufunc(out):
                        return NotImplemented
                if "where" in kwargs:
                    mask = kwargs["where"]
                    if type(mask) is not np.ndarray and _has_foreign_ufunc(mask):
                        return NotImplemented
                # A lone out is validated below for every method except at.
                if not outputs or len(kwargs) > 1 or method == "at":
                    dispatcher._normalize_kwargs(ufunc, method, inputs, kwargs, meta)
                if outputs:
                    dispatcher._validate_outputs(ufunc, outputs, inputs, meta)
                    meta["out"] = outputs[0]

            # Field storage conversions are independent of the internal loop's casting rule.
            if method in ("__call__", "outer"):
                if ufunc is np.matmul:
                    return dispatcher(ufunc, method, inputs, kwargs, meta)
                kwargs["casting"] = "unsafe"
                if "where" in kwargs and dispatcher._MASKED_FALLBACK:
                    return dispatcher._call_masked(ufunc, method, inputs, kwargs, meta)

            elif method != "at":
                # Resolve the reduction loop independently of the destination dtype.
                # JIT kernels operate on int64 and frompyfunc offers only an object loop.
                if method == "reduce" and kwargs.get("initial") is not None:
                    kwargs["initial"] = int(field(kwargs["initial"]))
                kwargs["dtype"] = np.object_ if meta["mode"] == "python-calculate" else np.int64

            return dispatcher(ufunc, method, inputs, kwargs, meta)

        if ufunc in field._UNSUPPORTED_UFUNCS:
            raise NotImplementedError(
                f"The NumPy ufunc {ufunc.__name__!r} is not supported on {field.name} arrays. "
                "If you believe this ufunc should be supported, "
                "please submit a GitHub issue at https://github.com/mhostetter/galois/issues."
            )

        return self._native_ufunc(ufunc, method, inputs, kwargs)

    def _native_ufunc(self, ufunc, method, inputs, kwargs):
        """
        Delegate to NumPy on ndarray views and validate writes that could leave the domain.
        """
        field = type(self)
        if ufunc in [np.bitwise_and, np.bitwise_or, np.bitwise_xor] and method not in [
            "reduce",
            "accumulate",
            "at",
            "reduceat",
        ]:
            kwargs.setdefault("casting", "unsafe")

        # Native bit operations can leave the field. Stage writes until the result is validated.
        destination = None
        as_field = ufunc in field._UFUNCS_REQUIRING_VIEW
        if "out" in kwargs:
            if as_field:
                field._native._validate_outputs(ufunc, kwargs["out"], inputs)
                out = kwargs["out"][0]
                if isinstance(out, field):
                    destination = out
                    kwargs["out"] = (np.asarray(out).copy(),)
                else:
                    as_field = False
            elif any(isinstance(out, Array) for out in kwargs["out"]):
                raise TypeError(f"Cannot write {ufunc.__name__!r} into a field array.")
        elif as_field and "where" in kwargs and method in ("__call__", "outer"):
            shape = UFunc._broadcast_shape(method, inputs, kwargs["where"])
            kwargs["out"] = (np.zeros(shape, dtype=self.dtype),)
        if method == "at" and isinstance(inputs[0], field):
            destination = inputs[0]
            inputs = (np.asarray(destination).copy(), *inputs[1:])
        inputs, kwargs = field._native._view_inputs_as_ndarray(inputs, kwargs)
        output = super().__array_ufunc__(ufunc, method, *inputs, **kwargs)

        if output is NotImplemented:
            return NotImplemented
        if destination is not None:
            destination[...] = inputs[0] if method == "at" else output
            return None if method == "at" else destination
        if as_field and output is not None:
            output = output.view(field) if not np.isscalar(output) else field(output, dtype=self.dtype)

        return output

    def __array_function__(self, func, types, args, kwargs):
        """
        Override the standard NumPy function calls with the new finite field functions.
        """
        field = type(self)

        operation = field._functions.get(func)
        if operation is not None:
            return operation(*args, **kwargs)

        if func in field._UNSUPPORTED_FUNCTIONS:
            raise NotImplementedError(
                f"The NumPy function {func.__name__!r} is not supported on FieldArray. "
                "If you believe this function should be supported, "
                "please submit a GitHub issue at https://github.com/mhostetter/galois/issues.\n\n"
                "If you'd like to perform this operation on the data, you should first call "
                "`array = array.view(np.ndarray)` and then call the function."
            )

        if func is np.insert:
            if len(args) >= 3:
                args = (*args[:2], self._convert_array_like(args[2]), *args[3:])
            elif "values" in kwargs:
                kwargs = {**kwargs, "values": self._convert_array_like(kwargs["values"])}

        output = super().__array_function__(func, types, args, kwargs)

        if output is not NotImplemented and func in field._FUNCTIONS_REQUIRING_VIEW:
            output = field._view(output) if not np.isscalar(output) else field(output, dtype=self.dtype)

        return output

    def dot(self, b, out=None):
        """
        Compute the dot product over this domain, equivalent to np.dot(self, b, out=out).
        """
        return np.dot(self, b, out=out)

    def __new__(
        cls,
        x: ElementLike | ArrayLike,
        dtype: DTypeLike | None = None,
        *,
        copy: bool | None = True,
        order: Literal["K", "A", "C", "F"] = "K",
        ndmin: int = 0,
        verify: bool = True,
    ) -> Self:
        if cls is Array:
            raise NotImplementedError(
                "Array is an abstract base class that cannot be directly instantiated. "
                "Instead, create an Array subclass for GF(p^m) arithmetic using `GF = galois.GF(p**m)` "
                "and instantiate an array using `x = GF(array_like)`."
            )

        if copy is False and dtype is None and isinstance(x, np.ndarray) and x.dtype.kind in "iu":
            dtype = x.dtype
        dtype = cls._get_dtype(dtype)

        verify_isinstance(verify, bool)
        values = x if isinstance(x, cls) else cls._convert_array_like(x, verify=verify)

        if copy is False:
            # NumPy only sees the normalized values. Reject copies made during normalization too.
            if values is not x or not isinstance(x, np.ndarray):
                raise ValueError("Cannot use copy=False when input conversion requires a new array.")
            if dtype != x.dtype:
                raise ValueError("Cannot change the input dtype with copy=False.")
        elif copy is True and isinstance(values, np.ndarray) and values is not x:
            # A new array created from a sequence or object array is already independent.
            copy = None

        if copy is None:
            array = np.asarray(values, dtype=dtype, order=order)
            if ndmin:
                array = np.array(array, copy=False, ndmin=ndmin)
        else:
            array = np.array(values, dtype=dtype, copy=copy, order=order, ndmin=ndmin)
            # NumPy 1.x treats copy=False as copy-if-needed.
            if _NUMPY_1 and copy is False and array.size and not np.shares_memory(array, x):
                raise ValueError("Cannot use copy=False with the requested dtype or memory order.")

        return cls._view(array)

    @classmethod
    def _get_dtype(cls, dtype: DTypeLike) -> np.dtype:
        if dtype is None:
            return cls._dtypes[0]

        # Convert "dtype" to a NumPy dtype. This does platform specific conversion, if necessary.
        # For example, np.dtype(int) == np.int64 (on some systems).
        dtype = np.dtype(dtype)
        if dtype not in cls._dtypes:
            raise TypeError(
                f"{cls._name} arrays only support dtypes {[np.dtype(d).name for d in cls._dtypes]}, not {dtype.name!r}."
            )

        return dtype

    ###############################################################################
    # Verification routines
    ###############################################################################

    @classmethod
    @abc.abstractmethod
    def _convert_array_like(cls, x: ElementLike | ArrayLike, verify: bool = True) -> ElementLike | ArrayLike:
        """
        Convert supported inputs to integers and optionally check bounds before casting.
        """

    @classmethod
    @abc.abstractmethod
    def _verify_element_types_and_convert(cls, array: np.ndarray) -> np.ndarray:
        """
        Iterate across each element and verify it's a valid type. Also, convert strings to integers along the way.
        """

    @classmethod
    @abc.abstractmethod
    def _verify_scalar_value(cls, scalar: int):
        """
        Verify the single integer element is within the valid range [0, order).
        """

    @classmethod
    @abc.abstractmethod
    def _verify_array_values(cls, array: np.ndarray):
        """
        Verify all the elements of the integer array are within the valid range [0, order).
        """

    ###############################################################################
    # Element conversion routines
    ###############################################################################

    @classmethod
    @abc.abstractmethod
    def _convert_to_element(cls, element: ElementLike) -> int:
        """
        Convert any element-like value to an integer.
        """

    @classmethod
    @abc.abstractmethod
    def _convert_iterable_to_elements(cls, iterable: IterableLike) -> np.ndarray:
        """
        Convert an iterable (recursive) to a NumPy integer array. Convert any strings to integers along the way.
        """

    ###############################################################################
    # View methods
    ###############################################################################

    @classmethod
    def _view(cls, array: np.ndarray) -> Self:
        """
        View trusted data without disabling validation for other arrays or threads.
        """
        token = _trusted_view.set((cls, array))
        try:
            return array.view(cls)
        finally:
            _trusted_view.reset(token)

    ###############################################################################
    # Alternate constructors
    ###############################################################################

    @classmethod
    def Zeros(cls, shape: ShapeLike, dtype: DTypeLike | None = None) -> Self:
        """
        Creates an array of all zeros.

        Arguments:
            shape: A NumPy-compliant :attr:`~numpy.ndarray.shape` tuple.
            dtype: The :class:`numpy.dtype` of the array elements. The default is `None` which represents the smallest
                unsigned data type for this :class:`~galois.Array` subclass (the first element in
                :attr:`~galois.Array.dtypes`).

        Returns:
            An array of zeros.
        """
        dtype = cls._get_dtype(dtype)
        array = np.zeros(shape, dtype=dtype)
        return cls._view(array)

    @classmethod
    def Ones(cls, shape: ShapeLike, dtype: DTypeLike | None = None) -> Self:
        """
        Creates an array of all ones.

        Arguments:
            shape: A NumPy-compliant :attr:`~numpy.ndarray.shape` tuple.
            dtype: The :class:`numpy.dtype` of the array elements. The default is `None` which represents the smallest
                unsigned data type for this :class:`~galois.Array` subclass (the first element in
                :attr:`~galois.Array.dtypes`).

        Returns:
            An array of ones.
        """
        dtype = cls._get_dtype(dtype)
        array = np.ones(shape, dtype=dtype)
        return cls._view(array)

    @classmethod
    def Range(
        cls,
        start: ElementLike,
        stop: ElementLike,
        step: int = 1,
        dtype: DTypeLike | None = None,
    ) -> Self:
        """
        Creates a 1-D array with a range of elements.

        Arguments:
            start: The starting element (inclusive).
            stop: The stopping element (exclusive).
            step: The increment between elements. The default is 1.
            dtype: The :class:`numpy.dtype` of the array elements. The default is `None` which represents the smallest
                unsigned data type for this :class:`~galois.Array` subclass (the first element in
                :attr:`~galois.Array.dtypes`).

        Returns:
            A 1-D array of a range of elements.
        """
        # Coerce element-like values to integers in [0, order)
        if start != cls.order:
            start = int(cls(start))
        if stop != cls.order:
            stop = int(cls(stop))
        dtype = cls._get_dtype(dtype)

        if not 0 <= start <= cls.order:
            raise ValueError(f"Argument 'start' must be within the field's order {cls.order}, not {start}.")
        if not 0 <= stop <= cls.order:
            raise ValueError(f"Argument 'stop' must be within the field's order {cls.order}, not {stop}.")

        array = np.arange(start, stop, step=step, dtype=dtype)

        return cls._view(array)

    @classmethod
    def Random(
        cls,
        shape: ShapeLike = (),
        low: ElementLike = 0,
        high: ElementLike | None = None,
        seed: int | np.random.Generator | None = None,
        dtype: DTypeLike | None = None,
    ) -> Self:
        """
        Creates an array with random elements.

        Arguments:
            shape: A NumPy-compliant :attr:`~numpy.ndarray.shape` tuple. The default is `()` which represents a scalar.
            low: The smallest element (inclusive). The default is 0.
            high: The largest element (exclusive). The default is `None` which represents :attr:`~galois.Array.order`.
            seed: Non-negative integer used to initialize the PRNG. The default is `None` which means that
                unpredictable entropy will be pulled from the OS to be used as the seed.
                A :class:`numpy.random.Generator` can also be passed.
            dtype: The :class:`numpy.dtype` of the array elements. The default is `None` which represents the smallest
                unsigned data type for this :class:`~galois.Array` subclass (the first element in
                :attr:`~galois.Array.dtypes`).

        Returns:
            An array of random elements.
        """
        # Coerce element-like values to integers in [0, p^m)
        low = int(cls(low))
        if high is None:
            high = cls.order
        elif high != cls.order:
            high = int(cls(high))
        dtype = cls._get_dtype(dtype)

        if not 0 <= low < high <= cls.order:
            raise ValueError(
                f"Arguments must satisfy `0 <= low < high <= order`, not `0 <= {low} < {high} <= {cls.order}`."
            )

        if seed is not None:
            if not isinstance(seed, (int, np.integer, np.random.Generator)):
                raise ValueError("Seed must be an integer, a numpy.random.Generator or None.")
            if isinstance(seed, (int, np.integer)) and seed < 0:
                raise ValueError("Seed must be non-negative.")

        if dtype != np.object_:
            rng = np.random.default_rng(seed)
            array = rng.integers(low, high, shape, dtype=dtype)
        else:
            array = np.empty(shape, dtype=dtype)
            iterator = np.nditer(array, flags=["multi_index", "refs_ok"])
            _seed = None
            if seed is not None:
                if isinstance(seed, np.integer):
                    # np.integers not supported by random and seeding based on hashing deprecated since Python 3.9
                    _seed = seed.item()
                elif isinstance(seed, np.random.Generator):
                    _seed = seed.bit_generator.state["state"]["state"]
                    seed.bit_generator.advance(1)
                else:  # int
                    _seed = seed
            random.seed(_seed)
            for _ in iterator:
                array[iterator.multi_index] = random.randint(low, high - 1)

        return cls._view(array)

    @classmethod
    def Identity(cls, size: int, dtype: DTypeLike | None = None) -> Self:
        r"""
        Creates an $n \times n$ identity matrix.

        Arguments:
            size: The size $n$ along one dimension of the identity matrix.
            dtype: The :class:`numpy.dtype` of the array elements. The default is `None` which represents the smallest
                unsigned data type for this :class:`~galois.Array` subclass (the first element in
                :attr:`~galois.Array.dtypes`).

        Returns:
            A 2-D identity matrix with shape `(size, size)`.
        """
        dtype = cls._get_dtype(dtype)
        array = np.identity(size, dtype=dtype)
        return cls._view(array)

    ###############################################################################
    # Ufunc compilation routines
    ###############################################################################

    @classmethod
    @synchronized_build
    def compile(cls, mode: Literal["auto", "jit-lookup", "jit-calculate", "python-calculate"]):
        """
        Select the arithmetic mode for all arrays of this class.

        This function updates :attr:`ufunc_mode`.

        Arguments:
            mode: The ufunc calculation mode.

                - `"auto"`: Selects `"jit-lookup"` for fields with order less than $2^{20}$, `"jit-calculate"`
                  for larger fields, and `"python-calculate"` for fields whose elements cannot be represented with
                  :attr:`numpy.int64`.
                - `"jit-lookup"`: JIT compiles arithmetic ufuncs to use Zech log, log, and anti-log lookup tables for
                  efficient computation. In the few cases where explicit calculation is faster than table lookup,
                  explicit calculation is used.
                - `"jit-calculate"`: JIT compiles arithmetic ufuncs to use explicit calculation. The `"jit-calculate"`
                  mode is designed for large fields that cannot or should not store lookup tables in RAM. Generally,
                  the `"jit-calculate"` mode is slower than `"jit-lookup"`.
                - `"python-calculate"`: Uses pure-Python ufuncs with explicit calculation. This is intended for fields
                  whose elements cannot be represented with :attr:`numpy.int64` and instead use :class:`numpy.object_`
                  with Python :class:`int` (which has arbitrary precision). However, this mode can be used for any
                  field, enabling the code to run without Numba JIT compilation.

        Notes:
            The mode is shared by all arrays of this class, including those in other threads.
            Changing it affects subsequent operations. A resolved kernel retains its implementation
            and dependencies, but separate operations may observe different modes. Callers must
            synchronize concurrent writes to shared arrays.

            Kernels may be built on first use. Switching modes can reuse previously built kernels,
            and cached kernels and lookup tables may remain in memory after a switch.
        """
        verify_isinstance(mode, str)
        if not mode in ["auto", "jit-lookup", "jit-calculate", "python-calculate"]:
            raise ValueError(
                f"Argument 'mode' must be in ['auto', 'jit-lookup', 'jit-calculate', 'python-calculate'], not {mode!r}."
            )
        mode = cls.default_ufunc_mode if mode == "auto" else mode
        if mode not in cls.ufunc_modes:
            raise ValueError(f"Argument 'mode' must be in {cls.ufunc_modes} for {cls._name}, not {mode!r}.")

        if mode == cls.ufunc_mode:
            # Don't need to rebuild these ufuncs
            return

        if mode == "jit-lookup" and cls._tables is None:
            # Publish only a complete, validated set before making lookup mode visible.
            cls._tables = build_lookup_tables(cls)

        cls._ufunc_mode = mode

    ###############################################################################
    # Element display methods
    ###############################################################################

    @classmethod
    def repr(cls, element_repr: Literal["int", "poly", "power"] = "int") -> Generator[None, None, None]:
        r"""
        Sets the element representation for all arrays from this :class:`~galois.FieldArray` subclass.

        Arguments:
            element_repr: The field element representation.

                - `"int"` (default): Sets the representation to the :ref:`integer representation <int-repr>`.
                - `"poly"`: Sets the representation to the :ref:`polynomial representation <poly-repr>`.
                - `"power"`: Sets the representation to the :ref:`power representation <power-repr>`.

                .. slow-performance::

                    To display elements in the power representation, :mod:`galois` must compute the discrete logarithm
                    of each element displayed. For large fields or fields using
                    :ref:`explicit calculation <explicit-calculation>`, this process can take a while. However, when
                    using :ref:`lookup tables <lookup-tables>` this representation is just as fast as the others.

        Returns:
            A context manager for use in a `with` statement. If permanently setting the element representation,
            disregard the return value.

        Notes:
            This function updates :attr:`~galois.FieldArray.element_repr`.
        """
        verify_literal(element_repr, ["int", "poly", "power"])

        prev_element_repr = cls.element_repr
        cls._element_repr = element_repr

        # Return a context manager for optional use in a `with` statement that will reset the element representation
        # to its original value
        return cls._repr_context_manager(prev_element_repr)

    @classmethod
    @contextlib.contextmanager
    def _repr_context_manager(cls, element_repr: Literal["int", "poly", "power"]):
        yield
        cls._element_repr = element_repr

    ###############################################################################
    # Override getters/setters and type conversion functions
    ###############################################################################

    def __getitem__(self, key):
        """
        Ensure that slices that return a single value return a 0-D Galois field array and not a single integer. This
        ensures subsequent arithmetic with the finite field scalar works properly.
        """
        item = super().__getitem__(key)
        if np.isscalar(item):
            item = self.__class__(item, dtype=self.dtype)
        return item

    def __setitem__(self, key, value):
        """
        Before assigning new values to a Galois field array, ensure the values are valid finite field elements.
        That is, they are within [0, p^m).
        """
        value = self._convert_array_like(value)
        super().__setitem__(key, value)

    def __array_finalize__(self, obj):
        """
        A NumPy dunder method that is called after "new", "view", or "new from template". It is used here to ensure
        that view casting to a Galois field array has the appropriate dtype and that the values are in the field.
        """
        if obj is not None and not isinstance(obj, Array):
            # Only invoked on view casting
            trusted = _trusted_view.get()
            if trusted is None or trusted[0] is not type(self) or trusted[1] is not obj:
                if obj.dtype not in type(self)._dtypes:
                    raise TypeError(
                        f"{type(self)._name} can only have integer dtypes {type(self)._dtypes}, not {obj.dtype}."
                    )
                self._verify_array_values(obj)

    def astype(self, dtype, order="K", casting="unsafe", subok=True, copy=True):
        # Before changing the array's data type, ensure it is a supported data type for this Array class.
        if dtype not in type(self)._dtypes:
            raise TypeError(
                f"{type(self)._name} arrays can only be cast as integer dtypes in {type(self)._dtypes}, not {dtype}."
            )
        return super().astype(dtype, order=order, casting=casting, subok=subok, copy=copy)

    ###############################################################################
    # Override arithmetic operators so type checking is appeased
    ###############################################################################

    def __add__(self, other: npt.NDArray) -> Self:
        return super().__add__(other)

    def __iadd__(self, other: npt.NDArray) -> Self:
        return super().__iadd__(other)

    def __radd__(self, other: npt.NDArray) -> Self:
        return super().__radd__(other)

    def __sub__(self, other: npt.NDArray) -> Self:
        return super().__sub__(other)

    def __isub__(self, other: npt.NDArray) -> Self:
        return super().__isub__(other)

    def __rsub__(self, other: npt.NDArray) -> Self:
        return super().__rsub__(other)

    def __mul__(self, other: int | npt.NDArray) -> Self:
        return super().__mul__(other)

    def __imul__(self, other: int | npt.NDArray) -> Self:
        return super().__imul__(other)

    def __rmul__(self, other: int | npt.NDArray) -> Self:
        return super().__rmul__(other)

    def __truediv__(self, other: npt.NDArray) -> Self:
        return super().__truediv__(other)

    def __itruediv__(self, other: npt.NDArray) -> Self:
        return super().__itruediv__(other)

    def __rtruediv__(self, other: npt.NDArray) -> Self:
        return super().__rtruediv__(other)

    def __floordiv__(self, other: npt.NDArray) -> Self:
        return super().__floordiv__(other)

    def __ifloordiv__(self, other: npt.NDArray) -> Self:
        return super().__ifloordiv__(other)

    def __rfloordiv__(self, other: npt.NDArray) -> Self:
        return super().__rfloordiv__(other)

    def __neg__(self) -> Self:
        return super().__neg__()

    def __mod__(self, other: npt.NDArray) -> Self:
        return super().__mod__(other)

    def __imod__(self, other: npt.NDArray) -> Self:
        return super().__imod__(other)

    def __rmod__(self, other: npt.NDArray) -> Self:
        return super().__rmod__(other)

    def __pow__(self, other: int | npt.NDArray) -> Self:
        # ndarray may substitute square for a field-valued exponent of 2, bypassing integer validation.
        return np.power(self, other)

    def __ipow__(self, other: int | npt.NDArray) -> Self:
        return super().__ipow__(other)

    # def __rpow__(self, other) -> Self:
    #     return super().__rpow__(other)

    def __matmul__(self, other: npt.NDArray) -> Self:
        return super().__matmul__(other)

    def __rmatmul__(self, other: npt.NDArray) -> Self:
        return super().__rmatmul__(other)

    def __lshift__(self, other: int | npt.NDArray) -> Self:
        return super().__lshift__(other)

    def __ilshift__(self, other: int | npt.NDArray) -> Self:
        return super().__ilshift__(other)

    # def __rlshift__(self, other) -> Self:
    #     return super().__rlshift__(other)

    def __rshift__(self, other: int | npt.NDArray) -> Self:
        return super().__rshift__(other)

    def __irshift__(self, other: int | npt.NDArray) -> Self:
        return super().__irshift__(other)

    # def __rrshift__(self, other) -> Self:
    #     return super().__rrshift__(other)


def _has_foreign_ufunc(value):
    override = getattr(type(value), "__array_ufunc__", None)
    return override is not None and override is not np.ndarray.__array_ufunc__ and not isinstance(value, Array)
