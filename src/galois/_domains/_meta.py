"""
A module that defines the metaclass for the abstract base class Array.
"""

from __future__ import annotations

import abc
import inspect
from collections.abc import Callable, Hashable
from typing import TYPE_CHECKING

import numpy as np
from typing_extensions import Literal

# Obtain forward references
if TYPE_CHECKING:
    from ._array import Array
    from ._dispatch import ExecutionMode

DTYPES = [np.uint8, np.uint16, np.uint32, np.int8, np.int16, np.int32, np.int64]


def _storage_dtypes(order: int) -> list[type[np.generic]]:
    """
    Return storage types that can represent every integer in [0, order), in preference order.
    """
    return [dtype for dtype in DTYPES if np.iinfo(dtype).max >= order - 1] or [np.object_]


class ArrayMeta(abc.ABCMeta):
    """
    A metaclass that provides class properties for `Array` subclasses.
    """

    def __new__(mcs, name: str, bases: tuple[type, ...], namespace: dict[str, object], **kwargs) -> ArrayMeta:
        # Consume domain metadata here so it never reaches ndarray.__init_subclass__.
        return super().__new__(mcs, name, bases, namespace)

    def __init__(cls, name: str, bases: tuple[type, ...], namespace: dict[str, object], **kwargs) -> None:
        super().__init__(name, bases, namespace, **kwargs)
        cls._characteristic: int = kwargs.get("characteristic", 0)
        cls._order: int = kwargs.get("order", 0)
        cls._dtypes = _storage_dtypes(cls._order)

        # Concrete domains select supported modes. Only compile() activates one.
        cls._ufunc_modes: list[ExecutionMode] = []
        cls._default_ufunc_mode: ExecutionMode | None = None
        cls._ufunc_mode: ExecutionMode | None = None

        cls._name = "Undefined"
        cls._long_name = None

        # Lookup kernels capture this domain's tables. Explicit calculations may
        # be shared by subclasses with identical arithmetic.
        cls._lookup_kernel_cache: dict[Hashable, Callable] = {}
        cls._calculate_kernel_cache: dict[Hashable, Callable] = {}

        # Class variables needed when displaying elements with fixed width
        cls._element_repr = kwargs.get("repr", "int")
        cls._element_fixed_width = None
        cls._element_fixed_width_counter = 0

    def __repr__(cls) -> str:
        name = cls.__name__ if cls._order == 0 else cls._long_name or cls.name
        return f"<class 'galois.{name}'>"

    def __dir__(cls) -> list[str]:
        """
        Add class properties from the metaclass onto the new Array class's dir().
        """
        metaclass = type(cls)
        class_properties = [
            item for item in dir(metaclass) if item[0] != "_" and inspect.isdatadescriptor(getattr(metaclass, item))
        ]
        return sorted(list(super().__dir__()) + class_properties)

    ###############################################################################
    # Class properties
    ###############################################################################

    @property
    def name(cls) -> str:
        """
        The name of the domain.
        """
        return cls._name

    @property
    def characteristic(cls) -> int:
        """
        The characteristic of the domain.
        """
        return cls._characteristic

    @property
    def order(cls) -> int:
        """
        The number of elements in the domain.
        """
        return cls._order

    @property
    def elements(cls) -> Array:
        """
        All elements of the domain.
        """
        return cls.Range(0, cls.order, step=1)

    @property
    def dtypes(cls) -> list[type[np.generic]]:
        """
        List of valid integer :class:`numpy.dtype` values that are compatible with this domain.
        """
        return cls._dtypes

    @property
    def element_repr(cls) -> Literal["int", "poly", "power"]:
        """
        The current element representation of the domain.
        """
        return cls._element_repr

    @property
    def ufunc_mode(cls) -> Literal["jit-lookup", "jit-calculate", "python-calculate"] | None:
        """
        The current compilation mode of the domain.
        The mode is `None` on abstract classes and during initialization until a mode is selected.
        """
        return cls._ufunc_mode

    @property
    def ufunc_modes(cls) -> list[str]:
        """
        All supported compilation modes of the domain.
        Abstract classes report an empty list.
        """
        return cls._ufunc_modes

    @property
    def default_ufunc_mode(cls) -> Literal["jit-lookup", "jit-calculate", "python-calculate"] | None:
        """
        The default compilation mode of the domain.
        Abstract classes report `None`.
        """
        return cls._default_ufunc_mode
