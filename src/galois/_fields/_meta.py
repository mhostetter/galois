"""
A module that defines the metaclass for the abstract base class FieldArray.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable
from typing import TYPE_CHECKING

import numpy as np
from typing_extensions import Literal

from .._domains._meta import ArrayMeta
from .._modular import totatives
from .._polys import Poly
from .._polys._conversions import integer_to_poly, poly_to_str
from ._arithmetic import configure_arithmetic
from ._normal_element import normal_element as get_normal_element
from ._normal_element import normal_elements as get_normal_elements
from ._operations import register_operations

# Obtain forward references
if TYPE_CHECKING:
    from ._array import FieldArray
    from ._lookup import LookupTables


class FieldArrayMeta(ArrayMeta):
    """
    A metaclass that provides documented class properties for `FieldArray` subclasses.
    """

    _calculation_caches: dict[tuple[int, int, int], dict[Hashable, Callable]] = {}

    def __init__(cls, name: str, bases: tuple[type, ...], namespace: dict[str, object], **kwargs) -> None:
        super().__init__(name, bases, namespace, **kwargs)
        cls._degree: int = kwargs.get("degree", 1)
        cls._irreducible_poly_int: int = kwargs.get("irreducible_poly_int", 0)
        cls._primitive_element: int = kwargs.get("primitive_element", 0)
        cls._is_primitive_poly: bool | None = kwargs.get("is_primitive_poly")
        cls._is_prime_field = cls._degree == 1
        cls._prime_subfield = cls if cls._is_prime_field else kwargs["prime_subfield"]
        cls._tables: LookupTables | None = None

        # Prime fields are their own coefficient field. Bind their operations
        # before constructing the polynomial, including during GF2 bootstrap.
        if cls._order != 0:
            _initialize_field_arithmetic(cls)

        cls._irreducible_poly = Poly(cls._irreducible_poly_int, field=cls._prime_subfield)
        _set_field_names(cls)

    def __hash__(cls) -> int:
        t = (cls.characteristic, cls.degree, cls._irreducible_poly_int, int(cls._primitive_element))
        return hash(t)

    ###############################################################################
    # Class properties
    ###############################################################################

    @property
    def properties(cls) -> str:
        """
        A formatted string of relevant properties of the Galois field.

        Examples:
            .. ipython:: python

                GF = galois.GF(7**5)
                print(GF.properties)

        Group:
            String representation

        Order:
            30
        """
        string = "Galois Field:"
        string += f"\n  name: {cls.name}"
        string += f"\n  characteristic: {cls.characteristic}"
        string += f"\n  degree: {cls.degree}"
        string += f"\n  order: {cls.order}"
        string += f"\n  irreducible_poly: {cls._irreducible_poly_str}"
        string += f"\n  is_primitive_poly: {cls.is_primitive_poly}"
        string += f"\n  primitive_element: {cls._primitive_element_str}"

        return string

    @property
    def name(cls) -> str:
        """
        The finite field's name as a string `GF(p)` or `GF(p^m)`.

        Examples:
            .. ipython:: python

                galois.GF(2).name
                galois.GF(2**8).name
                galois.GF(31).name
                galois.GF(7**5).name
        """
        return super().name

    @property
    def characteristic(cls) -> int:
        r"""
        The prime characteristic $p$ of the Galois field $\mathrm{GF}(p^m)$.

        Notes:
            Adding $p$ copies of any element will always result in 0.

        Examples:
            .. ipython:: python

                galois.GF(2).characteristic
                galois.GF(2**8).characteristic
                galois.GF(31).characteristic
                galois.GF(7**5).characteristic
        """
        return super().characteristic

    @property
    def degree(cls) -> int:
        r"""
        The extension degree $m$ of the Galois field $\mathrm{GF}(p^m)$.

        Notes:
            The degree is a positive integer. For prime fields, the degree is 1.

        Examples:
            .. ipython:: python

                galois.GF(2).degree
                galois.GF(2**8).degree
                galois.GF(31).degree
                galois.GF(7**5).degree
        """
        return cls._degree

    @property
    def order(cls) -> int:
        r"""
        The order $p^m$ of the Galois field $\mathrm{GF}(p^m)$.

        Notes:
            The order of the field is equal to the field's size.

        Examples:
            .. ipython:: python

                galois.GF(2).order
                galois.GF(2**8).order
                galois.GF(31).order
                galois.GF(7**5).order
        """
        return super().order

    @property
    def irreducible_poly(cls) -> Poly:
        r"""
        The irreducible polynomial $f(x)$ of the Galois field $\mathrm{GF}(p^m)$.

        Notes:
            The irreducible polynomial is of degree $m$ over $\mathrm{GF}(p)$.

        Examples:
            .. ipython:: python

                galois.GF(2).irreducible_poly
                galois.GF(2**8).irreducible_poly
                galois.GF(31).irreducible_poly
                galois.GF(7**5).irreducible_poly
        """
        return cls._irreducible_poly

    @property
    def is_primitive_poly(cls) -> bool:
        r"""
        Indicates whether the :attr:`~galois.FieldArray.irreducible_poly` is a primitive polynomial.

        Notes:
            If the irreducible polynomial is primitive, then $x$ is a primitive element of the finite field.

        Examples:
            The default $\mathrm{GF}(2^8)$ field uses a primitive polynomial.

            .. ipython:: python

                GF = galois.GF(2**8)
                print(GF.properties)
                assert GF.is_primitive_poly

            The $\mathrm{GF}(2^8)$ field from AES uses a non-primitive polynomial.

            .. ipython:: python

                GF = galois.GF(2**8, irreducible_poly="x^8 + x^4 + x^3 + x + 1")
                print(GF.properties)
                assert not GF.is_primitive_poly
        """
        return cls._is_primitive_poly

    @property
    def elements(cls) -> FieldArray:
        r"""
        All of the finite field's elements $\{0, \dots, p^m-1\}$.

        Examples:
            All elements of the prime field $\mathrm{GF}(31)$ in increasing order.

            .. ipython-with-reprs:: int,power

                GF = galois.GF(31)
                GF.elements

            All elements of the extension field $\mathrm{GF}(5^2)$ in lexicographical order.

            .. ipython-with-reprs:: int,poly,power

                GF = galois.GF(5**2)
                GF.elements

        Group:
            Elements

        Order:
            22
        """
        return super().elements

    @property
    def units(cls) -> FieldArray:
        r"""
        All of the finite field's units $\{1, \dots, p^m-1\}$.

        Notes:
            A unit is an element with a multiplicative inverse.

        Examples:
            All units of the prime field $\mathrm{GF}(31)$ in increasing order.

            .. ipython-with-reprs:: int,power

                GF = galois.GF(31)
                GF.units

            All units of the extension field $\mathrm{GF}(5^2)$ in lexicographical order.

            .. ipython-with-reprs:: int,poly,power

                GF = galois.GF(5**2)
                GF.units

        Group:
            Elements

        Order:
            22
        """
        return cls.Range(1, cls.order, step=1)

    @property
    def primitive_element(cls) -> FieldArray:
        r"""
        A primitive element of the finite field $\mathrm{GF}(p^m)$.

        Notes:
            A primitive element $\alpha$ is a generator of the multiplicative group
            $\mathrm{GF}(p^m)^\times$, which has order $p^m - 1$. Equivalently, every nonzero
            field element can be written as $\alpha^k$ for some integer $k$.

        See Also:
            galois.is_primitive_element

        Examples:
            The smallest primitive element of the prime field $\mathrm{GF}(31)$.

            .. ipython-with-reprs:: int,power

                GF = galois.GF(31)
                GF.primitive_element

            The smallest primitive element of the extension field $\mathrm{GF}(5^2)$.

            .. ipython-with-reprs:: int,poly,power

                GF = galois.GF(5**2)
                GF.primitive_element

        Group:
            Elements

        Order:
            22
        """
        return cls(cls._primitive_element)

    @property
    def primitive_elements(cls) -> FieldArray:
        r"""
        All primitive elements of the finite field $\mathrm{GF}(p^m)$.

        Notes:
            A primitive element $\alpha$ is a generator of the multiplicative group
            $\mathrm{GF}(p^m)^\times$, which has order $p^m - 1$. Equivalently, every nonzero
            field element can be written as $\alpha^k$ for some integer $k$.

        See Also:
            galois.is_primitive_element

        Examples:
            All primitive elements of the prime field $\mathrm{GF}(31)$ in increasing order.

            .. ipython-with-reprs:: int,power

                GF = galois.GF(31)
                GF.primitive_elements

            All primitive elements of the extension field $\mathrm{GF}(5^2)$ in lexicographical order.

            .. ipython-with-reprs:: int,poly,power

                GF = galois.GF(5**2)
                GF.primitive_elements

        Group:
            Elements

        Order:
            22
        """
        if not hasattr(cls, "_primitive_elements"):
            n = cls.order - 1
            powers = np.array(totatives(n))
            cls._primitive_elements = np.sort(cls.primitive_element**powers)
        return cls._primitive_elements.copy()

    @property
    def normal_element(cls) -> FieldArray | None:
        r"""
        A normal element of the finite field $\mathrm{GF}(p^m)$.

        Notes:
            A normal element $\beta$ is one whose Frobenius conjugates

            $$
            \{\beta, \beta^p, \beta^{p^2}, \dots, \beta^{p^{m-1}}\}
            $$

            form a basis of $\mathrm{GF}(p^m)$ over its base field $\mathrm{GF}(p)$.
            Prime fields ($m = 1$) have no nontrivial normal elements.

        See Also:
            galois.is_normal_element

        Examples:
            The smallest normal element of the extension field $\mathrm{GF}(5^2)$.

            .. ipython-with-reprs:: int,poly,power

                GF = galois.GF(5**2)
                GF.normal_element

        Group:
            Elements

        Order:
            22
        """
        if not hasattr(cls, "_normal_element"):
            if cls.is_prime_field:
                normal_element = None
            else:
                # Finding one is faster than selecting the first from the list of all normal elements
                beta = get_normal_element(cls.irreducible_poly)
                normal_element = cls.Vector(beta.coefficients(cls.degree))
            cls._normal_element = normal_element
        return cls._normal_element

    @property
    def normal_elements(cls) -> FieldArray:
        r"""
        All normal elements of the finite field $\mathrm{GF}(p^m)$.

        Notes:
            A normal element $\beta$ is one whose Frobenius conjugates

            $$
            \{\beta, \beta^p, \beta^{p^2}, \dots, \beta^{p^{m-1}}\}
            $$

            form a basis of $\mathrm{GF}(p^m)$ over its base field $\mathrm{GF}(p)$.
            Prime fields ($m = 1$) have no nontrivial normal elements.

        See Also:
            galois.is_normal_element

        Examples:
            All normal elements of the extension field $\mathrm{GF}(5^2)$ in lexicographical order.

            .. ipython-with-reprs:: int,poly,power

                GF = galois.GF(5**2)
                GF.normal_elements

        Group:
            Elements

        Order:
            22
        """
        if not hasattr(cls, "_normal_elements"):
            if cls.is_prime_field:
                normal_elements = cls([])
            else:
                betas = get_normal_elements(cls.irreducible_poly)
                normal_elements = [cls.Vector(beta.coefficients(cls.degree)) for beta in betas]
            cls._normal_elements = normal_elements
        return cls._normal_elements.copy()

    @property
    def squares(cls) -> FieldArray:
        r"""
        All squares in the finite field.

        Notes:
            An element $x$ in $\mathrm{GF}(p^m)$ is a *square* if there exists a $y$ such that
            $y^2 = x$ in the field.

        See Also:
            is_square

        Examples:
            In fields with characteristic 2, every element is a square (with two identical square roots).

            .. ipython-with-reprs:: int,poly,power

                GF = galois.GF(2**3)
                x = GF.squares; x
                y1 = np.sqrt(x); y1
                y2 = -y1; y2
                assert np.array_equal(y1 ** 2, x)
                assert np.array_equal(y2 ** 2, x)

            In fields with characteristic greater than 2, exactly half of the nonzero elements are squares
            (with two unique square roots).

            .. ipython-with-reprs:: int,power

                GF = galois.GF(11)
                x = GF.squares; x
                y1 = np.sqrt(x); y1
                y2 = -y1; y2
                assert np.array_equal(y1 ** 2, x)
                assert np.array_equal(y2 ** 2, x)

        Group:
            Elements

        Order:
            22
        """
        x = cls.elements
        is_square = x.is_square()
        return x[is_square]

    @property
    def non_squares(cls) -> FieldArray:
        r"""
        All non-squares in the Galois field.

        Notes:
            An element $x$ in $\mathrm{GF}(p^m)$ is a *non-square* if there does not exist a $y$
            such that $y^2 = x$ in the field.

        See Also:
            is_square

        Examples:
            In fields with characteristic 2, no elements are non-squares.

            .. ipython-with-reprs:: int,poly,power

                GF = galois.GF(2**3)
                GF.non_squares

            In fields with characteristic greater than 2, exactly half of the nonzero elements are non-squares.

            .. ipython-with-reprs:: int,power

                GF = galois.GF(11)
                GF.non_squares

        Group:
            Elements

        Order:
            22
        """
        x = cls.elements
        is_square = x.is_square()
        return x[~is_square]

    @property
    def is_prime_field(cls) -> bool:
        """
        Indicates if the finite field is a prime field, having prime order.

        Examples:
            .. ipython:: python

                assert galois.GF(2).is_prime_field
                assert not galois.GF(2**8).is_prime_field
                assert galois.GF(31).is_prime_field
                assert not galois.GF(7**5).is_prime_field
        """
        return cls._is_prime_field

    @property
    def is_extension_field(cls) -> bool:
        """
        Indicates if the finite field is an extension field, having prime power order.

        Examples:
            .. ipython:: python

                assert not galois.GF(2).is_extension_field
                assert galois.GF(2**8).is_extension_field
                assert not galois.GF(31).is_extension_field
                assert galois.GF(7**5).is_extension_field
        """
        return cls._degree > 1

    @property
    def prime_subfield(cls) -> type[FieldArray]:
        r"""
        The prime subfield $\mathrm{GF}(p)$ of the extension field $\mathrm{GF}(p^m)$.

        Notes:
            For the prime field $\mathrm{GF}(p)$, the prime subfield is itself.

        Examples:
            .. ipython:: python

                galois.GF(2).prime_subfield
                galois.GF(2**8).prime_subfield
                galois.GF(31).prime_subfield
                galois.GF(7**5).prime_subfield
        """
        return cls._prime_subfield

    @property
    def dtypes(cls) -> list[type[np.generic]]:
        r"""
        List of valid integer :class:`numpy.dtype` values that are compatible with this finite field.

        Notes:
            Creating an array with an unsupported dtype will raise a `TypeError` exception.

            For finite fields whose elements cannot be represented with :attr:`numpy.int64`, the only valid data type
            is :class:`numpy.object_`.

        Examples:
            For small finite fields, all integer data types are acceptable, with the exception of :attr:`numpy.uint64`.
            This is because all arithmetic is done using :attr:`numpy.int64`.

            .. ipython:: python

                GF = galois.GF(31); GF.dtypes

            Some data types are too small for certain finite fields, such as :attr:`numpy.int16` for
            $\mathrm{GF}(7^5)$.

            .. ipython:: python

                GF = galois.GF(7**5); GF.dtypes

            Large fields must use :class:`numpy.object_` which uses Python :class:`int` for its unlimited size.

            .. ipython:: python

                GF = galois.GF(2**100); GF.dtypes
                GF = galois.GF(36893488147419103183); GF.dtypes

        Group:
            Arithmetic compilation

        Order:
            32
        """
        return super().dtypes

    @property
    def element_repr(cls) -> Literal["int", "poly", "power"]:
        r"""
        The current finite field element representation.

        Notes:
            This can be changed with :meth:`~galois.FieldArray.repr`. See :doc:`/basic-usage/element-representation`
            for a further discussion.

        Examples:
            The default element representation is the integer representation.

            .. ipython:: python

                GF = galois.GF(3**2)
                x = GF.elements; x
                GF.element_repr

            Permanently modify the element representation by calling :meth:`~galois.FieldArray.repr`.

            .. ipython:: python

                GF.repr("poly");
                x
                GF.element_repr
                @suppress
                GF.repr()

        Group:
            Element representation

        Order:
            31
        """
        return super().element_repr

    @property
    def ufunc_mode(cls) -> Literal["jit-lookup", "jit-calculate", "python-calculate"] | None:
        """
        The current ufunc compilation mode for this :class:`~galois.FieldArray` subclass.
        The mode is `None` on abstract classes and during initialization until a mode is selected.

        Notes:
            Use :meth:`~galois.FieldArray.compile` to select the mode shared by all arrays of this class.

        Examples:
            Fields of order 3 through $2^{20}$ inclusive use lookup tables by default.

            .. ipython:: python

                galois.GF(65537).ufunc_mode
                galois.GF(2**16).ufunc_mode

            Fields with order greater than $2^{20}$ are compiled, by default, using explicit calculation for
            memory savings. The field elements and arithmetic must still fit within :attr:`numpy.int64`.

            .. ipython:: python

                galois.GF(2147483647).ufunc_mode
                galois.GF(2**32).ufunc_mode

            Fields whose elements and arithmetic cannot fit within :attr:`numpy.int64` use pure-Python explicit
            calculation.

            .. ipython:: python

                galois.GF(36893488147419103183).ufunc_mode
                galois.GF(2**100).ufunc_mode

        Group:
            Arithmetic compilation

        Order:
            32
        """
        return super().ufunc_mode

    @property
    def ufunc_modes(cls) -> list[str]:
        """
        All supported ufunc compilation modes for this :class:`~galois.FieldArray` subclass.
        Abstract classes report an empty list.

        Notes:
            Use :meth:`~galois.FieldArray.compile` to select the mode shared by all arrays of this class.

        Examples:
            Except for :class:`~galois.GF2`, fields whose elements and arithmetic fit within :attr:`numpy.int64`
            support both lookup tables and explicit calculation. :class:`~galois.GF2` uses explicit calculation.

            .. ipython:: python

                galois.GF(65537).ufunc_modes
                galois.GF(2**32).ufunc_modes

            Fields whose elements and arithmetic cannot fit within :attr:`numpy.int64` may only use pure-Python explicit
            calculation.

            .. ipython:: python

                galois.GF(36893488147419103183).ufunc_modes
                galois.GF(2**100).ufunc_modes

        Group:
            Arithmetic compilation

        Order:
            32
        """
        return super().ufunc_modes

    @property
    def default_ufunc_mode(cls) -> Literal["jit-lookup", "jit-calculate", "python-calculate"] | None:
        """
        The default ufunc compilation mode for this :class:`~galois.FieldArray` subclass.
        Abstract classes report `None`.

        Notes:
            Use :meth:`~galois.FieldArray.compile` to select the mode shared by all arrays of this class.

        Examples:
            Fields of order 3 through $2^{20}$ inclusive use lookup tables by default.

            .. ipython:: python

                galois.GF(65537).default_ufunc_mode
                galois.GF(2**16).default_ufunc_mode

            Fields with order greater than $2^{20}$ are compiled, by default, using explicit calculation for
            memory savings. The field elements and arithmetic must still fit within :attr:`numpy.int64`.

            .. ipython:: python

                galois.GF(2147483647).default_ufunc_mode
                galois.GF(2**32).default_ufunc_mode

            Fields whose elements and arithmetic cannot fit within :attr:`numpy.int64` use pure-Python explicit
            calculation.

            .. ipython:: python

                galois.GF(36893488147419103183).default_ufunc_mode
                galois.GF(2**100).default_ufunc_mode

        Group:
            Arithmetic compilation

        Order:
            32
        """
        return super().default_ufunc_mode


def _initialize_field_arithmetic(field: type[FieldArray]) -> None:
    """
    Apply arithmetic constraints and bind operations for a concrete field.
    """
    # Odd-characteristic products must fit the int64 calculation loop. Binary
    # extensions multiply bit polynomials, so only the storage bound applies.
    if field.characteristic != 2 and (field.order - 1) ** 2 > np.iinfo(np.int64).max:
        field._dtypes = [np.object_]

    # Only explicit calculations are independent of the choice of generator.
    key = (field.characteristic, field.degree, field._irreducible_poly_int)
    field._calculate_kernel_cache = FieldArrayMeta._calculation_caches.setdefault(key, field._calculate_kernel_cache)
    configure_arithmetic(field)
    register_operations(field)


def _set_field_names(field: type[FieldArray]) -> None:
    """
    Format the defining parameters independently of the active element representation.
    """
    p = field.characteristic
    field._order_str = str(p) if field.is_prime_field else f"{p}^{field.degree}"
    field._primitive_element_str = poly_to_str(integer_to_poly(int(field._primitive_element), p))
    field._irreducible_poly_str = poly_to_str(integer_to_poly(field._irreducible_poly_int, p))
    field._name = f"GF({field._order_str})"
    field._long_name = (
        f"GF({field._order_str}, primitive_element={field._primitive_element_str!r}, "
        f"irreducible_poly={field._irreducible_poly_str!r})"
    )
