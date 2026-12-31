"""
A module containing a class for univariate polynomials over finite fields.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import NoReturn, overload

import numpy as np
from typing_extensions import Literal, Self

from .._domains import Array
from .._helper import export, verify_isinstance, verify_issubclass
from .._options import get_printoptions
from ..typing import ArrayLike, ElementLike, PolyLike
from . import _binary, _dense, _sparse
from ._conversions import (
    _to_latex,
    integer_to_degree,
    integer_to_poly,
    poly_to_integer,
    poly_to_str,
    sparse_poly_to_integer,
    sparse_poly_to_str,
    str_to_sparse_poly,
)
from ._fields import default_field

# Values were obtained by running scripts/sparse_poly_performance_test.py
SPARSE_VS_DENSE_POLY_FACTOR = 0.00_125  # 1.25% density
SPARSE_VS_DENSE_POLY_MIN_COEFFS = int(1 / SPARSE_VS_DENSE_POLY_FACTOR)


def _is_gf2(field: type[Array]) -> bool:
    # Only GF2 itself opts into binary polynomials, not subclasses inheriting the marker.
    return vars(field).get("_is_gf2", False)


@export
class Poly:
    r"""
    A univariate polynomial $f(x)$ over $\mathrm{GF}(p^m)$.

    Examples:
        Create a polynomial over $\mathrm{GF}(2)$.

        .. ipython:: python

            f = galois.Poly("x^3 + x + 1"); f
            assert f == galois.Poly([1, 0, 1, 1]) == galois.Poly(0b1011) == galois.Poly(f)

        Create a polynomial over $\mathrm{GF}(3^5)$.

        .. ipython:: python

            GF = galois.GF(3**5)
            galois.Poly([124, 0, 223, 0, 0, 15], field=GF)

        See :doc:`/basic-usage/poly` and :doc:`/basic-usage/poly-arithmetic` for more examples.

    Group:
        polys
    """

    __slots__ = ["_field", "_degrees", "_coeffs", "_nonzero_degrees", "_nonzero_coeffs", "_integer", "_degree", "_type"]

    # Special private attributes that are once computed. There are three arithmetic types for polynomials: "dense",
    # "binary", and "sparse". All types define _field, "dense" defines _coeffs, "binary" defines "_integer", and
    # "sparse" defines _nonzero_degrees and _nonzero_coeffs. The other properties are created when needed.
    _field: type[Array]
    _degrees: np.ndarray
    _coeffs: Array
    _nonzero_degrees: np.ndarray
    _nonzero_coeffs: Array
    _integer: int
    _degree: int
    _type: Literal["dense", "binary", "sparse"]

    # Increase my array priority so numpy will call my __radd__ instead of its own __add__
    __array_priority__ = 100

    def __init__(
        self,
        poly_like: PolyLike,
        field: type[Array] | None = None,
        order: Literal["desc", "asc"] = "desc",
    ) -> None:
        r"""
        Creates a polynomial $f(x)$ over $\mathrm{GF}(p^m)$.

        The polynomial $f(x) = a_d x^d + a_{d-1} x^{d-1} + \dots + a_1 x + a_0$ with degree $d$ has
        coefficients $\{a_{d}, a_{d-1}, \dots, a_1, a_0\}$ in $\mathrm{GF}(p^m)$.

        Arguments:
            poly_like: A :data:`~galois.typing.PolyLike` value.

                - A sequence of coefficients, highest degree first by default.
                - A string such as `"3x^2 + x + 1"`. Exponents accept `^` or `**`, and multiplication signs are optional.
                - A nonnegative integer whose base-$q$ digits are the coefficients, where $q$ is the field order.
                  For example, `Poly(11)` and `Poly("x^3 + x + 1")` are equal over the binary field.
                - An existing polynomial, preserving its field.

            field: The coefficient field. Inferred from a field array or polynomial, otherwise defaults to
                :class:`~galois.GF2`. An explicit field converts array coefficients and must match an existing polynomial.
            order: The degree order for coefficient sequences only.

                - `"desc"` (default): The first element of the sequence is the highest degree coefficient,
                  i.e. $\{a_d, a_{d-1}, \dots, a_1, a_0\}$.
                - `"asc"`: The first element of the sequence is the lowest degree coefficient,
                  i.e. $\{a_0, a_1, \dots,  a_{d-1}, a_d\}$.
        """
        verify_issubclass(field, Array, optional=True)
        verify_isinstance(order, str)
        if order not in ("desc", "asc"):
            raise ValueError(f"Argument 'order' must be either 'desc' or 'asc', not {order!r}.")
        if order == "asc" and isinstance(poly_like, (int, str, Poly)):
            raise ValueError("Ascending order only applies to coefficient sequences.")

        if isinstance(poly_like, int):
            if poly_like < 0:
                raise ValueError(f"The integer representation must be non-negative, not {poly_like}.")
            self._integer = poly_like
            self._field = default_field() if field is None else field
            self._type = "binary" if _is_gf2(self._field) else "dense"
            return

        if isinstance(poly_like, str):
            degrees, values = str_to_sparse_poly(poly_like)
            self._init_degrees(degrees, values, field)
            return

        if isinstance(poly_like, Poly):
            if field is not None and field is not poly_like.field:
                raise ValueError("The specified field must match the polynomial's field.")
            # Preserve lazy integer and sparse representations without materializing dense coefficients.
            for attr in Poly.__slots__:
                if hasattr(poly_like, attr):
                    setattr(self, attr, getattr(poly_like, attr))
            return

        verify_isinstance(poly_like, (list, tuple, np.ndarray))
        if isinstance(poly_like, np.ndarray) and poly_like.ndim > 1:
            raise ValueError(f"Argument 'poly_like' can have dimension at most 1, not {poly_like.ndim}.")

        self._coeffs, self._field = _convert_coeffs(poly_like, field)

        if self._coeffs.ndim == 0:
            self._coeffs = np.atleast_1d(self._coeffs)
        if order == "asc":
            self._coeffs = np.flip(self._coeffs)  # Ensure it's in descending-degree order
        if self._coeffs.size and self._coeffs[0] == 0:
            self._coeffs = np.trim_zeros(self._coeffs, "f")  # Remove leading zeros
        if self._coeffs.size == 0:
            self._coeffs = self._field([0])

        if _is_gf2(self._field):
            # Binary arithmetic is always faster than dense arithmetic
            self._type = "binary"
            # Compute the integer value so we're ready for arithmetic computations
            int(self)
        else:
            self._type = "dense"

    ###############################################################################
    # Alternate constructors
    ###############################################################################

    @classmethod
    def Random(
        cls,
        degree: int,
        seed: int | np.integer | np.random.Generator | None = None,
        field: type[Array] | None = None,
    ) -> Self:
        r"""
        Constructs a random polynomial over $\mathrm{GF}(p^m)$ with degree $d$.

        Arguments:
            degree: The degree of the polynomial.
            seed: Non-negative integer used to initialize the PRNG. The default is `None` which means that
                unpredictable entropy will be pulled from the OS to be used as the seed.
                A :class:`numpy.random.Generator` can also be passed.
            field: The Galois field $\mathrm{GF}(p^m)$ the polynomial is over. The default is `None` which
                corresponds to :class:`~galois.GF2`.

        Returns:
            The polynomial $f(x)$.

        Examples:
            Construct a random degree-5 polynomial over $\mathrm{GF}(2)$.

            .. ipython:: python

                galois.Poly.Random(5)

            Construct a random degree-5 polynomial over $\mathrm{GF}(3^5)$ with a given seed. This produces
            repeatable results.

            .. ipython:: python

                GF = galois.GF(3**5)
                galois.Poly.Random(5, seed=123456789, field=GF)
                galois.Poly.Random(5, seed=123456789, field=GF)

            Construct multiple polynomials with one global seed.

            .. ipython:: python

                rng = np.random.default_rng(123456789)
                galois.Poly.Random(5, seed=rng, field=GF)
                galois.Poly.Random(5, seed=rng, field=GF)
        """
        verify_isinstance(degree, int)
        verify_isinstance(seed, (int, np.integer, np.random.Generator), optional=True)
        verify_issubclass(field, Array, optional=True)

        field = default_field() if field is None else field
        if seed is not None:
            if isinstance(seed, int) and not seed >= 0:
                raise ValueError(f"Argument 'seed' must be non-negative, not {seed}.")
        if not degree >= 0:
            raise ValueError(f"Argument 'degree' must be non-negative, not {degree}.")

        rng = np.random.default_rng(
            seed
        )  # Make the seed a PRNG object so it can "step" its state if the below "if" statement is invoked
        coeffs = field.Random(degree + 1, seed=rng)
        if coeffs[0] == 0:
            coeffs[0] = field.Random(low=1, seed=rng)  # Ensure leading coefficient is non-zero

        return Poly(coeffs)

    @classmethod
    def Degrees(
        cls,
        degrees: Sequence[int] | np.ndarray,
        coeffs: ArrayLike | None = None,
        field: type[Array] | None = None,
    ) -> Self:
        r"""
        Constructs a polynomial over $\mathrm{GF}(p^m)$ from its non-zero degrees.

        Arguments:
            degrees: The polynomial degrees with non-zero coefficients.
            coeffs: The corresponding non-zero polynomial coefficients. The default is `None` which corresponds to
                all ones.
            field: The Galois field $\mathrm{GF}(p^m)$ the polynomial is over.

                - :data:`None` (default): If the coefficients are an :class:`~galois.Array`, they won't be modified.
                  If the coefficients are not explicitly in a Galois field, they are assumed to be from
                  $\mathrm{GF}(2)$ and are converted using `galois.GF2(coeffs)`.
                - :class:`~galois.Array` subclass: The coefficients are explicitly converted to this Galois field
                  using `field(coeffs)`.

        Returns:
            The polynomial $f(x)$.

        Examples:
            Construct a polynomial over $\mathrm{GF}(2)$ by specifying the degrees with non-zero coefficients.

            .. ipython:: python

                galois.Poly.Degrees([3, 1, 0])

            Construct a polynomial over $\mathrm{GF}(3^5)$ by specifying the degrees with non-zero coefficients
            and their coefficient values.

            .. ipython:: python

                GF = galois.GF(3**5)
                galois.Poly.Degrees([3, 1, 0], coeffs=[214, 73, 185], field=GF)
        """
        verify_isinstance(degrees, (list, tuple, np.ndarray))
        verify_isinstance(coeffs, (list, tuple, np.ndarray, Array), optional=True)
        if not (field is None or issubclass(field, Array)):
            raise TypeError(f"Argument 'field' must be a Array subclass, not {type(field)}.")

        obj = object.__new__(cls)
        obj._init_degrees(degrees, coeffs, field)
        return obj

    def _init_degrees(
        self, degrees: Sequence[int] | np.ndarray, coeffs: ArrayLike | None, field: type[Array] | None
    ) -> None:
        """
        Initialize from explicit degrees or a parsed polynomial expression.
        """
        degrees = np.array(degrees, dtype=np.int64)
        coeffs = [1] * len(degrees) if coeffs is None else coeffs
        coeffs, field = _convert_coeffs(coeffs, field)

        if not degrees.ndim <= 1:
            raise ValueError(f"Argument 'degrees' can have dimension at most 1, not {degrees.ndim}.")
        if not degrees.size == np.unique(degrees).size:
            raise ValueError(f"Argument 'degrees' must have unique entries, not {degrees}.")
        if not np.all(degrees >= 0):
            raise ValueError(f"Argument 'degrees' must have non-negative values, not {degrees}.")
        if not coeffs.ndim <= 1:
            raise ValueError(f"Argument 'coeffs' can have dimension at most 1, not {coeffs.ndim}.")
        if not degrees.size == coeffs.size:
            raise ValueError(
                f"Arguments 'degrees' and 'coeffs' must have the same length, not {degrees.size} and {coeffs.size}."
            )

        # Only keep non-zero coefficients
        idxs = np.nonzero(coeffs)
        degrees = degrees[idxs]
        coeffs = coeffs[idxs]

        # Sort by descending degrees
        idxs = np.argsort(degrees)[::-1]
        degrees = degrees[idxs]
        coeffs = coeffs[idxs]

        self._nonzero_degrees = degrees
        self._nonzero_coeffs = coeffs
        self._field = field

        if _is_gf2(self._field):
            # Binary arithmetic is always faster than dense arithmetic
            self._type = "binary"
            # Compute the integer value so we're ready for arithmetic computations
            int(self)
        elif len(degrees) > 0 and len(degrees) < SPARSE_VS_DENSE_POLY_FACTOR * max(degrees):
            self._type = "sparse"
        else:
            self._type = "dense"

    @classmethod
    def Roots(
        cls,
        roots: ArrayLike,
        multiplicities: Sequence[int] | np.ndarray | None = None,
        field: type[Array] | None = None,
    ) -> Self:
        r"""
        Constructs a monic polynomial over $\mathrm{GF}(p^m)$ from its roots.

        Arguments:
            roots: The roots of the desired polynomial.
            multiplicities: The corresponding root multiplicities. The default is `None` which corresponds to
                all ones.
            field: The Galois field $\mathrm{GF}(p^m)$ the polynomial is over.

                - :data:`None` (default): If the roots are an :class:`~galois.Array`, they won't be modified. If the
                  roots are not explicitly in a Galois field, they are assumed to be from $\mathrm{GF}(2)$ and
                  are converted using `galois.GF2(roots)`.
                - :class:`~galois.Array` subclass: The roots are explicitly converted to this Galois field using
                  `field(roots)`.

        Returns:
            The polynomial $f(x)$.

        Notes:
            The polynomial $f(x)$ with $k$ roots $\{r_1, r_2, \dots, r_k\}$ with multiplicities
            $\{m_1, m_2, \dots, m_k\}$ is

            $$
            f(x)
            &= (x - r_1)^{m_1} (x - r_2)^{m_2} \dots (x - r_k)^{m_k} \\
            &= a_d x^d + a_{d-1} x^{d-1} + \dots + a_1 x + a_0
            $$

            with degree $d = \sum_{i=1}^{k} m_i$.

        Examples:
            Construct a polynomial over $\mathrm{GF}(2)$ from a list of its roots.

            .. ipython:: python

                roots = [0, 0, 1]
                f = galois.Poly.Roots(roots); f
                # Evaluate the polynomial at its roots
                f(roots)

            Construct a polynomial over $\mathrm{GF}(3^5)$ from a list of its roots with specific multiplicities.

            .. ipython:: python

                GF = galois.GF(3**5)
                roots = [121, 198, 225]
                f = galois.Poly.Roots(roots, multiplicities=[1, 2, 1], field=GF); f
                # Evaluate the polynomial at its roots
                f(roots)
        """
        multiplicities = [1] * len(roots) if multiplicities is None else multiplicities
        verify_isinstance(roots, (tuple, list, np.ndarray, Array))
        verify_isinstance(multiplicities, (tuple, list, np.ndarray))
        if not (field is None or issubclass(field, Array)):
            raise TypeError(f"Argument 'field' must be a Array subclass, not {field}.")

        roots, field = _convert_coeffs(roots, field)

        roots = field(roots).flatten()
        if not len(roots) == len(multiplicities):
            raise ValueError(
                f"Arguments 'roots' and 'multiplicities' must have the same length, "
                f"not {len(roots)} and {len(multiplicities)}."
            )

        poly = Poly(1, field=field)
        x = Poly([1, 0], field=field)
        for root, multiplicity in zip(roots, multiplicities):
            poly *= (x - root) ** multiplicity

        return poly

    ###############################################################################
    # Methods
    ###############################################################################

    def coefficients(
        self,
        size: int | None = None,
        order: Literal["desc", "asc"] = "desc",
    ) -> Array:
        """
        Returns the polynomial coefficients in the order and size specified.

        Arguments:
            size: The fixed size of the coefficient array. Zeros will be added for higher-order terms. This value
                must be at least `degree + 1` or a :exc:`ValueError` will be raised. The default is `None`
                which corresponds to `degree + 1`.
            order: The order of the coefficient degrees, either descending (default) or ascending.

        Returns:
            An array of the polynomial coefficients with length `size`, either in descending order or ascending order.

        Notes:
            This accessor is similar to the :attr:`coeffs` property, but it has more settings.
            By default, `Poly.coeffs == Poly.coefficients()`.

        Examples:
            .. ipython:: python

                GF = galois.GF(7)
                f = galois.Poly([3, 0, 5, 2], field=GF); f
                f.coeffs
                f.coefficients()

            Return the coefficients in ascending order.

            .. ipython:: python

                f.coefficients(order="asc")

            Return the coefficients in ascending order with size 8.

            .. ipython:: python

                f.coefficients(8, order="asc")

        Group:
            Coefficients

        Order:
            52
        """
        verify_isinstance(size, int, optional=True)
        verify_isinstance(order, str)
        size = len(self) if size is None else size
        if not size >= len(self):
            raise ValueError(f"Argument 'size' must be at least degree + 1 ({len(self)}), not {size}.")
        if not order in ["desc", "asc"]:
            raise ValueError(f"Argument 'order' must be either 'desc' or 'asc', not {order!r}.")

        coeffs = self.field.Zeros(size)
        coeffs[-len(self) :] = self.coeffs
        if order == "asc":
            coeffs = np.flip(coeffs)

        return coeffs

    def reverse(self) -> Poly:
        r"""
        Returns the $d$-th reversal $x^d f(\frac{1}{x})$ of the polynomial $f(x)$ with
        degree $d$.

        Returns:
            The $n$-th reversal $x^n f(\frac{1}{x})$.

        Notes:
            For a polynomial $f(x) = a_d x^d + a_{d-1} x^{d-1} + \dots + a_1 x + a_0$ with degree $d$,
            the $d$-th reversal is equivalent to reversing the coefficients.

            $$\textrm{rev}_d f(x) = x^d f(x^{-1}) = a_0 x^d + a_{1} x^{d-1} + \dots + a_{d-1} x + a_d$$

        Examples:
            .. ipython:: python

                GF = galois.GF(7)
                f = galois.Poly([5, 0, 3, 4], field=GF); f
                f.reverse()
        """
        if self._type == "sparse":
            return Poly.Degrees(self.degree - self._nonzero_degrees, self._nonzero_coeffs)
        return Poly(self.coeffs[::-1])

    @overload
    def roots(self, return_multiplicities: Literal[False] = False) -> Array: ...

    @overload
    def roots(self, return_multiplicities: Literal[True]) -> tuple[Array, np.ndarray]: ...

    def roots(self, return_multiplicities=False):
        r"""
        Calculates the roots $r$ of the polynomial $f(x)$, such that $f(r) = 0$.

        Arguments:
            return_multiplicities: If `True`, also return the multiplicity of each root. By default, only the unique
                roots are returned.

        Returns:
            - An array of roots of $f(x)$. The roots are ordered in increasing order.
            - The multiplicity of each root. This is only returned if `return_multiplicities=True`.

        Notes:
            This implementation uses Chien's search to find the roots $\{r_1, r_2, \dots, r_k\}$ of the
            degree-$d$ polynomial

            $$f(x) = a_{d}x^{d} + a_{d-1}x^{d-1} + \dots + a_1x + a_0,$$

            where $k \le d$. The roots in the field give the factorization

            $$f(x) = h(x) \prod_{i=1}^{k} (x - r_i)^{m_i},$$

            where $m_i$ is the multiplicity of root $r_i$ and $h(x)$ has no roots in the field.
            In particular, $\sum_{i=1}^{k} m_i \le d$.

            The Galois field elements can be represented as
            $\mathrm{GF}(p^m) = \{0, 1, \alpha, \alpha^2, \dots, \alpha^{p^m-2}\}$, where $\alpha$ is a
            primitive element of $\mathrm{GF}(p^m)$.

            0 is a root of $f(x)$ if $a_0 = 0$. 1 is a root of $f(x)$ if
            $\sum_{j=0}^{d} a_j = 0$. The remaining elements of $\mathrm{GF}(p^m)$ are powers of
            $\alpha$. The following equations calculate $f(\alpha^i)$, where $\alpha^i$ is a
            root of $f(x)$ if $f(\alpha^i) = 0$. Define $\lambda_{i,j} = a_j(\alpha^i)^j$.

            $$
            f(\alpha^i)
            &= a_{d}(\alpha^i)^{d} + \dots + a_1(\alpha^i) + a_0 \\
            &= \lambda_{i,d} + \dots + \lambda_{i,1} + \lambda_{i,0} \\
            &= \sum_{j=0}^{d} \lambda_{i,j}
            $$

            The next power of $\alpha$ can be easily calculated from the previous calculation.

            $$
            f(\alpha^{i+1})
            &= a_{d}(\alpha^{i+1})^{d} + \dots + a_1(\alpha^{i+1}) + a_0 \\
            &= a_{d}(\alpha^i)^{d}\alpha^d + \dots + a_1(\alpha^i)\alpha + a_0 \\
            &= \lambda_{i,d}\alpha^d + \dots + \lambda_{i,1}\alpha + \lambda_{i,0} \\
            &= \sum_{j=0}^{d} \lambda_{i,j}\alpha^j
            $$

        Examples:
            Find the roots of a polynomial over $\mathrm{GF}(2)$.

            .. ipython:: python

                f = galois.Poly.Roots([1, 0], multiplicities=[7, 3]); f
                f.roots()
                f.roots(return_multiplicities=True)

            Find the roots of a polynomial over $\mathrm{GF}(3^5)$.

            .. ipython:: python

                GF = galois.GF(3**5)
                f = galois.Poly.Roots([18, 227, 153], multiplicities=[5, 7, 3], field=GF); f
                f.roots()
                f.roots(return_multiplicities=True)
        """
        verify_isinstance(return_multiplicities, bool)

        roots = _dense.Roots(self.field)(self.nonzero_degrees, self.nonzero_coeffs)

        if not return_multiplicities:
            return roots

        multiplicities = np.array([_root_multiplicity(self, root) for root in roots])
        return roots, multiplicities

    def square_free_factors(self) -> tuple[list[Poly], list[int]]:
        r"""
        Factors the monic polynomial $f(x)$ into a product of square-free polynomials.

        Returns:
            - The list of non-constant, square-free polynomials $h_j(x)$ in the factorization.
            - The list of corresponding multiplicities $j$.

        Raises:
            ValueError: If $f(x)$ is not monic or has degree 0.

        Notes:
            The Square-Free Factorization algorithm factors $f(x)$ into a product of $m$ square-free
            polynomials $h_j(x)$ with multiplicity $j$.

            $$f(x) = \prod_{j=1}^{m} h_j(x)^j$$

            Some $h_j(x) = 1$, but those polynomials are not returned by this function.

            A complete polynomial factorization is implemented in :meth:`~Poly.factors`.

        References:
            - Hachenberger, D. and Jungnickel, D. Topics in Galois Fields. Algorithm 6.1.7.
            - Section 2.1 from https://people.csail.mit.edu/dmoshkov/courses/codes/poly-factorization.pdf

        Examples:
            Suppose $f(x) = x(x^3 + 2x + 4)(x^2 + 4x + 1)^3$ over $\mathrm{GF}(5)$. Each polynomial
            $x$, $x^3 + 2x + 4$, and $x^2 + 4x + 1$ are all irreducible over $\mathrm{GF}(5)$.

            .. ipython:: python

                GF = galois.GF(5)
                a = galois.Poly([1,0], field=GF); a
                assert a.is_irreducible()
                b = galois.Poly([1,0,2,4], field=GF); b
                assert b.is_irreducible()
                c = galois.Poly([1,4,1], field=GF); c
                assert c.is_irreducible()
                f = a * b * c**3; f

            The square-free factorization is $\{x(x^3 + 2x + 4), x^2 + 4x + 1\}$ with multiplicities
            $\{1, 3\}$.

            .. ipython:: python

                f.square_free_factors()
                [a*b, c], [1, 3]

        Group:
            Factorization methods

        Order:
            51
        """
        from ._factor import square_free_factors  # noqa: PLC0415 - Avoid circular import with Poly.

        return square_free_factors(self)

    def distinct_degree_factors(self) -> tuple[list[Poly], list[int]]:
        r"""
        Factors the monic, square-free polynomial $f(x)$ into a product of polynomials whose irreducible factors
        all have the same degree.

        Returns:
            - The list of polynomials $f_i(x)$ whose irreducible factors all have degree $i$.
            - The list of corresponding distinct degrees $i$.

        Raises:
            ValueError: If $f(x)$ is not monic, has degree 0, or is not square-free.

        Notes:
            The Distinct-Degree Factorization algorithm factors a square-free polynomial $f(x)$ with degree
            $d$ into a product of $d$ polynomials $f_i(x)$, where $f_i(x)$ is the product of
            all irreducible factors of $f(x)$ with degree $i$.

            $$f(x) = \prod_{i=1}^{d} f_i(x)$$

            For example, suppose $f(x) = x(x + 1)(x^2 + x + 1)(x^3 + x + 1)(x^3 + x^2 + 1)$ over
            $\mathrm{GF}(2)$, then the distinct-degree factorization is

            $$
            f_1(x) &= x(x + 1) = x^2 + x \\
            f_2(x) &= x^2 + x + 1 \\
            f_3(x) &= (x^3 + x + 1)(x^3 + x^2 + 1) = x^6 + x^5 + x^4 + x^3 + x^2 + x + 1 \\
            f_i(x) &= 1\ \textrm{for}\ i = 4, \dots, 10.
            $$

            Some $f_i(x) = 1$, but those polynomials are not returned by this function. In this example,
            the function returns $\{f_1(x), f_2(x), f_3(x)\}$ and $\{1, 2, 3\}$.

            The Distinct-Degree Factorization algorithm is often applied after the Square-Free Factorization algorithm,
            see :meth:`~Poly.square_free_factors`. A complete polynomial factorization is implemented in
            :meth:`~Poly.factors`.

        References:
            - Hachenberger, D. and Jungnickel, D. Topics in Galois Fields. Algorithm 6.2.2.
            - Section 2.2 from https://people.csail.mit.edu/dmoshkov/courses/codes/poly-factorization.pdf

        Examples:
            From the example in the notes, suppose $f(x) = x(x + 1)(x^2 + x + 1)(x^3 + x + 1)(x^3 + x^2 + 1)$
            over $\mathrm{GF}(2)$.

            .. ipython:: python

                a = galois.Poly([1, 0]); a
                assert a.is_irreducible()
                b = galois.Poly([1, 1]); b
                assert b.is_irreducible()
                c = galois.Poly([1, 1, 1]); c
                assert c.is_irreducible()
                d = galois.Poly([1, 0, 1, 1]); d
                assert d.is_irreducible()
                e = galois.Poly([1, 1, 0, 1]); e
                assert e.is_irreducible()
                f = a * b * c * d * e; f

            The distinct-degree factorization is $\{x(x + 1), x^2 + x + 1, (x^3 + x + 1)(x^3 + x^2 + 1)\}$
            whose irreducible factors have degrees $\{1, 2, 3\}$.

            .. ipython:: python

                f.distinct_degree_factors()
                [a*b, c, d*e], [1, 2, 3]

        Group:
            Factorization methods

        Order:
            51
        """
        from ._factor import distinct_degree_factors  # noqa: PLC0415 - Avoid circular import with Poly.

        return distinct_degree_factors(self)

    def equal_degree_factors(self, degree: int, max_tries: int = 1_000) -> list[Poly]:
        r"""
        Factors the monic, square-free polynomial $f(x)$ of degree $rd$ into a product of $r$
        irreducible factors with degree $d$.

        Arguments:
            degree: The degree $d$ of each irreducible factor of $f(x)$.
            max_tries: The maximum number of attempts to find a non-trivial factor before raising a RuntimeError.

        Returns:
            The list of $r$ irreducible factors $\{g_1(x), \dots, g_r(x)\}$ in lexicographical order.

        Raises:
            ValueError: If $f(x)$ is not monic, has degree 0, or is not square-free.
            RuntimeError: If a non-trivial factor cannot be found within the specified number of attempts.

        Notes:
            The Equal-Degree Factorization algorithm factors a square-free polynomial $f(x)$ with degree
            $rd$ into a product of $r$ irreducible polynomials each with degree $d$. This function
            implements the Cantor-Zassenhaus algorithm, which is probabilistic.

            The Equal-Degree Factorization algorithm is often applied after the Distinct-Degree Factorization algorithm,
            see :meth:`~Poly.distinct_degree_factors`. A complete polynomial factorization is implemented in
            :meth:`~Poly.factors`.

        References:
            - Section 2.3 from https://people.csail.mit.edu/dmoshkov/courses/codes/poly-factorization.pdf
            - Section 1 from https://www.csa.iisc.ac.in/~chandan/courses/CNT/notes/lec8.pdf

        Examples:
            Factor a product of degree-1 irreducible polynomials over $\mathrm{GF}(2)$.

            .. ipython:: python

                a = galois.Poly([1, 0]); a
                assert a.is_irreducible()
                b = galois.Poly([1, 1]); b
                assert b.is_irreducible()
                f = a * b; f
                f.equal_degree_factors(1)

            Factor a product of degree-3 irreducible polynomials over $\mathrm{GF}(5)$.

            .. ipython:: python

                GF = galois.GF(5)
                a = galois.Poly([1, 0, 2, 1], field=GF); a, a.is_irreducible()
                b = galois.Poly([1, 4, 4, 4], field=GF); b, b.is_irreducible()
                f = a * b; f
                f.equal_degree_factors(3)

        Group:
            Factorization methods

        Order:
            51
        """
        from ._factor import equal_degree_factors  # noqa: PLC0415 - Avoid circular import with Poly.

        return equal_degree_factors(self, degree, max_tries)

    def factors(self) -> tuple[list[Poly], list[int]]:
        r"""
        Computes the irreducible factors of the non-constant, monic polynomial $f(x)$.

        Returns:
            - Sorted list of irreducible factors $\{g_1(x), g_2(x), \dots, g_k(x)\}$ of $f(x)$ sorted in
              lexicographical order.
            - List of corresponding multiplicities $\{e_1, e_2, \dots, e_k\}$.

        Raises:
            ValueError: If $f(x)$ is not monic or has degree 0.

        Notes:
            This function factors a monic polynomial $f(x)$ into its $k$ irreducible factors such that
            $f(x) = g_1(x)^{e_1} g_2(x)^{e_2} \dots g_k(x)^{e_k}$.

            Steps:

            1. Apply the Square-Free Factorization algorithm to factor the monic polynomial into square-free
               polynomials. See :meth:`~Poly.square_free_factors`.
            2. Apply the Distinct-Degree Factorization algorithm to factor each square-free polynomial into a product
               of factors with the same degree. See :meth:`~Poly.distinct_degree_factors`.
            3. Apply the Equal-Degree Factorization algorithm to factor the product of factors of equal degree into
               their irreducible factors. See :meth:`~Poly.equal_degree_factors`.

        References:
            - Hachenberger, D. and Jungnickel, D. Topics in Galois Fields. Algorithm 6.1.7.
            - Section 2.1 from https://people.csail.mit.edu/dmoshkov/courses/codes/poly-factorization.pdf

        Examples:
            Generate irreducible polynomials over $\mathrm{GF}(3)$.

            .. ipython:: python

                GF = galois.GF(3)
                g1 = galois.irreducible_poly(3, 3); g1
                g2 = galois.irreducible_poly(3, 4); g2
                g3 = galois.irreducible_poly(3, 5); g3

            Construct a composite polynomial.

            .. ipython:: python

                e1, e2, e3 = 5, 4, 3
                f = g1**e1 * g2**e2 * g3**e3; f

            Factor the polynomial into its irreducible factors over $\mathrm{GF}(3)$.

            .. ipython:: python

                f.factors()

        Group:
            Factorization methods

        Order:
            51
        """
        from ._factor import factors  # noqa: PLC0415 - Avoid circular import with Poly.

        return factors(self)

    def derivative(self, k: int = 1) -> Poly:
        r"""
        Computes the $k$-th formal derivative $\frac{d^k}{dx^k} f(x)$ of the polynomial $f(x)$.

        Arguments:
            k: The number of derivatives to compute. 1 corresponds to $p'(x)$, 2 corresponds to
                $p''(x)$, etc. The default is 1.

        Returns:
            The $k$-th formal derivative of the polynomial $f(x)$.

        Notes:
            For the polynomial

            $$f(x) = a_d x^d + a_{d-1} x^{d-1} + \dots + a_1 x + a_0$$

            the first formal derivative is defined as

            $$f'(x) = (d) \cdot a_{d} x^{d-1} + (d-1) \cdot a_{d-1} x^{d-2} + \dots + (2) \cdot a_{2} x + a_1$$

            where $\cdot$ represents scalar multiplication (repeated addition), not finite field multiplication.
            The exponent that is "brought down" and multiplied by the coefficient is an integer, not a finite field
            element. For example, $3 \cdot a = a + a + a$.

        References:
            - https://en.wikipedia.org/wiki/Formal_derivative

        Examples:
            Compute the derivatives of a polynomial over $\mathrm{GF}(2)$.

            .. ipython:: python

                f = galois.Poly.Random(7); f
                f.derivative()
                # p derivatives of a polynomial, where p is the field's characteristic, will always result in 0
                f.derivative(GF.characteristic)

            Compute the derivatives of a polynomial over $\mathrm{GF}(7)$.

            .. ipython:: python

                GF = galois.GF(7)
                f = galois.Poly.Random(11, field=GF); f
                f.derivative()
                f.derivative(2)
                f.derivative(3)
                # p derivatives of a polynomial, where p is the field's characteristic, will always result in 0
                f.derivative(GF.characteristic)

            Compute the derivatives of a polynomial over $\mathrm{GF}(3^5)$.

            .. ipython:: python

                GF = galois.GF(3**5)
                f = galois.Poly.Random(7, field=GF); f
                f.derivative()
                f.derivative(2)
                # p derivatives of a polynomial, where p is the field's characteristic, will always result in 0
                f.derivative(GF.characteristic)
        """
        verify_isinstance(k, int)
        if not k > 0:
            raise ValueError(f"Argument 'k' must be a positive integer, not {k}.")

        if 0 in self.nonzero_degrees:
            # Cut off the 0th degree
            degrees = self.nonzero_degrees[:-1] - 1
            coeffs = self.nonzero_coeffs[:-1] * self.nonzero_degrees[:-1]  # Scalar multiplication
        else:
            degrees = self.nonzero_degrees - 1
            coeffs = self.nonzero_coeffs * self.nonzero_degrees  # Scalar multiplication

        p_prime = Poly.Degrees(degrees, coeffs, field=self.field)

        k -= 1
        if k > 0:
            return p_prime.derivative(k)

        return p_prime

    def is_irreducible(self) -> bool:
        r"""
        Determines whether the polynomial $f(x)$ over $\mathrm{GF}(p^m)$ is irreducible.

        .. question:: Why is this a method and not a property?
            :collapsible:

            This is a method to indicate it is a computationally expensive task.

        Returns:
            `True` if the polynomial is irreducible.

        See Also:
            irreducible_poly, irreducible_polys

        Notes:
            A polynomial $f(x) \in \mathrm{GF}(p^m)[x]$ is *reducible* over $\mathrm{GF}(p^m)$ if it can
            be represented as $f(x) = g(x) h(x)$ for some $g(x), h(x) \in \mathrm{GF}(p^m)[x]$ of strictly
            lower degree. If $f(x)$ is not reducible, it is said to be *irreducible*. Since Galois fields are not
            algebraically closed, such irreducible polynomials exist.

            This function implements Rabin's irreducibility test. It says a degree-$m$ polynomial $f(x)$
            over $\mathrm{GF}(q)$ for prime power $q$ is irreducible if and only if
            $f(x) \mid (x^{q^m} - x)$ and $\gcd(f(x),\ x^{q^{m_i}} - x) = 1$ for
            $1 \le i \le k$, where $m_i = m/p_i$ for the $k$ prime divisors $p_i$ of $m$.

        References:
            - Rabin, M. Probabilistic algorithms in finite fields. SIAM Journal on Computing (1980), 273-280.
              https://apps.dtic.mil/sti/pdfs/ADA078416.pdf
            - Gao, S. and Panarino, D. Tests and constructions of irreducible polynomials over finite fields.
              https://www.math.clemson.edu/~sgao/papers/GP97a.pdf
            - Section 4.5.1 from https://cacr.uwaterloo.ca/hac/about/chap4.pdf
            - https://en.wikipedia.org/wiki/Factorization_of_polynomials_over_finite_fields

        Examples:
            .. ipython:: python

                # Conway polynomials are always irreducible (and primitive)
                f = galois.conway_poly(2, 5); f

                # f(x) has no roots in GF(2), a necessary but not sufficient condition of being irreducible
                f.roots()

                assert f.is_irreducible()

            .. ipython:: python

                g = galois.irreducible_poly(2**4, 2, method="random"); g
                h = galois.irreducible_poly(2**4, 3, method="random"); h
                f = g * h; f

                assert not f.is_irreducible()
        """
        from ._irreducible import is_irreducible  # noqa: PLC0415 - Avoid circular import with Poly.

        return is_irreducible(self)

    def is_primitive(self) -> bool:
        r"""
        Determines whether the polynomial $f(x)$ over $\mathrm{GF}(q)$ is primitive.

        .. question:: Why is this a method and not a property?
            :collapsible:

            This is a method to indicate it is a computationally expensive task.

        Returns:
            `True` if the polynomial is primitive.

        See Also:
            primitive_poly, primitive_polys, conway_poly, matlab_primitive_poly

        Notes:
            A degree-$m$ polynomial $f(x)$ over $\mathrm{GF}(q)$ is *primitive* if it is
            irreducible and $f(x) \mid (x^k - 1)$ for $k = q^m - 1$ and no $k$ less than
            $q^m - 1$.

        References:
            - Algorithm 4.77 from https://cacr.uwaterloo.ca/hac/about/chap4.pdf

        Examples:
            All Conway polynomials are primitive.

            .. ipython:: python

                f = galois.conway_poly(2, 8); f
                assert f.is_primitive()

                f = galois.conway_poly(3, 5); f
                assert f.is_primitive()

            The irreducible polynomial of $\mathrm{GF}(2^8)$ for AES is not primitive.

            .. ipython:: python

                f = galois.Poly.Degrees([8, 4, 3, 1, 0]); f
                assert f.is_irreducible()
                assert not f.is_primitive()
        """
        from ._primitive import is_primitive  # noqa: PLC0415 - Avoid circular import with Poly.

        return is_primitive(self)

    def is_conway(self, search: bool = False) -> bool:
        r"""
        Checks whether the degree-$m$ polynomial $f(x)$ over $\mathrm{GF}(p)$ is the
        Conway polynomial $C_{p,m}(x)$.

        .. question:: Why is this a method and not a property?
            :collapsible:

            This is a method to indicate it is a computationally expensive task.

        Arguments:
            search: Manually search for Conway polynomials if they are not included in `Frank Luebeck's database
                <http://www.math.rwth-aachen.de/~Frank.Luebeck/data/ConwayPol/index.html>`_. The default is `False`.

                .. slow-performance::

                    Manually searching for a Conway polynomial is *very* computationally expensive.

        Returns:
            `True` if the polynomial $f(x)$ is the Conway polynomial $C_{p,m}(x)$.

        Raises:
            LookupError: If `search=False` and the Conway polynomial $C_{p,m}$ is not found in Frank Luebeck's
                database.

        See Also:
            conway_poly, Poly.is_conway_consistent, Poly.is_primitive

        Notes:
            A degree-$m$ polynomial $f(x)$ over $\mathrm{GF}(p)$ is the *Conway polynomial*
            $C_{p,m}(x)$ if it is monic, primitive, compatible with Conway polynomials $C_{p,n}(x)$ for all
            $n \mid m$, and is lexicographically first according to a special ordering.

            A Conway polynomial $C_{p,m}(x)$ is *compatible* with Conway polynomials $C_{p,n}(x)$ for
            $n \mid m$ if $C_{p,n}(x^r)$ divides $C_{p,m}(x)$, where $r = \frac{p^m - 1}{p^n - 1}$.

            The Conway lexicographic ordering is defined as follows. Given two degree-$m$ polynomials
            $g(x) = \sum_{i=0}^m g_i x^i$ and $h(x) = \sum_{i=0}^m h_i x^i$, then $g < h$ if and only if
            there exists $i$ such that $g_j = h_j$ for all $j > i$ and
            $(-1)^{m-i} g_i < (-1)^{m-i} h_i$.

        References:
            - http://www.math.rwth-aachen.de/~Frank.Luebeck/data/ConwayPol/CP7.html
            - Lenwood S. Heath, Nicholas A. Loehr, New algorithms for generating Conway polynomials over finite fields,
              Journal of Symbolic Computation, Volume 38, Issue 2, 2004, Pages 1003-1024,
              https://www.sciencedirect.com/science/article/pii/S0747717104000331.

        Examples:
            All Conway polynomials are primitive.

            .. ipython:: python

                GF = galois.GF(7)
                f = galois.Poly([1, 1, 2, 4], field=GF); f
                g = galois.Poly([1, 6, 0, 4], field=GF); g
                assert f.is_primitive()
                assert g.is_primitive()

            They are also consistent with all smaller Conway polynomials.

            .. ipython:: python

                assert f.is_conway_consistent()
                assert g.is_conway_consistent()

            Among the multiple candidate Conway polynomials, the lexicographically first (accordingly to a special
            lexicographical order) is the Conway polynomial.

            .. ipython:: python

                assert not f.is_conway()
                assert g.is_conway()
                galois.conway_poly(7, 3)
        """
        from ._conway import is_conway  # noqa: PLC0415 - Avoid circular import with Poly.

        return is_conway(self, search)

    def is_conway_consistent(self, search: bool = False) -> bool:
        r"""
        Determines whether the degree-$m$ polynomial $f(x)$ over $\mathrm{GF}(p)$ is consistent
        with smaller Conway polynomials $C_{p,n}(x)$ for all $n \mid m$.

        .. question:: Why is this a method and not a property?
            :collapsible:

            This is a method to indicate it is a computationally expensive task.

        Arguments:
            search: Manually search for Conway polynomials if they are not included in `Frank Luebeck's database
                <http://www.math.rwth-aachen.de/~Frank.Luebeck/data/ConwayPol/index.html>`_. The default is `False`.

                .. slow-performance::

                    Manually searching for a Conway polynomial is *very* computationally expensive.

        Returns:
            `True` if the polynomial $f(x)$ is primitive and consistent with smaller Conway polynomials
            $C_{p,n}(x)$ for all $n \mid m$.

        Raises:
            LookupError: If `search=False` and a smaller Conway polynomial $C_{p,n}$ is not found in Frank Luebeck's
                database.

        See Also:
            conway_poly, Poly.is_conway, Poly.is_primitive

        Notes:
            A degree-$m$ polynomial $f(x)$ over $\mathrm{GF}(p)$ is *compatible* with Conway polynomials
            $C_{p,n}(x)$ for $n \mid m$ if $C_{p,n}(x^r)$ divides $f(x)$, where
            $r = \frac{p^m - 1}{p^n - 1}$.

            A Conway-consistent polynomial has all the properties of a Conway polynomial except that it is not
            necessarily lexicographically first (according to a special ordering).

        References:
            - http://www.math.rwth-aachen.de/~Frank.Luebeck/data/ConwayPol/CP7.html
            - Lenwood S. Heath, Nicholas A. Loehr, New algorithms for generating Conway polynomials over finite fields,
              Journal of Symbolic Computation, Volume 38, Issue 2, 2004, Pages 1003-1024,
              https://www.sciencedirect.com/science/article/pii/S0747717104000331.

        Examples:
            All Conway polynomials are primitive.

            .. ipython:: python

                GF = galois.GF(7)
                f = galois.Poly([1, 1, 2, 4], field=GF); f
                g = galois.Poly([1, 6, 0, 4], field=GF); g
                assert f.is_primitive()
                assert g.is_primitive()

            They are also consistent with all smaller Conway polynomials.

            .. ipython:: python

                assert f.is_conway_consistent()
                assert g.is_conway_consistent()

            Among the multiple candidate Conway polynomials, the lexicographically first (accordingly to a special
            lexicographical order) is the Conway polynomial.

            .. ipython:: python

                assert not f.is_conway()
                assert g.is_conway()
                galois.conway_poly(7, 3)
        """
        from ._conway import is_conway_consistent  # noqa: PLC0415 - Avoid circular import with Poly.

        # Share the default cache key with the Conway polynomial search.
        if search is False:
            return is_conway_consistent(self)
        return is_conway_consistent(self, search)

    def is_square_free(self) -> bool:
        r"""
        Determines whether the polynomial $f(x)$ over $\mathrm{GF}(q)$ is square-free.

        .. question:: Why is this a method and not a property?
            :collapsible:

            This is a method to indicate it is a computationally expensive task.

        Returns:
            `True` if the polynomial is square-free.

        Notes:
            A square-free polynomial $f(x)$ has no irreducible factors with multiplicity greater than one.
            Therefore, its canonical factorization is

            $$f(x) = \prod_{i=1}^{k} g_i(x)^{e_i} = \prod_{i=1}^{k} g_i(x) .$$

        Examples:
            Generate irreducible polynomials over $\mathrm{GF}(3)$.

            .. ipython:: python

                GF = galois.GF(3)
                f1 = galois.irreducible_poly(3, 3); f1
                f2 = galois.irreducible_poly(3, 4); f2

            Determine if composite polynomials are square-free over $\mathrm{GF}(3)$.

            .. ipython:: python

                assert (f1 * f2).is_square_free()
                assert not (f1**2 * f2).is_square_free()
        """
        from ._factor import is_square_free  # noqa: PLC0415 - Avoid circular import with Poly.

        return is_square_free(self)

    ###############################################################################
    # Overridden dunder methods
    ###############################################################################

    def __repr__(self) -> str:
        """
        A representation of the polynomial and the finite field it's over.

        Tip:
            Use :func:`~galois.set_printoptions` to display the polynomial coefficients in degree-ascending order.

        Examples:
            .. ipython:: python

                GF = galois.GF(7)
                f = galois.Poly([3, 0, 5, 2], field=GF); f
                repr(f)
        """
        return f"Poly({str(self)!r}, field={self.field.name})"

    def __str__(self) -> str:
        """
        The string representation of the polynomial, without specifying the finite field it's over.

        Tip:
            Use :func:`~galois.set_printoptions` to display the polynomial coefficients in degree-ascending order.

        Notes:
            With integer coefficients, `Poly(str(f), field=f.field)` reconstructs the polynomial.

        Examples:
            .. ipython:: python

                GF = galois.GF(7)
                f = galois.Poly([3, 0, 5, 2], field=GF); f
                str(f)
                print(f)
        """
        if self._type == "sparse":
            return sparse_poly_to_str(self._nonzero_degrees, self._nonzero_coeffs)
        return poly_to_str(self.coeffs)

    def _repr_latex_(self) -> str | None:
        """
        Displays the polynomial as LaTeX in Jupyter when enabled by the print options.
        """
        if not get_printoptions()["latex"]:
            return None

        return f"${_to_latex(str(self))}$"

    def __index__(self) -> int:
        # Define __index__ to enable use of bin(), oct(), and hex()
        if not hasattr(self, "_integer"):
            if hasattr(self, "_coeffs"):
                self._integer = poly_to_integer(self._coeffs.tolist(), self._field.order)
            elif hasattr(self, "_nonzero_coeffs"):
                self._integer = sparse_poly_to_integer(
                    self._nonzero_degrees.tolist(), self._nonzero_coeffs.tolist(), self._field.order
                )

        return self._integer

    def __int__(self) -> int:
        r"""
        The integer representation of the polynomial.

        Notes:
            `Poly(int(f), field=f.field)` reconstructs the polynomial.

            For the polynomial $f(x) =  a_d x^d + a_{d-1} x^{d-1} + \dots + a_1 x + a_0$ over the field
            $\mathrm{GF}(p^m)$, the integer representation is
            $i = a_d (p^m)^{d} + a_{d-1} (p^m)^{d-1} + \dots + a_1 (p^m) + a_0$ using integer arithmetic,
            not finite field arithmetic.

            Said differently, the polynomial coefficients $\{a_d, a_{d-1}, \dots, a_1, a_0\}$ are considered
            as the $d$ "digits" of a radix-$p^m$ value. The polynomial's integer representation is that
            value in decimal (radix-10).

        Examples:
            .. ipython:: python

                GF = galois.GF(7)
                f = galois.Poly([3, 0, 5, 2], field=GF); f
                int(f)
                assert int(f) == 3*GF.order**3 + 5*GF.order**1 + 2*GF.order**0
        """
        return self.__index__()

    def __hash__(self) -> int:
        # A polynomial equals its integer representation, so both must have the same hash. Python hashes
        # integers modulo a prime, which avoids constructing the huge integers of sparse polynomials.
        if hasattr(self, "_integer"):
            return hash(self._integer)

        order = self.field.order
        modulus = sys.hash_info.modulus
        terms = zip(self.nonzero_degrees.tolist(), self.nonzero_coeffs.tolist())
        return sum(coeff * pow(order, degree, modulus) for degree, coeff in terms) % modulus

    @overload
    def __call__(
        self, at: ElementLike | ArrayLike, field: type[Array] | None = None, elementwise: bool = True
    ) -> Array: ...

    @overload
    def __call__(self, at: Poly) -> Poly: ...

    def __call__(self, at, field=None, elementwise=True):
        r"""
        Evaluates the polynomial $f(x)$ at $x_0$ or the polynomial composition $f(g(x))$.

        Arguments:
            at: A finite field scalar or array $x_0$ to evaluate the polynomial at or the polynomial
                $g(x)$ to evaluate the polynomial composition $f(g(x))$.
            field: The Galois field to evaluate the polynomial over. The default is `None` which represents
                the polynomial's current field, i.e. :attr:`field`.
            elementwise: Indicates whether to evaluate $x_0$ element-wise. The default is `True`. If `False`
                (only valid for square matrices), the polynomial indeterminate $x$ is exponentiated using matrix
                powers (repeated matrix multiplication).

        Returns:
            The result of the polynomial evaluation $f(x_0)$. The resulting array has the same shape as
            $x_0$. Or the polynomial composition $f(g(x))$.

        Examples:
            Create a polynomial over $\mathrm{GF}(3^5)$.

            .. ipython:: python

                GF = galois.GF(3**5)
                f = galois.Poly([37, 123, 0, 201], field=GF); f

            Evaluate the polynomial element-wise at $x_0$.

            .. ipython:: python

                x0 = GF([185, 218, 84, 163])
                f(x0)
                # The equivalent calculation
                GF(37)*x0**3 + GF(123)*x0**2 + GF(201)

            Evaluate the polynomial at the square matrix $X_0$.

            .. ipython:: python

                X0 = GF([[185, 218], [84, 163]])
                # This is performed element-wise. Notice the values are equal to the vector x0.
                f(X0)
                f(X0, elementwise=False)
                # The equivalent calculation
                GF(37)*np.linalg.matrix_power(X0, 3) + GF(123)*np.linalg.matrix_power(X0, 2) + GF(201)*GF.Identity(2)

            Evaluate the polynomial $f(x)$ at the polynomial $g(x)$.

            .. ipython:: python

                g = galois.Poly([55, 0, 1], field=GF); g
                f(g)
                # The equivalent calculation
                GF(37)*g**3 + GF(123)*g**2 + GF(201)
        """
        if isinstance(at, Poly):
            return _evaluate_poly(self, at)

        if not (field is None or issubclass(field, Array)):
            raise TypeError(f"Argument 'field' must be a Array subclass, not {type(field)}.")

        field = self.field if field is None else field
        coeffs = field(self.coeffs)
        x = field(at)  # An array of finite field elements

        if elementwise:
            output = _dense.EvaluateElementwise(field)(coeffs, x)
        else:
            if not (x.ndim == 2 and x.shape[0] == x.shape[1]):
                raise ValueError(
                    f"Argument 'x' must be a square matrix when evaluating the polynomial not element-wise, "
                    f"not have shape {x.shape}."
                )
            output = _evaluate_matrix(coeffs, x)

        return output

    def __len__(self) -> int:
        """
        Returns the length of the coefficient array, which is equivalent to `Poly.degree + 1`.

        Returns:
            The length of the coefficient array.

        Examples:
            .. ipython:: python

                GF = galois.GF(3**5)
                f = galois.Poly([37, 123, 0, 201], field=GF); f
                f.coeffs
                len(f)
                f.degree + 1
        """
        return self.degree + 1

    def __eq__(self, other: object) -> bool:
        r"""
        Determines if two polynomials are equal.

        Arguments:
            other: The polynomial to compare against.

        Returns:
            `True` if the two polynomials have the same coefficients and are over the same finite field.

        Examples:
            Compare two polynomials over the same field.

            .. ipython:: python

                a = galois.Poly([3, 0, 5], field=galois.GF(7)); a
                b = galois.Poly([3, 0, 5], field=galois.GF(7)); b
                assert a == b
                # They are still two distinct objects, however
                assert a is not b

            Compare two polynomials with the same coefficients but over different fields.

            .. ipython:: python

                a = galois.Poly([3, 0, 5], field=galois.GF(7)); a
                b = galois.Poly([3, 0, 5], field=galois.GF(7**2)); b
                assert a != b

            Comparison with :data:`~galois.typing.PolyLike` objects is allowed for convenience.

            .. ipython:: python

                GF = galois.GF(7)
                a = galois.Poly([3, 0, 2], field=GF); a
                assert a == GF([3, 0, 2])
                assert a == [3, 0, 2]
                assert a == "3x^2 + 2"
                assert a == 3*7**2 + 2
        """
        # Coerce to a polynomial object
        if not isinstance(other, Poly):
            if isinstance(other, np.integer):
                other = int(other)
            if not isinstance(other, (int, str, list, tuple, np.ndarray)):
                return NotImplemented
            try:
                other = Poly(other, field=None if isinstance(other, Array) else self.field)
            except (TypeError, ValueError, OverflowError):
                return False  # The value does not represent a polynomial over this field

        return (
            self.field is other.field
            and np.array_equal(self.nonzero_degrees, other.nonzero_degrees)
            and np.array_equal(self.nonzero_coeffs, other.nonzero_coeffs)
        )

    ###############################################################################
    # Arithmetic
    ###############################################################################

    def __add__(self, other: Poly | Array) -> Poly:
        _check_input_is_poly(other, self.field)
        types = [getattr(self, "_type", None), getattr(other, "_type", None)]

        if "binary" in types:
            a = _convert_to_integer(self, self.field)
            b = _convert_to_integer(other, self.field)
            c = _binary.add(a, b)
            output = Poly(c, field=self.field)
        elif "sparse" in types:
            a_degrees, a_coeffs = _convert_to_sparse_coeffs(self, self.field)
            b_degrees, b_coeffs = _convert_to_sparse_coeffs(other, self.field)
            c_degrees, c_coeffs = _sparse.add(a_degrees, a_coeffs, b_degrees, b_coeffs)
            output = Poly.Degrees(c_degrees, c_coeffs, field=self.field)
        else:
            a = _convert_to_coeffs(self, self.field)
            b = _convert_to_coeffs(other, self.field)
            c = _dense.Add(self.field)(a, b)
            output = Poly(c, field=self.field)

        return output

    def __radd__(self, other: Poly | Array) -> Poly:
        _check_input_is_poly(other, self.field)
        types = [getattr(self, "_type", None), getattr(other, "_type", None)]

        if "binary" in types:
            a = _convert_to_integer(other, self.field)
            b = _convert_to_integer(self, self.field)
            c = _binary.add(a, b)
            output = Poly(c, field=self.field)
        elif "sparse" in types:
            a_degrees, a_coeffs = _convert_to_sparse_coeffs(other, self.field)
            b_degrees, b_coeffs = _convert_to_sparse_coeffs(self, self.field)
            c_degrees, c_coeffs = _sparse.add(a_degrees, a_coeffs, b_degrees, b_coeffs)
            output = Poly.Degrees(c_degrees, c_coeffs, field=self.field)
        else:
            a = _convert_to_coeffs(other, self.field)
            b = _convert_to_coeffs(self, self.field)
            c = _dense.Add(self.field)(a, b)
            output = Poly(c, field=self.field)

        return output

    def __neg__(self) -> Poly:
        if self._type == "binary":
            a = _convert_to_integer(self, self.field)
            c = _binary.negative(a)
            output = Poly(c, field=self.field)
        elif self._type == "sparse":
            a_degrees, a_coeffs = _convert_to_sparse_coeffs(self, self.field)
            c_degrees, c_coeffs = _sparse.negative(a_degrees, a_coeffs)
            output = Poly.Degrees(c_degrees, c_coeffs, field=self.field)
        else:
            a = _convert_to_coeffs(self, self.field)
            c = _dense.negative(a)
            output = Poly(c, field=self.field)

        return output

    def __sub__(self, other: Poly | Array) -> Poly:
        _check_input_is_poly(other, self.field)
        types = [getattr(self, "_type", None), getattr(other, "_type", None)]

        if "binary" in types:
            a = _convert_to_integer(self, self.field)
            b = _convert_to_integer(other, self.field)
            c = _binary.subtract(a, b)
            output = Poly(c, field=self.field)
        elif "sparse" in types:
            a_degrees, a_coeffs = _convert_to_sparse_coeffs(self, self.field)
            b_degrees, b_coeffs = _convert_to_sparse_coeffs(other, self.field)
            c_degrees, c_coeffs = _sparse.subtract(a_degrees, a_coeffs, b_degrees, b_coeffs)
            output = Poly.Degrees(c_degrees, c_coeffs, field=self.field)
        else:
            a = _convert_to_coeffs(self, self.field)
            b = _convert_to_coeffs(other, self.field)
            c = _dense.Subtract(self.field)(a, b)
            output = Poly(c, field=self.field)

        return output

    def __rsub__(self, other: Poly | Array) -> Poly:
        _check_input_is_poly(other, self.field)
        types = [getattr(self, "_type", None), getattr(other, "_type", None)]

        if "binary" in types:
            a = _convert_to_integer(other, self.field)
            b = _convert_to_integer(self, self.field)
            c = _binary.subtract(a, b)
            output = Poly(c, field=self.field)
        elif "sparse" in types:
            a_degrees, a_coeffs = _convert_to_sparse_coeffs(other, self.field)
            b_degrees, b_coeffs = _convert_to_sparse_coeffs(self, self.field)
            c_degrees, c_coeffs = _sparse.subtract(a_degrees, a_coeffs, b_degrees, b_coeffs)
            output = Poly.Degrees(c_degrees, c_coeffs, field=self.field)
        else:
            a = _convert_to_coeffs(other, self.field)
            b = _convert_to_coeffs(self, self.field)
            c = _dense.Subtract(self.field)(a, b)
            output = Poly(c, field=self.field)

        return output

    def __mul__(self, other: Poly | Array | int) -> Poly:
        _check_input_is_poly_or_int(other, self.field)
        types = [getattr(self, "_type", None), getattr(other, "_type", None)]

        if "binary" in types:
            a = _convert_to_integer(self, self.field)
            b = _convert_to_integer(other, self.field)
            c = _binary.multiply(a, b)
            output = Poly(c, field=self.field)
        elif "sparse" in types:
            a_degrees, a_coeffs = _convert_to_sparse_coeffs(self, self.field)
            b_degrees, b_coeffs = _convert_to_sparse_coeffs(other, self.field)
            c_degrees, c_coeffs = _sparse.multiply(a_degrees, a_coeffs, b_degrees, b_coeffs)
            output = Poly.Degrees(c_degrees, c_coeffs, field=self.field)
        else:
            a = _convert_to_coeffs(self, self.field)
            b = _convert_to_coeffs(other, self.field)
            c = _dense.multiply(a, b)
            output = Poly(c, field=self.field)

        return output

    def __rmul__(self, other: Poly | Array | int) -> Poly:
        _check_input_is_poly_or_int(other, self.field)
        types = [getattr(self, "_type", None), getattr(other, "_type", None)]

        if "binary" in types:
            a = _convert_to_integer(other, self.field)
            b = _convert_to_integer(self, self.field)
            c = _binary.multiply(a, b)
            output = Poly(c, field=self.field)
        elif "sparse" in types:
            a_degrees, a_coeffs = _convert_to_sparse_coeffs(other, self.field)
            b_degrees, b_coeffs = _convert_to_sparse_coeffs(self, self.field)
            c_degrees, c_coeffs = _sparse.multiply(a_degrees, a_coeffs, b_degrees, b_coeffs)
            output = Poly.Degrees(c_degrees, c_coeffs, field=self.field)
        else:
            a = _convert_to_coeffs(other, self.field)
            b = _convert_to_coeffs(self, self.field)
            c = _dense.multiply(a, b)
            output = Poly(c, field=self.field)

        return output

    def __divmod__(self, other: Poly | Array) -> tuple[Poly, Poly]:
        _check_input_is_poly(other, self.field)
        types = [getattr(self, "_type", None), getattr(other, "_type", None)]

        if "binary" in types:
            a = _convert_to_integer(self, self.field)
            b = _convert_to_integer(other, self.field)
            q, r = _binary.divmod(a, b)
            output = Poly(q, field=self.field), Poly(r, field=self.field)
        else:
            a = _convert_to_coeffs(self, self.field)
            b = _convert_to_coeffs(other, self.field)
            q, r = _dense.Divmod(self.field)(a, b)
            output = Poly(q, field=self.field), Poly(r, field=self.field)

        return output

    def __rdivmod__(self, other: Poly | Array) -> tuple[Poly, Poly]:
        _check_input_is_poly(other, self.field)
        types = [getattr(self, "_type", None), getattr(other, "_type", None)]

        if "binary" in types:
            a = _convert_to_integer(other, self.field)
            b = _convert_to_integer(self, self.field)
            q, r = _binary.divmod(a, b)
            output = Poly(q, field=self.field), Poly(r, field=self.field)
        else:
            a = _convert_to_coeffs(other, self.field)
            b = _convert_to_coeffs(self, self.field)
            q, r = _dense.Divmod(self.field)(a, b)
            output = Poly(q, field=self.field), Poly(r, field=self.field)

        return output

    def __truediv__(self, other: object) -> NoReturn:
        raise NotImplementedError(
            "Polynomial true division is not supported because fractional polynomials are not yet supported. "
            "Use floor division //, modulo %, and/or divmod() instead."
        )

    def __rtruediv__(self, other: object) -> NoReturn:
        raise NotImplementedError(
            "Polynomial true division is not supported because fractional polynomials are not yet supported. "
            "Use floor division //, modulo %, and/or divmod() instead."
        )

    def __floordiv__(self, other: Poly | Array) -> Poly:
        _check_input_is_poly(other, self.field)
        types = [getattr(self, "_type", None), getattr(other, "_type", None)]

        if "binary" in types:
            a = _convert_to_integer(self, self.field)
            b = _convert_to_integer(other, self.field)
            q = _binary.floordiv(a, b)
            output = Poly(q, field=self.field)
        else:
            a = _convert_to_coeffs(self, self.field)
            b = _convert_to_coeffs(other, self.field)
            q = _dense.FloorDivide(self.field)(a, b)
            output = Poly(q, field=self.field)

        return output

    def __rfloordiv__(self, other: Poly | Array) -> Poly:
        _check_input_is_poly(other, self.field)
        types = [getattr(self, "_type", None), getattr(other, "_type", None)]

        if "binary" in types:
            a = _convert_to_integer(other, self.field)
            b = _convert_to_integer(self, self.field)
            q = _binary.floordiv(a, b)
            output = Poly(q, field=self.field)
        else:
            a = _convert_to_coeffs(other, self.field)
            b = _convert_to_coeffs(self, self.field)
            q = _dense.FloorDivide(self.field)(a, b)
            output = Poly(q, field=self.field)

        return output

    def __mod__(self, other: Poly | Array) -> Poly:
        _check_input_is_poly(other, self.field)
        types = [getattr(self, "_type", None), getattr(other, "_type", None)]

        if "binary" in types:
            a = _convert_to_integer(self, self.field)
            b = _convert_to_integer(other, self.field)
            r = _binary.mod(a, b)
            output = Poly(r, field=self.field)
        else:
            a = _convert_to_coeffs(self, self.field)
            b = _convert_to_coeffs(other, self.field)
            r = _dense.Remainder(self.field)(a, b)
            output = Poly(r, field=self.field)

        return output

    def __rmod__(self, other: Poly | Array) -> Poly:
        _check_input_is_poly(other, self.field)
        types = [getattr(self, "_type", None), getattr(other, "_type", None)]

        if "binary" in types:
            a = _convert_to_integer(other, self.field)
            b = _convert_to_integer(self, self.field)
            r = _binary.mod(a, b)
            output = Poly(r, field=self.field)
        else:
            a = _convert_to_coeffs(other, self.field)
            b = _convert_to_coeffs(self, self.field)
            r = _dense.Remainder(self.field)(a, b)
            output = Poly(r, field=self.field)

        return output

    def __pow__(self, exponent: int, modulus: Poly | None = None) -> Poly:
        _check_input_is_poly_or_none(modulus, self.field)
        types = [getattr(self, "_type", None), getattr(modulus, "_type", None)]

        verify_isinstance(exponent, int)
        if not exponent >= 0:
            raise ValueError(f"Can only exponentiate polynomials to non-negative integers, not {exponent}.")

        if exponent == 0 and modulus is not None:
            return Poly([1], field=self.field) % modulus

        if "binary" in types:
            a = _convert_to_integer(self, self.field)
            b = _convert_to_integer(modulus, self.field) if modulus is not None else None
            q = _binary.pow(a, exponent, b)
            output = Poly(q, field=self.field)
        else:
            a = _convert_to_coeffs(self, self.field)
            b = _convert_to_coeffs(modulus, self.field) if modulus is not None else None
            q = _dense.Power(self.field)(a, exponent, b)
            output = Poly(q, field=self.field)

        return output

    ###############################################################################
    # Instance properties
    ###############################################################################

    @property
    def field(self) -> type[Array]:
        """
        The :class:`~galois.Array` subclass for the finite field the coefficients are over.

        Examples:
            .. ipython:: python

                a = galois.Poly.Random(5); a
                a.field

            .. ipython:: python

                GF = galois.GF(2**8)
                b = galois.Poly.Random(5, field=GF); b
                b.field
        """
        return self._field

    @property
    def degree(self) -> int:
        """
        The degree of the polynomial. The degree of a polynomial is the highest degree with a non-zero coefficient.

        Examples:
            .. ipython:: python

                GF = galois.GF(7)
                p = galois.Poly([3, 0, 5, 2], field=GF); p
                p.degree
        """
        if not hasattr(self, "_degree"):
            if hasattr(self, "_coeffs"):
                self._degree = self._coeffs.size - 1
            elif hasattr(self, "_nonzero_degrees"):
                if self._nonzero_degrees.size == 0:
                    self._degree = 0
                else:
                    self._degree = int(max(self._nonzero_degrees))
            elif hasattr(self, "_integer"):
                if self._integer == 0:
                    self._degree = 0
                else:
                    self._degree = integer_to_degree(self._integer, self._field.order)

        return self._degree

    @property
    def coeffs(self) -> Array:
        """
        The coefficients of the polynomial in degree-descending order.

        Notes:
            The entries of :attr:`coeffs` are paired with :attr:`degrees`.

        Examples:
            .. ipython:: python

                GF = galois.GF(7)
                p = galois.Poly([3, 0, 5, 2], field=GF); p
                p.coeffs

        Group:
            Coefficients

        Order:
            52
        """
        if not hasattr(self, "_coeffs"):
            if hasattr(self, "_nonzero_coeffs"):
                degree = self.degree
                self._coeffs = self._field.Zeros(degree + 1)
                self._coeffs[degree - self._nonzero_degrees] = self._nonzero_coeffs
            elif hasattr(self, "_integer"):
                self._coeffs = self._field(integer_to_poly(self._integer, self._field.order))

        return self._coeffs.copy()

    @property
    def degrees(self) -> np.ndarray:
        """
        An array of the polynomial degrees in descending order.

        Notes:
            The entries of :attr:`coeffs` are paired with :attr:`degrees`.

        Examples:
            .. ipython:: python

                GF = galois.GF(7)
                p = galois.Poly([3, 0, 5, 2], field=GF); p
                p.degrees

        Group:
            Coefficients

        Order:
            52
        """
        if not hasattr(self, "_degrees"):
            self._degrees = np.arange(self.degree, -1, -1, dtype=int)

        return self._degrees.copy()

    @property
    def nonzero_coeffs(self) -> Array:
        """
        The non-zero coefficients of the polynomial in degree-descending order.

        Notes:
            The entries of :attr:`nonzero_coeffs` are paired with :attr:`nonzero_degrees`.

        Examples:
            .. ipython:: python

                GF = galois.GF(7)
                p = galois.Poly([3, 0, 5, 2], field=GF); p
                p.nonzero_coeffs

        Group:
            Coefficients

        Order:
            52
        """
        if not hasattr(self, "_nonzero_coeffs"):
            coeffs = self.coeffs
            self._nonzero_coeffs = coeffs[np.nonzero(coeffs)]

        return self._nonzero_coeffs.copy()

    @property
    def nonzero_degrees(self) -> np.ndarray:
        """
        An array of the polynomial degrees that have non-zero coefficients in descending order.

        Notes:
            The entries of :attr:`nonzero_coeffs` are paired with :attr:`nonzero_degrees`.

        Examples:
            .. ipython:: python

                GF = galois.GF(7)
                p = galois.Poly([3, 0, 5, 2], field=GF); p
                p.nonzero_degrees

        Group:
            Coefficients

        Order:
            52
        """
        if not hasattr(self, "_nonzero_degrees"):
            degrees = self.degrees
            coeffs = self.coeffs
            self._nonzero_degrees = degrees[np.nonzero(coeffs)]

        return self._nonzero_degrees.copy()

    @property
    def is_monic(self) -> bool:
        r"""
        Returns whether the polynomial is monic, meaning its highest-degree coefficient is one.

        Examples:
            A monic polynomial over $\mathrm{GF}(7)$.

            .. ipython:: python

                GF = galois.GF(7)
                p = galois.Poly([1, 0, 4, 5], field=GF); p
                assert p.is_monic

            A non-monic polynomial over $\mathrm{GF}(7)$.

            .. ipython:: python

                GF = galois.GF(7)
                p = galois.Poly([3, 0, 4, 5], field=GF); p
                assert not p.is_monic
        """
        coeffs = self.nonzero_coeffs
        return coeffs.size > 0 and bool(coeffs[0] == 1)  # The zero polynomial has no leading coefficient


def _convert_coeffs(coeffs: ArrayLike, field: type[Array] | None = None) -> tuple[Array, type[Array]]:
    """
    Converts the coefficient-like input into a Galois field array based on the `field` keyword argument.
    """
    if isinstance(coeffs, Array):
        if field is None:
            # Infer the field from the coefficients provided
            field = type(coeffs)
        elif type(coeffs) is not field:
            # Convert coefficients into the specified field
            coeffs = field(coeffs)
    else:
        # Convert coefficients into the specified field (or GF2 if unspecified)
        if field is None:
            field = default_field()
        coeffs = np.array(coeffs, dtype=field.dtypes[-1])
        sign = np.sign(coeffs)
        coeffs = sign * field(np.abs(coeffs))

    return coeffs, field


def _root_multiplicity(poly: Poly, root: Array) -> int:
    """
    Determines the multiplicity of each root of the polynomial.

    TODO: Process all roots simultaneously.
    """
    field = poly.field
    multiplicity = 1

    p = poly
    while True:
        # If the root is also a root of the derivative, then its a multiple root.
        p = p.derivative()

        if p == 0:
            # Cannot test whether p'(root) = 0 because p'(x) = 0. We've exhausted the non-zero derivatives. For
            # any Galois field, taking `characteristic` derivatives results in p'(x) = 0. For a root with multiplicity
            # greater than the field's characteristic, we need factor to the polynomial. Here we factor out
            # (x - root)^m, where m is the current multiplicity.
            p = poly // (Poly([1, -root], field=field) ** multiplicity)

        if p(root) == 0:
            multiplicity += 1
        else:
            break

    return multiplicity


def _evaluate_matrix(coeffs: Array, X: Array) -> Array:
    """
    Evaluates the polynomial f(x) at the square matrix X.
    """
    assert X.ndim == 2 and X.shape[0] == X.shape[1]
    field = type(coeffs)
    I = field.Identity(X.shape[0])

    y = coeffs[0] * I
    for j in range(1, coeffs.size):
        y = coeffs[j] * I + y @ X

    return y


def _evaluate_poly(f: Poly, g: Poly) -> Poly:
    """
    Evaluates the polynomial f(x) at the polynomial g(x). This is polynomial composition.
    """
    assert f.field is g.field
    coeffs = f.coeffs

    h = Poly(coeffs[0])
    for j in range(1, coeffs.size):
        h = coeffs[j] + h * g

    return h


def _check_input_is_poly(a: Poly | Array, field: type[Array]) -> None:
    """
    Verify polynomial arithmetic operands are either galois.Poly or scalars in a finite field.
    """
    if isinstance(a, Poly):
        a_field = a.field
    elif isinstance(a, Array):
        if not a.size == 1:
            raise ValueError(
                f"Arguments that are Galois field elements must have size 1 (equivalently a 0-degree polynomial), "
                f"not size {a.size}."
            )
        a_field = type(a)
    else:
        raise TypeError(
            f"Both operands must be a galois.Poly or a single element of its field {field.name}, not {type(a)}."
        )

    if not a_field is field:
        raise TypeError(f"Both polynomial operands must be over the same field, not {a_field.name} and {field.name}.")


def _check_input_is_poly_or_int(a: Poly | Array | int, field: type[Array]) -> None:
    """
    Verify polynomial arithmetic operands are either galois.Poly, scalars in a finite field, or an integer scalar.
    """
    if isinstance(a, int):
        return
    _check_input_is_poly(a, field)


def _check_input_is_poly_or_none(a: Poly | Array | None, field: type[Array]) -> None:
    """
    Verify polynomial arithmetic operands are either galois.Poly, scalars in a finite field, or None.
    """
    if isinstance(a, type(None)):
        return
    _check_input_is_poly(a, field)


def _convert_to_coeffs(a: Poly | Array | int, field: type[Array]) -> Array:
    """
    Convert the polynomial or finite field scalar into a coefficient array.
    """
    if isinstance(a, Poly):
        coeffs = a.coeffs
    elif isinstance(a, int):
        # Scalar multiplication
        coeffs = np.atleast_1d(field(a % field.characteristic))
    else:
        coeffs = np.atleast_1d(a)

    return coeffs


def _convert_to_integer(a: Poly | Array | int, field: type[Array]) -> int:
    """
    Convert the polynomial or finite field scalar into its integer representation.
    """
    if isinstance(a, int):
        # Scalar multiplication
        integer = a % field.characteristic
    else:
        integer = int(a)

    return integer


def _convert_to_sparse_coeffs(a: Poly | Array | int, field: type[Array]) -> tuple[np.ndarray, Array]:
    """
    Convert the polynomial or finite field scalar into its non-zero degrees and coefficients.
    """
    if isinstance(a, Poly):
        degrees = a.nonzero_degrees
        coeffs = a.nonzero_coeffs
    elif isinstance(a, int):
        # Scalar multiplication
        degrees = np.array([0])
        coeffs = np.atleast_1d(field(a % field.characteristic))
    else:
        degrees = np.array([0])
        coeffs = np.atleast_1d(a)

    return degrees, coeffs
