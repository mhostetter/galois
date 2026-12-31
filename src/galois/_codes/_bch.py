"""
A module containing general Bose-Chaudhuri-Hocquenghem (BCH) codes over GF(q).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, overload

import numpy as np
import numpy.typing as npt
from numba import bool_, int64
from numba import types as nb_types
from typing_extensions import Literal

from .._domains._function import KernelFunction
from .._fields import GF, GF2, FieldArray
from .._helper import export, extend_docstring, verify_isinstance, verify_issubclass
from .._lfsrs._berlekamp_massey import BerlekampMassey
from .._math import ilog
from .._polys import Poly, matlab_primitive_poly
from .._polys._dense import EvaluateElementwise
from ..typing import ArrayLike, ElementLike
from ._cyclic import _CyclicCode

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable

    from .._domains._dispatch import ExecutionMode


@export
class BCH(_CyclicCode):
    r"""
    A general $\mathrm{BCH}(n, k)$ code over $\mathrm{GF}(q)$.

    A $\mathrm{BCH}(n, k)$ code is a cyclic $[n, k, d]_q$ linear block code of length $n$, dimension $k$, and
    minimum distance $d$, whose symbols lie in the finite field $\mathrm{GF}(q)$. BCH codes form a broad,
    algebraically structured family of codes constructed by prescribing a consecutive run of powers of a
    primitive $n$-th root of unity as roots of the generator polynomial.

    .. info::
        :title: Shortened codes

        To create the shortened $\mathrm{BCH}(n-s, k-s)$ code, construct the full-length $\mathrm{BCH}(n, k)$
        parent code, then pass only the first $(k - s)$ message symbols to :meth:`encode` and provide only the
        first $(n - s)$ received symbols to :meth:`decode`. This produces the standard shortened BCH construction.

    The classical narrow-sense BCH construction begins with the following setup. Let $n \mid (q^m - 1)$ for some
    positive integer $m$, so that the multiplicative group of $\mathrm{GF}(q^m)$ contains a primitive $n$-th root
    of unity. Let $\alpha \in \mathrm{GF}(q^m)$ be such a primitive $n$-th root of unity.

    A BCH code of designed distance $\delta$ and starting exponent $c$ is defined by specifying that its generator
    polynomial $g(x)$ has, as zeros in the extension field $\mathrm{GF}(q^m)$, the consecutive powers

    $$
    \alpha^c,\ \alpha^{c+1},\ \ldots,\ \alpha^{c+\delta-2}.
    $$

    Since the code is cyclic over $\mathrm{GF}(q)$, its generator polynomial must itself lie in $\mathrm{GF}(q)[x]$.
    Therefore, for each prescribed root $\alpha^i$, we include its minimal polynomial over the base field. The
    generator polynomial is the least common multiple of these minimal polynomials:

    $$
    g(x) = \mathrm{LCM}\!\left( m_{\alpha^c}(x),\, m_{\alpha^{c+1}}(x),\, \ldots,\, m_{\alpha^{c+\delta-2}}(x) \right),
    $$

    where $m_{\beta}(x)$ denotes the minimal polynomial of $\beta \in \mathrm{GF}(q^m)$ over $\mathrm{GF}(q)$.

    The resulting cyclic code has length $n$, generator degree $\deg g(x)$, and therefore dimension
    $k = n - \deg g(x)$. The actual minimum distance $d$ satisfies $d \ge \delta$ by the BCH bound. Narrow-sense
    BCH codes correspond to the choice $c = 1$, i.e., roots $\alpha, \alpha^2, \ldots, \alpha^{\delta-1}$.

    This implementation supports general (not necessarily narrow-sense) BCH codes over any prime-power field
    $\mathrm{GF}(q)$, provided that $n \mid (q^m - 1)$ for the chosen extension degree $m$.

    Examples:
        Construct a binary $\textrm{BCH}(15, 7)$ code.

        .. ipython:: python

            bch = galois.BCH(15, 7); bch
            GF = bch.field; GF

        Encode a message.

        .. ipython:: python

            m = GF.Random(bch.k); m
            c = bch.encode(m); c

        Corrupt the codeword and decode the message.

        .. ipython:: python

            # Corrupt the first symbol in the codeword
            c[0] ^= 1; c
            dec_m = bch.decode(c); dec_m
            assert np.array_equal(dec_m, m)

        Instruct the decoder to return the number of corrected symbol errors.

        .. ipython:: python

            dec_m, N = bch.decode(c, return_errors=True); dec_m, N
            assert np.array_equal(dec_m, m)

    Group:
        fec
    """

    def __init__(
        self,
        n: int,
        k: int | None = None,
        d: int | None = None,
        field: type[FieldArray] | None = None,
        extension_field: type[FieldArray] | None = None,
        alpha: ElementLike | None = None,
        c: int = 1,
        systematic: bool = True,
    ) -> None:
        r"""
        Constructs a general $\textrm{BCH}(n, k)$ code over $\mathrm{GF}(q)$.

        Arguments:
            n: The codeword size $n$. If $n = q^m - 1$, the BCH code is *primitive*.
            k: The message size $k$.

                .. important::
                    Either `k` or `d` must be provided to define the code. Both may be provided as long as they are
                    consistent.

            d: The design distance $d$. This defines the number of roots $d - 1$ in the generator
                polynomial $g(x)$ over $\mathrm{GF}(q^m)$.
            field: The Galois field $\mathrm{GF}(q)$ that defines the alphabet of the codeword symbols.
                The default is `None` which corresponds to $\mathrm{GF}(2)$.
            extension_field: The Galois field $\mathrm{GF}(q^m)$ that defines the syndrome arithmetic.
                The default is `None` which corresponds to $\mathrm{GF}(q^m)$ where
                $q^{m - 1} \le n < q^m$. The default extension field will use `matlab_primitive_poly(q, m)`
                for the irreducible polynomial.
            alpha: A primitive $n$-th root of unity $\alpha$ in $\mathrm{GF}(q^m)$ that defines the
                $\alpha^c, \dots, \alpha^{c+d-2}$ roots of the generator polynomial $g(x)$.
            c: The first consecutive power $c$ of $\alpha$ that defines the
                $\alpha^c, \dots, \alpha^{c+d-2}$ roots of the generator polynomial $g(x)$.
                The default is 1. If $c = 1$, the BCH code is *narrow-sense*.
            systematic: Indicates if the encoding should be systematic, meaning the codeword is the message with
                parity appended. The default is `True`.

        See Also:
            matlab_primitive_poly, FieldArray.primitive_root_of_unity

        Examples:
            Construct a binary primitive, narrow-sense $\textrm{BCH}(15, 7)$ code.

            .. ipython:: python

                galois.BCH(15, 7)
                galois.BCH(15, d=5)
                galois.BCH(15, 7, 5)

            Construct a primitive, narrow-sense $\textrm{BCH}(26, 17)$ code over $\mathrm{GF}(3)$.

            .. ipython:: python

                GF = galois.GF(3)
                galois.BCH(26, 17, field=GF)
                galois.BCH(26, d=5, field=GF)
                galois.BCH(26, 17, 5, field=GF)

            Construct a non-primitive, narrow-sense $\textrm{BCH}(13, 4)$ code over $\mathrm{GF}(3)$.

            .. ipython:: python

                GF = galois.GF(3)
                galois.BCH(13, 4, field=GF)
                galois.BCH(13, d=7, field=GF)
                galois.BCH(13, 4, 7, field=GF)

            Discover primitive BCH codes over $\mathrm{GF}(5)$ by looping over the design distance.

            .. ipython:: python

                GF = galois.GF(5)
                n = 5**2 - 1
                for d in range(2, 11):
                    bch = galois.BCH(n, d=d, field=GF)
                    print(repr(bch))
        """
        verify_isinstance(n, int)
        verify_isinstance(k, int, optional=True)
        verify_isinstance(d, int, optional=True)
        verify_issubclass(field, FieldArray, optional=True)
        verify_issubclass(extension_field, FieldArray, optional=True)
        verify_isinstance(c, int)

        if d is not None and not d >= 1:
            raise ValueError(f"Argument 'd' must be at least 1, not {d}.")
        if not c >= 0:
            raise ValueError(f"Argument 'c' must be at least 0, not {c}.")

        if field is None:
            field = GF2
        if not field.is_prime_field:
            raise ValueError(
                "Current BCH codes over GF(q) for prime power q are not supported. "
                "Proper Galois field towers are needed first."
            )
        q = field.order  # The size of the codeword alphabet

        if extension_field is None:
            m = ilog(n, q) + 1
            assert q ** (m - 1) < n + 1 <= q**m
            irreducible_poly = matlab_primitive_poly(q, m)
            extension_field = GF(q**m, irreducible_poly=irreducible_poly)

        if alpha is None:
            alpha = extension_field.primitive_root_of_unity(n)
        else:
            alpha = extension_field(alpha)

        if d is not None:
            generator_poly, roots = _generator_poly_from_d(d, field, alpha, c)
            # Check if both `k` and `d` were provided that the code is consistent
            kk = n - generator_poly.degree
            if not k in [None, kk]:
                raise ValueError(
                    f"The requested [{n}, {k}, {d}] code is not consistent. "
                    f"When designing the code with design distance {d}, the resulting code is [{n}, {kk}, {d}]."
                )
            k = kk
        elif k is not None:
            generator_poly, roots = _generator_poly_from_k(n, k, field, alpha, c)
            # We know `d` wasn't provided, otherwise the previous `if` would have executed
            d = roots.size + 1
        else:
            raise ValueError("Argument 'k' or 'd' must be provided to define the code size.")

        # Set BCH specific attributes
        self._extension_field = extension_field
        self._alpha = alpha
        self._c = c
        self._is_primitive = n == extension_field.order - 1
        self._is_narrow_sense = c == 1

        super().__init__(n, k, d, generator_poly, roots, systematic)

    def __repr__(self) -> str:
        r"""
        A terse representation of the BCH code.

        Examples:
            Construct a binary primitive $\textrm{BCH}(15, 7)$ code.

            .. ipython:: python

                bch = galois.BCH(15, 7)
                bch

            Construct a primitive $\textrm{BCH}(26, 14)$ code over $\mathrm{GF}(3)$.

            .. ipython:: python

                bch = galois.BCH(26, 14, field=galois.GF(3))
                bch

            Construct a non-primitive $\textrm{BCH}(13, 4)$ code over $\mathrm{GF}(3)$.

            .. ipython:: python

                bch = galois.BCH(13, 4, field=galois.GF(3))
                bch
        """
        return f"<BCH Code: [{self.n}, {self.k}, {self.d}] over {self.field.name}>"

    def __str__(self) -> str:
        r"""
        A formatted string with relevant properties of the BCH code.

        Examples:
            Construct a binary primitive $\textrm{BCH}(15, 7)$ code.

            .. ipython:: python

                bch = galois.BCH(15, 7)
                print(bch)

            Construct a primitive $\textrm{BCH}(26, 14)$ code over $\mathrm{GF}(3)$.

            .. ipython:: python

                bch = galois.BCH(26, 14, field=galois.GF(3))
                print(bch)

            Construct a non-primitive $\textrm{BCH}(13, 4)$ code over $\mathrm{GF}(3)$.

            .. ipython:: python

                bch = galois.BCH(13, 4, field=galois.GF(3))
                print(bch)
        """
        string = "BCH Code:"
        string += f"\n  [n, k, d]: [{self.n}, {self.k}, {self.d}]"
        string += f"\n  field: {self.field.name}"
        string += f"\n  extension_field: {self.extension_field.name}"
        string += f"\n  generator_poly: {self.generator_poly}"
        string += f"\n  is_primitive: {self.is_primitive}"
        string += f"\n  is_narrow_sense: {self.is_narrow_sense}"
        string += f"\n  is_systematic: {self.is_systematic}"

        return string

    @extend_docstring(_CyclicCode.encode)
    def encode(self, message: ArrayLike, output: Literal["codeword", "parity"] = "codeword") -> FieldArray:
        r"""
        Examples:
            .. md-tab-set::

                .. md-tab-item:: Vector

                    Encode a single message using the $\textrm{BCH}(15, 7)$ code.

                    .. ipython:: python

                        bch = galois.BCH(15, 7)
                        GF = bch.field
                        m = GF.Random(bch.k); m
                        c = bch.encode(m); c

                    Compute the parity symbols only.

                    .. ipython:: python

                        p = bch.encode(m, output="parity"); p

                .. md-tab-item:: Vector (shortened)

                    Encode a single message using the shortened $\textrm{BCH}(12, 4)$ code.

                    .. ipython:: python

                        bch = galois.BCH(15, 7)
                        GF = bch.field
                        m = GF.Random(bch.k - 3); m
                        c = bch.encode(m); c

                    Compute the parity symbols only.

                    .. ipython:: python

                        p = bch.encode(m, output="parity"); p

                .. md-tab-item:: Matrix

                    Encode a matrix of three messages using the $\textrm{BCH}(15, 7)$ code.

                    .. ipython:: python

                        bch = galois.BCH(15, 7)
                        GF = bch.field
                        m = GF.Random((3, bch.k)); m
                        c = bch.encode(m); c

                    Compute the parity symbols only.

                    .. ipython:: python

                        p = bch.encode(m, output="parity"); p

                .. md-tab-item:: Matrix (shortened)

                    Encode a matrix of three messages using the shortened $\textrm{BCH}(12, 4)$ code.

                    .. ipython:: python

                        bch = galois.BCH(15, 7)
                        GF = bch.field
                        m = GF.Random((3, bch.k - 3)); m
                        c = bch.encode(m); c

                    Compute the parity symbols only.

                    .. ipython:: python

                        p = bch.encode(m, output="parity"); p
        """
        return super().encode(message, output=output)

    @extend_docstring(_CyclicCode.detect)
    def detect(self, codeword: ArrayLike) -> bool | npt.NDArray[np.bool_]:
        r"""
        Examples:
            .. md-tab-set::

                .. md-tab-item:: Vector

                    Encode a single message using the $\textrm{BCH}(15, 7)$ code.

                    .. ipython:: python

                        bch = galois.BCH(15, 7)
                        GF = bch.field
                        m = GF.Random(bch.k); m
                        c = bch.encode(m); c

                    Detect no errors in the valid codeword.

                    .. ipython:: python

                        bch.detect(c)

                    Detect $d_{min}-1$ errors in the codeword.

                    .. ipython:: python

                        bch.d
                        c[0:bch.d - 1] ^= 1; c
                        bch.detect(c)

                .. md-tab-item:: Vector (shortened)

                    Encode a single message using the shortened $\textrm{BCH}(12, 4)$ code.

                    .. ipython:: python

                        bch = galois.BCH(15, 7)
                        GF = bch.field
                        m = GF.Random(bch.k - 3); m
                        c = bch.encode(m); c

                    Detect no errors in the valid codeword.

                    .. ipython:: python

                        bch.detect(c)

                    Detect $d_{min}-1$ errors in the codeword.

                    .. ipython:: python

                        bch.d
                        c[0:bch.d - 1] ^= 1; c
                        bch.detect(c)

                .. md-tab-item:: Matrix

                    Encode a matrix of three messages using the $\textrm{BCH}(15, 7)$ code.

                    .. ipython:: python

                        bch = galois.BCH(15, 7)
                        GF = bch.field
                        m = GF.Random((3, bch.k)); m
                        c = bch.encode(m); c

                    Detect no errors in the valid codewords.

                    .. ipython:: python

                        bch.detect(c)

                    Detect one, two, and $d_{min}-1$ errors in the codewords.

                    .. ipython:: python

                        bch.d
                        c[0, 0:1] ^= 1
                        c[1, 0:2] ^= 1
                        c[2, 0:bch.d - 1] ^= 1
                        c
                        bch.detect(c)

                .. md-tab-item:: Matrix (shortened)

                    Encode a matrix of three messages using the shortened $\textrm{BCH}(12, 4)$ code.

                    .. ipython:: python

                        bch = galois.BCH(15, 7)
                        GF = bch.field
                        m = GF.Random((3, bch.k - 3)); m
                        c = bch.encode(m); c

                    Detect no errors in the valid codewords.

                    .. ipython:: python

                        bch.detect(c)

                    Detect one, two, and $d_{min}-1$ errors in the codewords.

                    .. ipython:: python

                        bch.d
                        c[0, 0:1] ^= 1
                        c[1, 0:2] ^= 1
                        c[2, 0:bch.d - 1] ^= 1
                        c
                        bch.detect(c)
        """
        return super().detect(codeword)

    @overload
    def decode(
        self,
        codeword: ArrayLike,
        erasures: npt.NDArray | None = None,
        output: Literal["message", "codeword"] = "message",
        return_errors: Literal[False] = False,
    ) -> FieldArray: ...

    @overload
    def decode(
        self,
        codeword: ArrayLike,
        erasures: npt.NDArray | None = None,
        output: Literal["message", "codeword"] = "message",
        return_errors: Literal[True] = True,
    ) -> tuple[FieldArray, int | np.ndarray]: ...

    @extend_docstring(_CyclicCode.decode)
    def decode(self, codeword, erasures=None, output="message", return_errors=False):
        r"""
        In decoding, the syndrome vector $\mathbf{s}$ is computed by evaluating the received codeword
        $\mathbf{r}$ in the extension field $\mathrm{GF}(q^m)$ at the roots
        $\alpha^c, \dots, \alpha^{c+d-2}$ of the generator polynomial $g(x)$. The equivalent polynomial
        operation computes the remainder of $r(x)$ by $g(x)$ in the extension field
        $\mathrm{GF}(q^m)$.

        $$\mathbf{s} = [r(\alpha^c),\ \dots,\ r(\alpha^{c+d-2})] \in \mathrm{GF}(q^m)^{d-1}$$

        $$s(x) = r(x) \bmod g(x) \in \mathrm{GF}(q^m)[x]$$

        A syndrome of zeros indicates the received codeword is a valid codeword and there are no errors. If the
        syndrome is non-zero, the decoder will find an error-locator polynomial $\sigma(x)$ and the corresponding
        error locations and values.

        Note:
            The $[n, k, d]_q$ code has $d_{min} \ge d$ minimum distance. It can detect up
            to $d_{min}-1$ errors.

        Examples:
            .. md-tab-set::

                .. md-tab-item:: Vector

                    Encode a single message using the $\textrm{BCH}(15, 7)$ code.

                    .. ipython:: python

                        bch = galois.BCH(15, 7)
                        GF = bch.field
                        m = GF.Random(bch.k); m
                        c = bch.encode(m); c

                    Corrupt $t$ symbols of the codeword.

                    .. ipython:: python

                        bch.t
                        c[0:bch.t] ^= 1; c

                    Decode the codeword and recover the message.

                    .. ipython:: python

                        d = bch.decode(c); d
                        assert np.array_equal(d, m)

                    Decode the codeword, outputting the number of corrected errors, and recover the message.

                    .. ipython:: python

                        d, e = bch.decode(c, return_errors=True); d, e
                        assert np.array_equal(d, m)

                .. md-tab-item:: Vector (shortened)

                    Encode a single message using the shortened $\textrm{BCH}(12, 4)$ code.

                    .. ipython:: python

                        bch = galois.BCH(15, 7)
                        GF = bch.field
                        m = GF.Random(bch.k - 3); m
                        c = bch.encode(m); c

                    Corrupt $t$ symbols of the codeword.

                    .. ipython:: python

                        bch.t
                        c[0:bch.t] ^= 1; c

                    Decode the codeword and recover the message.

                    .. ipython:: python

                        d = bch.decode(c); d
                        assert np.array_equal(d, m)

                    Decode the codeword, outputting the number of corrected errors, and recover the message.

                    .. ipython:: python

                        d, e = bch.decode(c, return_errors=True); d, e
                        assert np.array_equal(d, m)

                .. md-tab-item:: Matrix

                    Encode a matrix of three messages using the $\textrm{BCH}(15, 7)$ code.

                    .. ipython:: python

                        bch = galois.BCH(15, 7)
                        GF = bch.field
                        m = GF.Random((3, bch.k)); m
                        c = bch.encode(m); c

                    Corrupt the codeword. Add zero errors to the first codeword, one to the second, and two to the
                    third.

                    .. ipython:: python

                        c[1,0:1] ^= 1
                        c[2,0:2] ^= 1
                        c

                    Decode the codeword and recover the message.

                    .. ipython:: python

                        d = bch.decode(c); d
                        assert np.array_equal(d, m)

                    Decode the codeword, outputting the number of corrected errors, and recover the message.

                    .. ipython:: python

                        d, e = bch.decode(c, return_errors=True); d, e
                        assert np.array_equal(d, m)

                .. md-tab-item:: Matrix (shortened)

                    Encode a matrix of three messages using the shortened $\textrm{BCH}(12, 4)$ code.

                    .. ipython:: python

                        bch = galois.BCH(15, 7)
                        GF = bch.field
                        m = GF.Random((3, bch.k - 3)); m
                        c = bch.encode(m); c

                    Corrupt the codeword. Add zero errors to the first codeword, one to the second, and two to the
                    third.

                    .. ipython:: python

                        c[1,0:1] ^= 1
                        c[2,0:2] ^= 1
                        c

                    Decode the codeword and recover the message.

                    .. ipython:: python

                        d = bch.decode(c); d
                        assert np.array_equal(d, m)

                    Decode the codeword, outputting the number of corrected errors, and recover the message.

                    .. ipython:: python

                        d, e = bch.decode(c, return_errors=True); d, e
                        assert np.array_equal(d, m)

                .. md-tab-item:: Matrix (erasures)

                    Encode a matrix of three messages using the $\textrm{BCH}(15, 7)$ code.

                    .. ipython:: python

                        bch = galois.BCH(15, 7)
                        GF = bch.field
                        m = GF.Random((3, bch.k)); m
                        c = bch.encode(m); c

                    Corrupt the codeword. Add one error to the first codeword, two to the second, and $d - 1$ to the
                    third.

                    .. ipython:: python

                        erasures = np.zeros(c.shape, dtype=bool)
                        erasures[0,0:1] = True
                        erasures[1,0:2] = True
                        erasures[2,0:bch.d - 1] = True

                        c[erasures] += GF.Random(np.sum(erasures), low=1)
                        c

                    Decode the codeword using known error locations (erasures) and recover the message.

                    .. ipython:: python

                        d = bch.decode(c, erasures=erasures); d
                        assert np.array_equal(d, m)

                    Decode the codeword, outputting the number of corrected errors, and recover the message. Notice
                    that zero unknown errors were corrected, since all errors were provided as erasures.

                    .. ipython:: python

                        d, e = bch.decode(c, erasures=erasures, return_errors=True); d, e
                        assert np.array_equal(d, m)
        """
        return super().decode(codeword, erasures=erasures, output=output, return_errors=return_errors)

    def _decode_codeword(
        self, codeword: FieldArray, erasures: npt.NDArray | None = None
    ) -> tuple[FieldArray, npt.NDArray[np.int64]]:
        func = BCHDecode(self.field, self.extension_field)
        dec_codeword, n_errors = func(codeword, erasures, self.n, int(self.alpha), self.c, self.roots)
        dec_codeword = dec_codeword.view(self.field)
        return dec_codeword, n_errors

    @property
    @extend_docstring(_CyclicCode.field)
    def field(self) -> type[FieldArray]:
        r"""
        Examples:
            Construct a binary $\textrm{BCH}(15, 7)$ code.

            .. ipython:: python

                bch = galois.BCH(15, 7); bch
                bch.field
                print(bch.field.properties)

            Construct a $\textrm{BCH}(26, 14)$ code over $\mathrm{GF}(3)$.

            .. ipython:: python

                bch = galois.BCH(26, 14, field=galois.GF(3)); bch
                bch.field
                print(bch.field.properties)
        """
        return super().field

    @property
    def extension_field(self) -> type[FieldArray]:
        r"""
        The Galois field $\mathrm{GF}(q^m)$ that defines the BCH syndrome arithmetic.

        Examples:
            Construct a binary $\textrm{BCH}(15, 7)$ code.

            .. ipython:: python

                bch = galois.BCH(15, 7); bch
                bch.extension_field
                print(bch.extension_field.properties)

            Construct a $\textrm{BCH}(26, 14)$ code over $\mathrm{GF}(3)$.

            .. ipython:: python

                bch = galois.BCH(26, 14, field=galois.GF(3)); bch
                bch.extension_field
                print(bch.extension_field.properties)
        """
        return self._extension_field

    @property
    @extend_docstring(_CyclicCode.n)
    def n(self) -> int:
        r"""
        Examples:
            Construct a binary $\textrm{BCH}(15, 7)$ code.

            .. ipython:: python

                bch = galois.BCH(15, 7); bch
                bch.n

            Construct a $\textrm{BCH}(26, 14)$ code over $\mathrm{GF}(3)$.

            .. ipython:: python

                bch = galois.BCH(26, 14, field=galois.GF(3)); bch
                bch.n
        """
        return super().n

    @property
    @extend_docstring(_CyclicCode.k)
    def k(self) -> int:
        r"""
        Examples:
            Construct a binary $\textrm{BCH}(15, 7)$ code.

            .. ipython:: python

                bch = galois.BCH(15, 7); bch
                bch.k

            Construct a $\textrm{BCH}(26, 14)$ code over $\mathrm{GF}(3)$.

            .. ipython:: python

                bch = galois.BCH(26, 14, field=galois.GF(3)); bch
                bch.k
        """
        return super().k

    @property
    @extend_docstring(_CyclicCode.d)
    def d(self) -> int:
        r"""
        Notes:
            The minimum distance of a BCH code may be greater than the design distance, i.e. $d_{min} \ge d$.

        Examples:
            Construct a binary $\textrm{BCH}(15, 7)$ code.

            .. ipython:: python

                bch = galois.BCH(15, 7); bch
                bch.d

            Construct a $\textrm{BCH}(26, 14)$ code over $\mathrm{GF}(3)$.

            .. ipython:: python

                bch = galois.BCH(26, 14, field=galois.GF(3)); bch
                bch.d
        """
        return super().d

    @property
    @extend_docstring(_CyclicCode.t)
    def t(self) -> int:
        r"""
        Examples:
            Construct a binary $\textrm{BCH}(15, 7)$ code.

            .. ipython:: python

                bch = galois.BCH(15, 7); bch
                bch.t

            Construct a $\textrm{BCH}(26, 14)$ code over $\mathrm{GF}(3)$.

            .. ipython:: python

                bch = galois.BCH(26, 14, field=galois.GF(3)); bch
                bch.t
        """
        return super().t

    @property
    @extend_docstring(_CyclicCode.generator_poly)
    def generator_poly(self) -> Poly:
        r"""
        Examples:
            Construct a binary narrow-sense $\textrm{BCH}(15, 7)$ code with first consecutive root
            $\alpha$.

            .. ipython:: python

                bch = galois.BCH(15, 7); bch
                bch.generator_poly
                bch.roots
                # Evaluate the generator polynomial at its roots in GF(q^m)
                bch.generator_poly(bch.roots, field=bch.extension_field)

            Construct a binary non-narrow-sense $\textrm{BCH}(15, 7)$ code with first consecutive root
            $\alpha^3$. Notice the design distance of this code is only 3 and it only has 2 roots
            in $\mathrm{GF}(2^4)$.

            .. ipython:: python

                bch = galois.BCH(15, 7, c=3); bch
                bch.generator_poly
                bch.roots
                # Evaluate the generator polynomial at its roots in GF(q^m)
                bch.generator_poly(bch.roots, field=bch.extension_field)
        """
        return super().generator_poly

    @property
    @extend_docstring(_CyclicCode.parity_check_poly)
    def parity_check_poly(self) -> Poly:
        r"""
        Examples:
            Construct a binary primitive $\textrm{BCH}(15, 7)$ code.

            .. ipython:: python

                bch = galois.BCH(15, 7); bch
                bch.parity_check_poly
                bch.H

            Construct a non-primitive $\textrm{BCH}(13, 4)$ code over $\mathrm{GF}(3)$.

            .. ipython:: python

                bch = galois.BCH(13, 4, field=galois.GF(3)); bch
                bch.parity_check_poly
                bch.H
        """
        return super().parity_check_poly

    @property
    @extend_docstring(_CyclicCode.roots)
    def roots(self) -> FieldArray:
        r"""
        These are consecutive powers of $\alpha^c$, specifically $\alpha^c, \dots, \alpha^{c+d-2}$.

        Examples:
            Construct a binary narrow-sense $\textrm{BCH}(15, 7)$ code with first consecutive root
            $\alpha$.

            .. ipython:: python

                bch = galois.BCH(15, 7); bch
                bch.roots
                bch.generator_poly
                # Evaluate the generator polynomial at its roots in GF(q^m)
                bch.generator_poly(bch.roots, field=bch.extension_field)

            Construct a binary non-narrow-sense $\textrm{BCH}(15, 7)$ code with first consecutive root
            $\alpha^3$. Notice the design distance of this code is only 3 and it only has 2 roots
            in $\mathrm{GF}(2^4)$.

            .. ipython:: python

                bch = galois.BCH(15, 7, c=3); bch
                bch.roots
                bch.generator_poly
                # Evaluate the generator polynomial at its roots in GF(q^m)
                bch.generator_poly(bch.roots, field=bch.extension_field)
        """
        return super().roots

    @property
    def alpha(self) -> FieldArray:
        r"""
        A primitive $n$-th root of unity $\alpha$ in $\mathrm{GF}(q^m)$ whose consecutive powers
        $\alpha^c, \dots, \alpha^{c+d-2}$ are roots of the generator polynomial $g(x)$
        in $\mathrm{GF}(q^m)$.

        Examples:
            Construct a binary primitive $\textrm{BCH}(15, 7)$ code.

            .. ipython:: python

                bch = galois.BCH(15, 7); bch
                bch.alpha
                assert bch.roots[0] == bch.alpha ** bch.c
                assert bch.alpha.multiplicative_order() == bch.n

            Construct a non-primitive $\textrm{BCH}(13, 7)$ code over $\mathrm{GF}(3)$.

            .. ipython:: python

                bch = galois.BCH(13, 7, field=galois.GF(3)); bch
                bch.alpha
                assert bch.roots[0] == bch.alpha ** bch.c
                assert bch.alpha.multiplicative_order() == bch.n

        Group:
            Polynomials

        Order:
            72
        """
        return self._alpha

    @property
    def c(self) -> int:
        r"""
        The first consecutive power $c$ of $\alpha$ that defines the roots
        $\alpha^c, \dots, \alpha^{c+d-2}$ of the generator polynomial $g(x)$.

        Examples:
            Construct a binary narrow-sense $\textrm{BCH}(15, 7)$ code with first consecutive root
            $\alpha$.

            .. ipython:: python

                bch = galois.BCH(15, 7); bch
                bch.c
                assert bch.roots[0] == bch.alpha ** bch.c

            Construct a binary non-narrow-sense $\textrm{BCH}(15, 7)$ code with first consecutive root
            $\alpha^3$. Notice the design distance of this code is only 3.

            .. ipython:: python

                bch = galois.BCH(15, 7, c=3); bch
                bch.c
                assert bch.roots[0] == bch.alpha ** bch.c

        Group:
            Polynomials

        Order:
            72
        """
        return self._c

    @property
    @extend_docstring(_CyclicCode.G)
    def G(self) -> FieldArray:
        r"""
        Examples:
            Construct a binary primitive $\textrm{BCH}(15, 7)$ code.

            .. ipython:: python

                bch = galois.BCH(15, 7); bch
                bch.G

            Construct a non-primitive $\textrm{BCH}(13, 4)$ code over $\mathrm{GF}(3)$.

            .. ipython:: python

                bch = galois.BCH(13, 4, field=galois.GF(3)); bch
                bch.G

            .. ipython:: python

                bch = galois.BCH(13, 4, field=galois.GF(3), systematic=False); bch
                bch.G
                bch.generator_poly
        """
        return super().G

    @property
    @extend_docstring(_CyclicCode.H)
    def H(self) -> FieldArray:
        r"""
        Examples:
            Construct a binary primitive $\textrm{BCH}(15, 7)$ code.

            .. ipython:: python

                bch = galois.BCH(15, 7); bch
                bch.H
                bch.parity_check_poly

            Construct a non-primitive $\textrm{BCH}(13, 4)$ code over $\mathrm{GF}(3)$.

            .. ipython:: python

                bch = galois.BCH(13, 4, field=galois.GF(3)); bch
                bch.H
                bch.parity_check_poly
        """
        return super().H

    @property
    def is_primitive(self) -> bool:
        r"""
        Indicates if the BCH code is *primitive*, meaning $n = q^m - 1$.

        Examples:
            Construct a binary primitive $\textrm{BCH}(15, 7)$ code.

            .. ipython:: python

                bch = galois.BCH(15, 7); bch
                assert bch.is_primitive
                assert bch.n == bch.extension_field.order - 1

            Construct a non-primitive $\textrm{BCH}(13, 7)$ code over $\mathrm{GF}(3)$.

            .. ipython:: python

                bch = galois.BCH(13, 7, field=galois.GF(3)); bch
                assert not bch.is_primitive
                assert not bch.n == bch.extension_field.order - 1
        """
        return self._is_primitive

    @property
    def is_narrow_sense(self) -> bool:
        r"""
        Indicates if the BCH code is *narrow-sense*, meaning the roots of the generator polynomial are consecutive
        powers of $\alpha$ starting at 1, that is $\alpha, \dots, \alpha^{d-1}$.

        Examples:
            Construct a binary narrow-sense $\textrm{BCH}(15, 7)$ code with first consecutive root
            $\alpha$.

            .. ipython:: python

                bch = galois.BCH(15, 7); bch
                assert bch.is_narrow_sense
                assert bch.c == 1
                bch.generator_poly
                bch.roots

            Construct a binary non-narrow-sense $\textrm{BCH}(15, 7)$ code with first consecutive root
            $\alpha^3$. Notice the design distance of this code is only 3.

            .. ipython:: python

                bch = galois.BCH(15, 7, c=3); bch
                assert not bch.is_narrow_sense
                assert not bch.c == 1
                bch.generator_poly
                bch.roots
        """
        return self._is_narrow_sense

    @property
    @extend_docstring(_CyclicCode.is_systematic)
    def is_systematic(self) -> bool:
        r"""
        Examples:
            Construct a non-primitive $\textrm{BCH}(13, 4)$ systematic code over $\mathrm{GF}(3)$.

            .. ipython:: python

                bch = galois.BCH(13, 4, field=galois.GF(3)); bch
                assert bch.is_systematic
                bch.G

            Construct a non-primitive $\textrm{BCH}(13, 4)$ non-systematic code over $\mathrm{GF}(3)$.

            .. ipython:: python

                bch = galois.BCH(13, 4, field=galois.GF(3), systematic=False); bch
                assert not bch.is_systematic
                bch.G
                bch.generator_poly
        """
        return super().is_systematic


def _generator_poly_from_d(
    d: int,
    field: type[FieldArray],
    alpha: FieldArray,
    c: int,
    max_degree: int | None = None,
) -> tuple[Poly, FieldArray]:
    """
    Builds the BCH generator from consecutive roots, stopping before exceeding max_degree.
    """
    generator_poly = Poly(1, field=field)
    roots = alpha ** (c + np.arange(0, d - 1))

    minimal_polys = set()
    for i, root in enumerate(roots):
        mi = root.minimal_poly()
        if mi in minimal_polys:
            continue
        if max_degree is not None and generator_poly.degree + mi.degree > max_degree:
            return generator_poly, roots[:i]
        generator_poly *= mi
        minimal_polys.add(mi)

    return generator_poly, roots


def _generator_poly_from_k(
    n: int,
    k: int,
    field: type[FieldArray],
    alpha: FieldArray,
    c: int,
) -> tuple[Poly, FieldArray]:
    """
    Determines the BCH generator polynomial from the message size k.
    """
    # A degree n-k generator has at most n-k distinct roots. Include every consecutive
    # root that shares an existing factor to obtain the largest possible design distance.
    degree = n - k
    if 0 <= degree <= n:
        generator_poly, roots = _generator_poly_from_d(degree + 1, field, alpha, c, max_degree=degree)
        if generator_poly.degree == degree:
            return generator_poly, roots

    raise ValueError(f"The BCH({n}, {k}) code over {field.name} with alpha={alpha} and c={c} does not exist.")


class BCHDecode(KernelFunction):
    """
    Performs general BCH and Reed-Solomon decoding.

    References:
        - Lin, S. and Costello, D. Error Control Coding. Section 7.4.
    """

    def __init__(self, domain: type[FieldArray], extension_field: type[FieldArray]) -> None:
        super().__init__(domain)
        self.extension_field = extension_field

    def _cache_key(self, mode: ExecutionMode) -> Hashable:
        # The extension selects the execution mode. Base subtraction uses
        # explicit arithmetic and therefore needs no base lookup tables.
        return type(self), mode, self.extension_field

    def __call__(
        self,
        codeword: FieldArray,
        erasures: npt.NDArray[np.bool_],
        design_n: int,
        alpha: int,
        c: int,
        roots: FieldArray,
    ) -> tuple[FieldArray, npt.NDArray[np.int64]]:
        mode = self.extension_field.ufunc_mode
        if mode != "python-calculate":
            dec_codeword, n_errors = self.resolve(mode)(
                codeword.astype(np.int64),
                erasures.astype(np.bool_),
                design_n,
                alpha,
                c,
                roots.astype(np.int64),
            )
        else:
            dec_codeword, n_errors = self.resolve(mode)(
                codeword.view(np.ndarray),
                erasures.view(np.ndarray),
                design_n,
                alpha,
                c,
                roots.view(np.ndarray),
            )

        dec_codeword = dec_codeword.astype(codeword.dtype)
        dec_codeword = dec_codeword.view(self.domain)

        return dec_codeword, n_errors

    # Return: (int64[:, :], int64[:])
    _SIGNATURE = nb_types.FunctionType(
        nb_types.Tuple((int64[:, :], int64[:]))(
            int64[:, :],  # codewords
            bool_[:, :],  # erasures
            int64,  # design_n
            int64,  # alpha
            int64,  # c
            int64[:],  # roots
        )
    )

    def _make_implementation(self, mode: ExecutionMode) -> Callable:
        # Base field operations
        base_mode = "python-calculate" if mode == "python-calculate" else "jit-calculate"
        SUBTRACT_BASE = self.domain._subtract.kernel.call_only(base_mode)

        # Extension field operations
        CHARACTERISTIC = self.extension_field.characteristic
        SUBTRACT = self.extension_field._subtract.kernel.call_only(mode)
        MULTIPLY = self.extension_field._multiply.kernel.call_only(mode)
        RECIPROCAL = self.extension_field._reciprocal.kernel.call_only(mode)
        POWER = self.extension_field._power.kernel.call_only(mode)
        CONVOLVE = self.extension_field._convolve.resolve(mode)
        POLY_EVALUATE = EvaluateElementwise(self.extension_field).resolve(mode)
        BERLEKAMP_MASSEY = BerlekampMassey(self.extension_field).resolve(mode)

        def implementation(codewords, erasures, design_n, alpha, c, roots):  # pragma: no cover
            assert codewords.shape == erasures.shape
            dtype = codewords.dtype
            n_codewords = codewords.shape[0]  # The number of codewords
            n = codewords.shape[1]  # The codeword size (could be less than the design n for shortened codes)
            d = roots.size + 1  # The design distance

            dec_codewords = codewords.copy()
            n_errors = np.zeros(n_codewords, dtype=np.int64)

            for ni in range(n_codewords):
                # r is the received codeword over GF(q), but syndrome arithmetic is in GF(q^m).
                # If q^m == q, then the same field object works. Otherwise, you embed r's
                # symbols into GF(q^m).
                received = codewords[ni, :][::-1]  # NOTE: Make ascending degrees
                erasure_positions = np.where(erasures[ni, :][::-1])[0]  # NOTE: Make ascending degrees
                u = erasure_positions.size  # The number of erasures

                received[erasure_positions] = 0  # Erasures are treated as zeros in the received polynomial

                if u > d - 1:
                    # Too many erasures to correct at all
                    n_errors[ni] = -1
                    continue

                ###########################################################################
                # 1. Compute syndromes S_ℓ = r(α^{c + ℓ}), ℓ = 0..d-2
                ###########################################################################
                # The syndrome polynomial is:
                #    S(x) = S_0 + S_1 x + ... + S_{d-2} x^{d-2}
                #
                # Evaluate r(x) at α^{c + ℓ}:
                #   S_ℓ = r(α^{c+ℓ})
                syndrome = POLY_EVALUATE(received[::-1], roots)
                # NOTE: POLY_EVALUATE() expects the polynomial coefficients in descending order

                if np.all(syndrome == 0) and u == 0:
                    # If the syndrome is all zeros and there are no erasures, then there are no errors
                    # print("Syndrome is zero and no erasures; no errors to correct.")
                    continue

                ###########################################################################
                # 2. Construct erasure locator polynomial Γ(x)
                ###########################################################################
                # Erasure positions are known: e_k ∈ {0, 1, ..., n-1}, k = 1..u.
                # Define erasure locators:
                #   Y_k = α^{e_k}
                #
                # The erasure locator polynomial is:
                #   Γ(x) = ∏_{k=1}^u (1 - Y_k x)
                #
                # This is analogous to the error locator polynomial, but known a priori.
                gamma = np.array([1], dtype=dtype)  # Start with Γ(x) = 1
                for e_pos in erasure_positions:
                    Y_k = POWER(alpha, e_pos)  # The erasure locator Y_k = α^{e_k}
                    one_minus_Y_k_x = np.array([1, SUBTRACT(0, Y_k)], dtype=dtype)
                    gamma = CONVOLVE(gamma, one_minus_Y_k_x)

                ###########################################################################
                # 3. Form modified syndromes: S'(x) = Γ(x) * S(x) mod x^{d-1}
                ###########################################################################
                # The syndrome polynomial is:
                #   S(x) = S_0 + S_1 x + ... + S_{d-2} x^{d-2}.
                #
                # Multiplying by Γ(x) gives:
                #   S'(x) = Γ(x) S(x) (mod x^{d-1}).
                #
                # Coefficient-wise (convolution):
                #   S'_ℓ = sum_{i=0}^ℓ Γ_i S_{ℓ - i},   for ℓ = 0..d-2
                #
                # This S' sequence incorporates the erasure information into the syndromes.
                syndrome_prime = CONVOLVE(gamma, syndrome)  # Compute Γ(x) * S(x)
                syndrome_prime = syndrome_prime[: d - 1]  # Reduce mod x^{d-1}

                ###########################################################################
                # 4. Run Berlekamp-Massey on {S'_u, ..., S'_{d-2}} to find Λ(x)
                ###########################################################################
                # We treat S'_ℓ as a linear recurrent sequence:
                #   S'_ℓ + Λ_1 S'_{ℓ-1} + ... + Λ_v S'_{ℓ-v} = 0, for ℓ ≥ u.
                #
                # The shortest such recurrence defines the error-locator polynomial:
                #   Λ(x) = 1 + Λ_1 x + ... + Λ_v x^v.
                #
                # This Λ(x) locates *errors only* (not erasures).
                if u < d - 1:
                    # If u < d - 1, there are modified syndromes to run BM on
                    lambda_ = BERLEKAMP_MASSEY(syndrome_prime[u:])[::-1]
                    # NOTE: BERLEKAMP_MASSEY() returns the connection polynomial C(x) in degree-descending order
                else:
                    # If u == d - 1, then there are no modified syndromes to run BM on
                    lambda_ = np.array([1], dtype=dtype)  # Λ(x) = 1
                v = lambda_.size - 1  # The number of errors, which is the degree of the error-locator polynomial

                # Check the error/erasure decoding bound: 2v + u <= d - 1
                if 2 * v + u > d - 1:
                    n_errors[ni] = -1  # Too many errors + erasures to correct
                    continue

                # If v == 0 and u > 0, we still have only erasures, which will be handled
                # by Λ_total(x) = Γ(x) * 1 = Γ(x).

                ###########################################################################
                # 5. Form total locator polynomial Λ_total(x) = Γ(x) * Λ(x)
                ###########################################################################
                # Γ(x) locates erasures.
                # Λ(x) locates errors.
                #
                # The combined locator polynomial is:
                #   Λ_total(x) = Γ(x) Λ(x).
                #   Λ_total(x) = Λ_total_0 + Λ_total_1 x + ... + Λ_total_L x^L.
                #
                # Its roots (in x) correspond to both erasures and errors.
                lambda_total = CONVOLVE(gamma, lambda_)
                L_total = lambda_total.size - 1  # Degree of Λ_total

                ###########################################################################
                # 6. Chien search: find all positions i where Λ_total(α^{-i}) = 0
                ###########################################################################
                # For each position i = 0..n-1, define:
                #   X_i = α^i.
                #
                # The root test is:
                #   Λ_total(X_i^{-1}) = 0.
                #
                # If this holds, then there is an error/erasure at position i.
                error_positions = []  # Includes both true errors and erasures
                error_locators_inv = []  # Store X_i^{-1} = α^{-i}
                for i in range(design_n):
                    X_i_inv = POWER(alpha, -i)  # X_i^{-1} = α^{-i}
                    val = POLY_EVALUATE(lambda_total[::-1], np.array([X_i_inv], dtype=dtype))[0]
                    # NOTE: POLY_EVALUATE() expects the polynomial coefficients in descending order
                    if val == 0:
                        if i >= n:
                            # Root in shortened (zeroed) part. Treat as failure (too many errors)
                            n_errors[ni] = -1
                            continue
                        error_positions.append(i)
                        error_locators_inv.append(X_i_inv)
                v_total = len(error_positions)  # Let v_total = number of roots = v + u (errors + erasures)

                # Optional sanity check: v_total should be v + u
                # (sometimes constraints, shortened codes, etc. require care here).
                if v_total != v + u:
                    n_errors[ni] = -1
                    continue

                ###########################################################################
                # 7. Form modified evaluator polynomial Ω'(x)
                ###########################################################################
                # The *error-only* key equation with erasures is:
                #   Λ(x) S'(x) ≡ Ω'(x)  (mod x^{d-1}),
                #
                # where:
                #   Λ(x) = error-only locator polynomial,
                #   S'(x) = modified syndrome polynomial,
                #   Ω'(x) = modified evaluator polynomial.
                #
                # So we can compute:
                #   Ω'(x) = (Λ(x) * S'(x)) mod x^{d-1}.
                #
                # In coefficient form, we multiply polynomials and truncate.
                omega_prime = CONVOLVE(lambda_, syndrome_prime)  # Λ(x) * S'(x)
                omega_prime = omega_prime[: d - 1]  # Take mod x^{d-1}

                ###########################################################################
                # 8. Compute derivative Λ_total'(x) for Forney's formula
                ###########################################################################
                # The formal derivative of
                #   Λ_total(x) = sum_{j=0}^{L_total} Λ_total_j x^j
                #   Λ_total(x) = Λ_total_0 + Λ_total_1 x + Λ_total_2 x^2 + ...
                # is
                #   Λ_total'(x) = sum_{j=1}^{L_total} j * Λ_total_j x^{j-1}
                #   Λ_total'(x) = Λ_total_1 + 2*Λ_total_2 x + 3*Λ_total_3 x^2 + ...
                #
                # Over GF(q^m), the scalar j is taken modulo the field characteristic p.
                lambda_total_prime = np.zeros(L_total, dtype=dtype)
                for j in range(1, L_total + 1):
                    degree = j - 1  # The degree of x in the derivative
                    lambda_total_prime[degree] = MULTIPLY(j % CHARACTERISTIC, lambda_total[j])  # Scalar multiplication

                ###########################################################################
                # 9. Use generalized Forney formula to compute error values E_j
                ###########################################################################
                # For each locator X_j = α^{i_j}, with root at X_j^{-1}, the error magnitude
                # in the error+erasure setting is:
                #
                #   E_j = - [ Ω'(X_j^{-1}) / Λ_total'(X_j^{-1}) ] * X_j^{1-c}
                #
                # where:
                #   X_j = α^{i_j}  (the locator),
                #   X_j^{-1} is the argument to the polynomials,
                #   c is the BCH starting exponent (narrow-sense: c = 1).
                #
                # So, for each error/erasure location i = error_positions[j]:
                #   X_j = α^{i},
                #   x_inv = X_j^{-1},
                #   numerator     = Ω'(x_inv),
                #   denominator   = Λ_total'(x_inv),
                #   E_j = - numerator * (denominator)^{-1} * X_j^{1-c}.
                error_values = []
                for X_j_inv in error_locators_inv:
                    # numerator = Ω'(X_j^{-1})
                    numerator = POLY_EVALUATE(omega_prime[::-1], np.array([X_j_inv], dtype=dtype))[0]
                    # NOTE: POLY_EVALUATE() expects the polynomial coefficients in descending order

                    # denominator = Λ_total'(X_j^{-1})
                    denominator = POLY_EVALUATE(lambda_total_prime[::-1], np.array([X_j_inv], dtype=dtype))[0]
                    # NOTE: POLY_EVALUATE() expects the polynomial coefficients in descending order

                    if denominator == 0:
                        # This can indicate a decoding failure or multiple root issues
                        n_errors[ni] = -1
                        continue
                        # raise ZeroDivisionError("Denominator zero in Forney's formula.")

                    # Compute E_j = - Ω'(X_j^{-1}) * (Λ_total'(X_j^{-1}))^{-1} * X_j^{-c}
                    E_j = MULTIPLY(numerator, RECIPROCAL(denominator))
                    E_j = MULTIPLY(E_j, POWER(X_j_inv, c - 1))  # X_j^{1-c} = (X_j^{-1})^{c-1}
                    E_j = SUBTRACT(0, E_j)  # Negate
                    error_values.append(E_j)

                ###########################################################################
                # 10. Correct the received word at all error/erasure positions
                ###########################################################################
                # Let r_i be the received symbol at position i. Then:
                #
                #   c_hat_i = r_i - E_j   at error/erasure locations i = i_j.
                #
                # Note: for erasures, r_i is "unknown", but you can treat it as a variable
                # that is replaced entirely by -E_j if r_i was temporarily set to zero.
                codeword = received.copy()  # Make a copy so we don't overwrite the input r
                for i in range(len(error_positions)):
                    pos = error_positions[i]
                    E_j = error_values[i]
                    # In GF(q), subtraction is the same as addition with the negative.
                    # c_hat[pos] = r[pos] - E_j
                    codeword[pos] = SUBTRACT_BASE(codeword[pos], E_j)

                dec_codewords[ni, :] = codeword[::-1]  # NOTE: Convert back to descending degrees
                n_errors[ni] = v  # The number of corrected errors

            return dec_codewords, n_errors

        return implementation
