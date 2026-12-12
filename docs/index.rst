.. container:: galois-home-hero

   .. image:: ../logo/galois-logo.png
      :align: center
      :alt: Galois
      :class: galois-heading-light

   .. image:: ../logo/galois-logo-white.svg
      :align: center
      :alt: Galois
      :class: galois-heading-dark

   .. container:: galois-home-tagline

      Finite field arithmetic for NumPy

   .. container:: galois-home-actions

      :doc:`Get started <getting-started>` :doc:`Browse the API <api>`

.. .. raw:: html

..    <div class="galois-badges">
..       <div class="galois-badge-row" role="group" aria-label="Package information">
..          <a href="https://pypi.org/project/galois">
..             <img alt="Latest PyPI release" src="https://img.shields.io/pypi/v/galois?label=PyPI&amp;labelColor=39382e&amp;color=fbbf24">
..          </a>
..          <a href="https://pypi.org/project/galois">
..             <img alt="Supported Python versions" src="https://img.shields.io/pypi/pyversions/galois?label=Python&amp;labelColor=39382e&amp;color=ffad52">
..          </a>
..          <a href="https://pypi.org/project/galois">
..             <img alt="Wheel availability" src="https://img.shields.io/pypi/wheel/galois?label=Wheel&amp;labelColor=39382e">
..          </a>
..          <a href="https://pypi.org/project/galois">
..             <img alt="Package license" src="https://img.shields.io/pypi/l/galois?label=License&amp;labelColor=39382e&amp;color=ba393b">
..          </a>
..          <a href="https://pypistats.org/packages/galois">
..             <img alt="Monthly PyPI downloads" src="https://img.shields.io/pypi/dm/galois?label=Downloads&amp;labelColor=39382e&amp;color=64e8b1">
..          </a>
..       </div>
..       <div class="galois-badge-row" role="group" aria-label="Project status">
..          <a href="https://github.com/mhostetter/galois/actions/workflows/lint.yaml">
..             <img alt="Lint workflow status" src="https://img.shields.io/github/actions/workflow/status/mhostetter/galois/lint.yaml?branch=main&amp;label=Lint&amp;labelColor=39382e">
..          </a>
..          <a href="https://github.com/mhostetter/galois/actions/workflows/build.yaml">
..             <img alt="Build workflow status" src="https://img.shields.io/github/actions/workflow/status/mhostetter/galois/build.yaml?branch=main&amp;label=Build&amp;labelColor=39382e">
..          </a>
..          <a href="https://github.com/mhostetter/galois/actions/workflows/test.yaml">
..             <img alt="Test workflow status" src="https://img.shields.io/github/actions/workflow/status/mhostetter/galois/test.yaml?branch=main&amp;label=Tests&amp;labelColor=39382e">
..          </a>
..          <a href="https://codecov.io/gh/mhostetter/galois">
..             <img alt="Code coverage on main" src="https://img.shields.io/codecov/c/github/mhostetter/galois/main?label=Coverage&amp;labelColor=39382e">
..          </a>
..       </div>
..    </div>

The :mod:`galois` library is a Python 3 package that extends NumPy arrays to operate over finite fields.

The user creates a :class:`~galois.FieldArray` subclass using `GF = galois.GF(p**m)`. `GF` is a subclass of :class:`numpy.ndarray`
and its constructor `x = GF(array_like)` mimics the signature of :func:`numpy.array`. The :class:`~galois.FieldArray` `x` is operated
on like any other NumPy array except all arithmetic is performed in $\mathrm{GF}(p^m)$, rather than the real numbers
$\mathbb{R}$.

Internally, the finite field arithmetic is implemented by replacing `NumPy ufuncs <https://numpy.org/doc/stable/reference/ufuncs.html>`_ with specialized versions.
The new ufuncs are written in pure Python and `just-in-time compiled <https://numba.pydata.org/numba-doc/dev/user/vectorize.html>`_ with
`Numba <https://numba.pydata.org/>`_. The ufuncs can be configured to use either lookup tables (for speed) or explicit
calculation (for memory savings).

.. admonition:: Disclaimer
   :class: warning

   The algorithms implemented in the NumPy ufuncs are not constant-time, but were instead designed for performance. As such, the
   library could be vulnerable to a `side-channel timing attack <https://en.wikipedia.org/wiki/Timing_attack>`_. This library is not
   intended for production security, but instead for research & development, reverse engineering, cryptanalysis, experimentation,
   and general education.

Features
--------

- Supports all Galois fields $\mathrm{GF}(p^m)$, including arbitrarily large fields.
- **Faster** than native NumPy. `GF(x) * GF(y)` is often faster than `(x * y) % p` for $\mathrm{GF}(p)$.
- Seamless integration with NumPy -- normal NumPy functions work on :class:`~galois.FieldArray` instances.
- Linear algebra over finite fields using normal :mod:`numpy.linalg` functions.
- Linear transforms over finite fields, such as the FFT with :func:`numpy.fft.fft` and the NTT with :func:`~galois.ntt`.
- Functions to generate irreducible, primitive, and Conway polynomials.
- Univariate polynomials over finite fields with :class:`~galois.Poly`.
- Forward error correction codes with :class:`~galois.BCH` and :class:`~galois.ReedSolomon`.
- Fibonacci and Galois linear-feedback shift registers over any finite field with :class:`~galois.FLFSR` and :class:`~galois.GLFSR`.
- Various number theoretic functions.
- Integer factorization and accompanying algorithms.
- Prime number generation and primality testing.

Roadmap
-------

- Galois ring arrays
- GPU support
- Elliptic curves over finite fields

Acknowledgements
----------------

The :mod:`galois` library is an extension of, and completely dependent on, `NumPy <https://numpy.org/>`_. It also heavily
relies on `Numba <https://numba.pydata.org/>`_ and the `LLVM just-in-time compiler <https://llvm.org/>`_ for optimizing performance
of the finite field arithmetic.

`Frank Luebeck's compilation <http://www.math.rwth-aachen.de/~Frank.Luebeck/data/ConwayPol/index.html>`_ of Conway polynomials and
`Wolfram's compilation <https://datarepository.wolframcloud.com/resources/Primitive-Polynomials/>`_ of primitive polynomials are used
for efficient polynomial lookup, when possible.

`The Cunningham Book's tables <https://homes.cerias.purdue.edu/~ssw/cun/third/index.html>`_ of prime factorizations, $b^n \pm 1$
for $b \in \{2, 3, 5, 6, 7, 10, 11, 12\}$, are used to generate factorization lookup tables. These lookup tables speed-up the
creation of large finite fields by avoiding the need to factor large integers.

`Sage <https://www.sagemath.org/>`_ is used extensively for generating test vectors for finite field arithmetic and polynomial arithmetic.
`SymPy <https://www.sympy.org/en/index.html>`_ is used to generate some test vectors. `Octave <https://www.gnu.org/software/octave/index>`_
is used to generate test vectors for forward error correction codes.

This library would not be possible without all of the other libraries mentioned. Thank you to all their developers.

Citation
--------

If this library was useful to you in your research, please cite us. Following the `GitHub citation standards <https://docs.github.com/en/github/creating-cloning-and-archiving-repositories/creating-a-repository-on-github/about-citation-files>`_, here is the recommended citation.

.. md-tab-set::

   .. md-tab-item:: BibTeX

      .. code-block:: latex

         @software{Hostetter_Galois_2020,
            title = {{Galois: A performant NumPy extension for Galois fields}},
            author = {Hostetter, Matt},
            month = {11},
            year = {2020},
            url = {https://github.com/mhostetter/galois},
         }

   .. md-tab-item:: APA

      .. code-block:: text

         Hostetter, M. (2020). Galois: A performant NumPy extension for Galois fields [Computer software]. https://github.com/mhostetter/galois


.. toctree::
   :caption: Getting Started
   :hidden:

   getting-started.rst

.. toctree::
   :caption: Basic Usage
   :hidden:

   basic-usage/array-classes.rst
   basic-usage/compilation-modes.rst
   basic-usage/element-representation.rst
   basic-usage/array-creation.rst
   basic-usage/array-arithmetic.rst
   basic-usage/poly.rst
   basic-usage/poly-arithmetic.rst

.. toctree::
   :caption: Tutorials
   :hidden:

   tutorials/intro-to-prime-fields.rst
   tutorials/intro-to-extension-fields.rst

.. toctree::
   :caption: Performance
   :hidden:

   performance/prime-fields.rst
   performance/binary-extension-fields.rst
   performance/benchmarks.rst

.. toctree::
   :caption: Development
   :hidden:

   development/installation.rst
   development/formatting.rst
   development/unit-tests.rst
   development/documentation.rst

.. toctree::
   :caption: API Reference
   :hidden:
   :maxdepth: 2

   api.rst

.. toctree::
   :caption: Release Notes
   :hidden:

   release-notes/versioning.rst
   release-notes/unreleased.md
   release-notes/v0.4.md
   release-notes/v0.3.md
   release-notes/v0.2.md
   release-notes/v0.1.md
   release-notes/v0.0.md

.. toctree::
   :caption: Index
   :hidden:

   genindex
