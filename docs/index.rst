:hide-navigation:
:hide-toc:

.. title:: Finite field arithmetic for NumPy

.. container:: galois-home-hero

   .. container:: galois-home-intro

      .. image:: ../logo/galois-logo.svg
         :alt: Galois
         :class: galois-heading-light

      .. image:: ../logo/galois-logo-white.svg
         :alt: Galois
         :class: galois-heading-dark

      .. rubric:: Finite field arithmetic *for NumPy*
         :heading-level: 1

      The :mod:`galois` Python library extends NumPy arrays to work over finite fields.
      Solve linear systems, factor polynomials, and correct errors in a message.

      .. code-block:: console

         $ python3 -m pip install galois

      .. container:: galois-home-actions

         :doc:`Get started <basic-usage/getting-started>` :doc:`API reference <api>`

   .. container:: galois-home-example

      .. rubric:: What is 1 divided by 2?
         :heading-level: 2

      Switch fields to see how the answer changes.

      .. md-tab-set::

         .. md-tab-item:: GF(7)

            .. ipython:: python

               import galois
               GF = galois.GF(7)
               x = GF([1, 2, 3])
               x / GF(2)

            **1 ÷ 2 is 4.** Division asks which number you can multiply by 2 to get 1.
            Here, 2 × 4 = 8, which is 1 modulo 7.

         .. md-tab-item:: GF(11)

            .. ipython:: python

               import galois
               GF = galois.GF(11)
               x = GF([1, 2, 3])
               x / GF(2)

            **1 ÷ 2 is 6.** The same calculation now uses arithmetic modulo 11.
            Since 2 × 6 = 12, the product reduces to 1.

         .. md-tab-item:: GF(2³)

            .. ipython:: python

               import galois
               GF = galois.GF(2**3)
               x = GF([1, 2, 3])
               x / GF(2)

            **The first entry is 5.** Here 2 and 5 label the elements α and α² + 1.
            They are inverses because α(α² + 1) = 1 in this field.

.. container:: galois-home-guide

   .. rubric:: How field arrays work
      :heading-level: 2

   In the example above, :func:`galois.GF` returns a **class**. Calling `GF([1, 2, 3])` creates a
   :class:`~galois.FieldArray`, a subclass of :class:`numpy.ndarray`. Indexing, slicing, and
   broadcasting work as usual. The class determines the rules for arithmetic, from division to matrix multiplication.

   You can construct a field with $p^m$ elements for any prime $p$ and positive integer $m$.
   Start with :doc:`prime fields <tutorials/intro-to-prime-fields>` to explore modular arithmetic,
   or learn how :doc:`extension fields <tutorials/intro-to-extension-fields>` use polynomials to represent elements.

.. _features:

.. rubric:: What can you compute?
   :heading-level: 2
   :class: galois-home-section

.. container:: galois-home-topics

   .. container:: galois-home-topic galois-matrix

      .. rubric:: Linear algebra
         :heading-level: 3

      Solve $A x = b$ with `np.linalg.solve(A, b)`, reduce matrices, and find bases for their null spaces.

      :doc:`Array arithmetic <basic-usage/array-arithmetic>`

   .. container:: galois-home-topic galois-polynomial

      .. rubric:: Polynomials
         :heading-level: 3

      Construct a :class:`~galois.Poly` over any finite field, evaluate it at an array of points, and factor it.

      :doc:`Polynomial arithmetic <basic-usage/poly-arithmetic>`

   .. container:: galois-home-topic galois-correction

      .. rubric:: Error correction
         :heading-level: 3

      Encode a message, introduce errors, and recover the original symbols with a block code.

      :class:`~galois.ReedSolomon` · :class:`~galois.BCH`

   .. container:: galois-home-topic galois-transforms

      .. rubric:: Transforms
         :heading-level: 3

      Compute a finite field Fourier transform with `np.fft.fft(x)` or a number-theoretic transform of integers.

      :func:`~galois.ntt` · :func:`~galois.intt`

   .. container:: galois-home-topic galois-sequences

      .. rubric:: Linear sequences
         :heading-level: 3

      Generate a sequence with a shift register or recover the shortest register that produces it.

      :class:`~galois.FLFSR` · :func:`~galois.berlekamp_massey`

   .. container:: galois-home-topic galois-factors

      .. rubric:: Number theory
         :heading-level: 3

      Generate primes, factor integers, and find primitive roots modulo an integer.

      :ref:`Number theory API <number-theory>`

.. container:: galois-home-guide

   .. rubric:: Performance
      :heading-level: 2

   For fields that fit in machine integers, :mod:`galois` uses Numba to compile arithmetic operations.
   The first call can include compilation time. For repeated calculations, :doc:`lookup tables <basic-usage/compilation-modes>`
   can speed up arithmetic at the cost of memory. Larger fields use Python's arbitrary-precision integers.

   Compare timings for :doc:`prime fields <performance/prime-fields>` and
   :doc:`binary extension fields <performance/binary-extension-fields>`, or
   :doc:`run the benchmarks <performance/benchmarks>` on your machine.

   .. warning::

      The arithmetic algorithms are not constant-time. Their execution time can reveal information about
      their inputs. Do not use :mod:`galois` for production cryptography.

.. container:: galois-home-guide

   .. _roadmap:

   .. rubric:: Roadmap
      :heading-level: 2

   Planned areas of work include Galois rings, GPU support, and elliptic curves over finite fields.
   Visit the `GitHub repository <https://github.com/mhostetter/galois>`_ to follow development or
   :doc:`set up a local checkout <development/installation>`.

.. container:: galois-home-guide

   .. _acknowledgements:

   .. rubric:: Acknowledgements
      :heading-level: 2

   `NumPy <https://numpy.org/>`_ provides the array interface. `Numba <https://numba.pydata.org/>`_
   and `LLVM <https://llvm.org/>`_ compile the arithmetic operations.

   The library uses `Frank Lübeck’s Conway polynomials <http://www.math.rwth-aachen.de/~Frank.Luebeck/data/ConwayPol/index.html>`_,
   `Wolfram’s primitive polynomials <https://datarepository.wolframcloud.com/resources/Primitive-Polynomials/>`_,
   and `factorizations from the Cunningham Project <https://homes.cerias.purdue.edu/~ssw/cun/third/index.html>`_
   to speed up field construction. We use `SageMath <https://www.sagemath.org/>`_,
   `SymPy <https://www.sympy.org/en/index.html>`_, and `GNU Octave <https://www.gnu.org/software/octave/>`_
   to generate reference data for tests.

.. container:: galois-home-guide

   .. _citation:

   .. rubric:: Citation
      :heading-level: 2

   If you use :mod:`galois` in your research, please cite the software.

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
   :caption: Basic Usage
   :hidden:

   basic-usage/getting-started.rst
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

   release-notes/v0.5.md
   release-notes/v0.4.md
   release-notes/v0.3.md
   release-notes/v0.2.md
   release-notes/v0.1.md
   release-notes/v0.0.md
   release-notes/versioning.rst
   release-notes/unreleased.md

.. toctree::
   :caption: Index
   :hidden:

   genindex
