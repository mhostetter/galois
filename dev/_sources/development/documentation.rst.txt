Documentation
=============

The :obj:`galois` documentation is generated with `Sphinx <https://www.sphinx-doc.org/en/master/>`_ and the
`Sphinx Immaterial <https://jbms.github.io/sphinx-immaterial/>`_ theme.

Install
-------

The documentation dependencies are stored in `docs/requirements.txt`.

.. literalinclude:: ../requirements.txt
   :caption: docs/requirements.txt

From the repository root, install the documentation dependencies and the local package.

.. code-block:: console

   $ python3 -m pip install -r docs/requirements.txt
   $ python3 -m pip install -e .

Build the docs
--------------

The documentation is built by running the `sphinx-build` command.

.. code-block:: console

   $ sphinx-build -b dirhtml -v docs/ docs/build/

The HTML output is located in `docs/build/`. The home page is `docs/build/index.html`.

Serve the docs
--------------

Serve the output with Python's built-in HTTP server so directory URLs such as `/getting-started/` resolve correctly.

.. code-block:: console

   $ python3 -m http.server 8080 -d docs/build/

The documentation is accessible from a web browser at `http://localhost:8080/`.
