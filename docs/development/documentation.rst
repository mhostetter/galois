Documentation
=============

The :mod:`galois` documentation is generated with `Sphinx <https://www.sphinx-doc.org/en/master/>`_ and the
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

Release notes
-------------

For each user-facing change, add a Markdown file in ``changes/``. Use an issue number
(``683.breaking.md``) or a unique description prefixed with ``+`` (``+lu-decompose.fix.md``).
Use separate fragments for changes in different categories. The supported suffixes, in display
order, are ``.breaking.md``, ``.feature.md``, ``.performance.md``, ``.change.md``, ``.fix.md``,
and ``.docs.md``. For internal work such as tests or CI, request the ``skip-news`` label.
Maintainers should create this label once under Issues on GitHub.

Write one entry without a heading or leading bullet. Towncrier adds the bullet and links numbered
issues at the end of the first paragraph. For example, ``changes/+lu-decompose.fix.md`` might contain

.. code-block:: markdown

   Fixed `FieldArray.lu_decompose()` raising `IndexError` for tall matrices.

Write additional paragraphs, lists, tables, and fenced code blocks as ordinary Markdown.
Start with a paragraph and leave a blank line between blocks. Towncrier adds two spaces to each nonblank continuation
line so the entire fragment stays inside one bullet. Only add indentation required by the
Markdown itself, such as indentation within a code example.

Use Python 3.11 or newer with the documentation requirements. Run ``towncrier build --draft --version unreleased``
from the repository root to preview the entries. Sphinx regenerates ``docs/release-notes/unreleased.md``
during the docs build. Never edit or commit that generated file.

Preparing a release
~~~~~~~~~~~~~~~~~~~

On a release branch from ``develop`` with tags and full history, commit all fragments first.
Run the following from the repository root, replacing the example version.

.. code-block:: console

   $ python scripts/prepare_release.py 0.5.1
   $ python scripts/prepare_release.py --github v0.5.1

The first command appends a section to ``v0.5.md`` and removes the consumed fragments.
For a new series it creates a page and adds it to the documentation index. Keep sections in ascending
order in the source. Sphinx displays the newest first. Review the UTC date, edit the prose, and
check suggested authors and co-authors since the previous tag. Add missing profile links manually.
The second command previews the GitHub draft from the edited section. Build the docs, then commit
the versioned notes, any index change, and fragment deletions together in the release PR to ``main``.
