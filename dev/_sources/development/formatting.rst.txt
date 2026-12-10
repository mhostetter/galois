Formatting
==========

The :obj:`galois` library uses `Ruff <https://docs.astral.sh/ruff/>`_ for static analysis, linting, and code
formatting.

Install
-------

Install the pinned Ruff version from the repository root. CI uses the same requirements file.

.. code-block:: console

   $ python3 -m pip install -r requirements-lint.txt

Configuration
-------------

The `ruff` configuration is provided in `pyproject.toml`.

.. literalinclude:: ../../pyproject.toml
   :caption: pyproject.toml
   :start-at: [tool.ruff]
   :end-before: [tool.pytest.ini_options]
   :language: toml

Run the linter
--------------

Run the Ruff linter manually from the command line.

.. code-block:: console

   $ python3 -m ruff check .

Run the formatter
-----------------

Check formatting without changing files. To apply formatting, omit `--check`.

.. code-block:: console

   $ python3 -m ruff format --check .

Pre-commit
----------

A `pre-commit` configuration file with various hooks is provided in `.pre-commit-config.yaml`.

.. literalinclude:: ../../.pre-commit-config.yaml
   :caption: .pre-commit-config.yaml
   :language: yaml

Install `pre-commit` and enable the hooks. The hook environments use Python 3.11, which must be available on your PATH.

.. code-block:: console

   $ python3 -m pip install pre-commit
   $ pre-commit install

Run `pre-commit` on all files.

.. code-block:: console

   $ pre-commit run --all-files

Disable `pre-commit` by uninstalling the pre-commit hooks.

.. code-block:: console

   $ pre-commit uninstall

Run from VS Code
----------------

Install the `Ruff extension <https://marketplace.visualstudio.com/items?itemName=charliermarsh.ruff>`_ for VS Code.
Included is a VS Code configuration file `.vscode/settings.json`.
The extension displays lint diagnostics while you edit and formats Python files on save.
Use the command-line checks to verify results with the repository's pinned Ruff version.
