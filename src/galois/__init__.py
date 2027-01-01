"""
A performant NumPy extension for Galois fields and their applications.
"""
# isort: skip_file

try:
    from ._version import __version__, __version_tuple__
except ModuleNotFoundError:  # pragma: no cover
    import warnings

    __version__ = "0.0.0"
    __version_tuple__ = (0, 0, 0)
    warnings.warn(
        "An error occurred during package install where setuptools_scm failed to create a _version.py file."
        "Defaulting version to 0.0.0.",
        stacklevel=3,
    )


# Import class/functions from nested private modules
from ._domains import *
from ._polys import *  # Field metaclasses construct Poly during initialization.
from ._fields import *
from ._lfsrs import *
from ._codes import *

# Import class/functions from private modules
from ._math import *
from ._modular import *
from ._primitive_root import *
from ._ntt import *
from ._options import *
from ._polymorphic import *
from ._prime import *

# Import public modules
from . import typing
