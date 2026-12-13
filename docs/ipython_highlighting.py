"""
Highlight the Python names used in the documentation's IPython sessions.
"""

import re

from ipython_pygments_lexers import IPyLexer
from pygments.token import Name

import galois

PUBLIC_CLASSES = {name for name, obj in vars(galois).items() if not name.startswith("_") and isinstance(obj, type)}


class GaloisIPythonLexer(IPyLexer):
    """
    Refine plain names while preserving IPython's prompts, strings, comments, and tracebacks.
    """

    def get_tokens_unprocessed(self, text):
        tokens = list(super().get_tokens_unprocessed(text))
        for i, (offset, token, value) in enumerate(tokens):
            if token is Name:
                # GF is a factory, and examples conventionally bind its result to GF, GF3, etc.
                if value in PUBLIC_CLASSES or re.fullmatch(r"GF[0-9]*", value):
                    token = Name.Class
                elif value in {"galois", "np", "numpy", "math"}:
                    token = Name.Namespace
                elif i + 1 < len(tokens) and tokens[i + 1][2] == "(":
                    token = Name.Function
                elif i and tokens[i - 1][2] == ".":
                    token = Name.Attribute
            yield offset, token, value


def setup(app):
    for alias in ("ipython", "ipython3"):
        app.add_lexer(alias, GaloisIPythonLexer)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
