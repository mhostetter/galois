"""
Highlight the Python names used in the documentation's IPython sessions.
"""

import re

from ipython_pygments_lexers import IPyLexer
from pygments.token import Generic, Name

import galois

PUBLIC_CLASSES = {name for name, obj in vars(galois).items() if not name.startswith("_") and isinstance(obj, type)}


# Match only field and polynomial representations, including multiline arrays and
# the nested field in Poly(x^2 + 1, GF(2)). Leave ordinary printed text alone.
REPRESENTATION = re.compile(r"\b(?:GF|Poly)\((?:[^()]|GF\([^()]*\))*\)")
MATH_TOKEN = re.compile(r"(?P<Label>GF|Poly|order)|(?P<Number>\d+)|(?P<Symbol>α|x)")


def highlight_output(offset, value):
    """
    Keep output tokens distinct from input so the theme can use a quieter palette.
    """
    start = 0
    for representation in REPRESENTATION.finditer(value):
        for match in MATH_TOKEN.finditer(value, *representation.span()):
            if start < match.start():
                yield offset + start, Generic.Output, value[start : match.start()]
            yield offset + match.start(), getattr(Generic.Output, match.lastgroup), match.group()
            start = match.end()
    if start < len(value):
        yield offset + start, Generic.Output, value[start:]


class GaloisIPythonLexer(IPyLexer):
    """
    Refine plain names while preserving IPython's prompts, strings, comments, and tracebacks.
    """

    def get_tokens_unprocessed(self, text):
        tokens = list(super().get_tokens_unprocessed(text))
        for i, (offset, token, value) in enumerate(tokens):
            if token is Generic.Output:
                yield from highlight_output(offset, value)
                continue
            if token is Name:
                # GF is a factory, and examples conventionally bind its result to GF, GF3, etc.
                if value == "GF" and i >= 2 and tokens[i - 2][2] == "galois" and tokens[i - 1][2] == ".":
                    token = Name.Function
                elif value in PUBLIC_CLASSES or re.fullmatch(r"GF[0-9]*", value):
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
