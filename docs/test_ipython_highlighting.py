"""
Check the website lexer using the docs dependencies.
"""

from unittest import TestCase

from ipython_highlighting import GaloisIPythonLexer
from pygments.token import Comment, Generic, Name, String


class TestIPythonHighlighting(TestCase):
    def tokenize(self, source):
        tokens = list(GaloisIPythonLexer().get_tokens(source))
        self.assertEqual("".join(text for _, text in tokens), source)
        return tokens

    def test_inline_expression(self):
        expression = "np.linalg.solve(A, b)\n"
        inline = self.tokenize(expression)
        console = self.tokenize("In [1]: " + expression)
        self.assertEqual(inline, console[1:])
        self.assertIn((Name.Namespace, "np"), inline)
        self.assertIn((Name.Function, "solve"), inline)

    def test_python_names(self):
        tokens = self.tokenize(
            "In [1]: GF = galois.GF(3**5)\n"
            "In [2]: x = GF.Random(10); GF.primitive_element\n"
            "In [3]: np.array(x); galois.Poly(x)\n"
        )
        for module in ("galois", "np"):
            self.assertIn((Name.Namespace, module), tokens)
        self.assertIn((Name.Class, "GF"), tokens)
        self.assertIn((Name.Class, "Poly"), tokens)
        self.assertIn((Name.Function, "Random"), tokens)
        self.assertIn((Name.Attribute, "primitive_element"), tokens)
        self.assertIn((Name, "x"), tokens)

    def test_field_factory_and_returned_class(self):
        tokens = self.tokenize("In [1]: GF = galois.GF(7)\nIn [2]: GF([1, 2]); GF.Random(3)\n")
        self.assertEqual(
            [token for token, value in tokens if value == "GF"],
            [Name.Class, Name.Function, Name.Class, Name.Class],
        )

    def test_preserve_console_tokens(self):
        tokens = self.tokenize('In [1]: "GF"  # np.array(x)\nOut[1]: text\n')
        self.assertIn((Generic.Prompt, "In [1]: "), tokens)
        self.assertTrue(any(token in String and value == "GF" for token, value in tokens))
        self.assertIn((Comment.Single, "# np.array(x)"), tokens)
        self.assertIn((Generic.Output, "text\n"), tokens)

    def test_math_output(self):
        tokens = self.tokenize(
            "In [1]: x\nOut[1]:\nGF([[1, 0],\n    [α^12, 2α]], order=3^5)\nIn [2]: p\nOut[2]: Poly(x^2 + 1, GF(2))\n"
        )
        self.assertIn((Generic.Output.Label, "order"), tokens)
        self.assertIn((Generic.Output.Number, "12"), tokens)
        self.assertIn((Generic.Output.Symbol, "α"), tokens)
        self.assertIn((Generic.Output.Symbol, "x"), tokens)
        self.assertEqual(tokens.count((Generic.Output.Label, "GF")), 2)

    def test_printed_text(self):
        tokens = self.tokenize("In [1]: print(message)\n2 examples of order 3\n")
        self.assertIn((Generic.Output, "2 examples of order 3\n"), tokens)
