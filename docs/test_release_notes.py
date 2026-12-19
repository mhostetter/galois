"""Exercise the release workflow in an isolated Git checkout."""

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from docutils import nodes
from docutils.core import publish_doctree
from myst_parser.parsers.docutils_ import Parser

from scripts import prepare_release as news


class ReleaseNotesTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.changes = root / "changes"
        self.changes.mkdir()
        self.notes = root / "docs/release-notes"
        self.notes.mkdir(parents=True)
        self.index = root / "docs/index.rst"
        self.index.write_text("   release-notes/v0.5.md\n")
        self.page = self.notes / "v0.5.md"
        self.page.write_text("# v0.5\n\n## v0.5.0\n\nOld news.\n")
        for filename in ("pyproject.toml", "docs/_templates/news.md.jinja"):
            (root / filename).parent.mkdir(exist_ok=True)
            shutil.copy(news.ROOT / filename, root / filename)
        overrides = patch.multiple(news, ROOT=root, NOTES=self.notes)
        overrides.start()
        self.addCleanup(overrides.stop)
        news.git("init", "-q")
        news.git("config", "user.name", "Author")
        news.git("config", "user.email", "123+author@users.noreply.github.com")
        news.git("add", ".")
        news.git("commit", "-qm", "Initial release")
        news.git("tag", "v0.5.0")
        (self.changes / "123.fix.md").write_text("Fixed a bug.")
        (self.changes / "+migration.breaking.md").write_text("Changed.\n\n| A | B |\n|---|---|\n| a | b |")
        news.git("add", "changes")
        news.git("commit", "-qm", "Changes\n\nCo-authored-by: Helper <helper@example.org>")

    def test_patch(self):
        news.write_unreleased()
        preview = self.notes / "unreleased.md"
        text = preview.read_text()
        self.assertLess(text.index("### Breaking changes"), text.index("### Fixes"))
        self.assertIn("  | a | b |", text)
        self.assertIn("([#123](https://github.com/mhostetter/galois/issues/123))", text)
        original = self.page.read_text()
        news.prepare("v0.5.1")
        self.assertTrue(self.page.read_text().startswith(original + "\n## v0.5.1"))
        self.assertFalse(list(news.fragments()))
        self.assertIn("No changes yet.", preview.read_text())
        body = news.github_body("v0.5.1")
        self.assertIn("Fixed a bug.", body)
        self.assertIn("[@author]", body)
        self.assertIn("- Helper", body)
        self.assertNotIn("example.org", body)
        self.assertNotIn("Old news.", body)
        self.assertNotIn("Fixed a bug.", news.github_body("v0.5.0"))
        with self.assertRaises(ValueError):
            news.prepare("v0.5.1")

    def test_multiline_fragments_stay_in_one_bullet_each(self):
        (self.changes / "124.fix.md").write_text(
            "Changed behavior.\nWrapped line.\n\nSecond paragraph.\n\n"
            "- First step\n- Second step\n\n~~~python\nif ready:\n    run()\n~~~"
        )
        (self.changes / "125.fix.md").write_text("Migration.\n\n| Old | New |\n| --- | --- |\n| a | b |")
        news.git("add", "changes")
        news.git("commit", "-qm", "Add detailed fixes")
        news.write_unreleased()
        preview = (self.notes / "unreleased.md").read_text()
        news.prepare("v0.5.1")
        for text in (preview, self.page.read_text()):
            fixes = text.split("### Fixes\n", 1)[1].split("\n### ", 1)[0]
            self.assertIn(
                "- Changed behavior.\n  Wrapped line. ([#124](https://github.com/mhostetter/galois/issues/124))"
                "\n\n  Second paragraph.",
                fixes,
            )
            tree = publish_doctree(fixes, parser=Parser())
            self.assertEqual([type(child) for child in tree], [nodes.bullet_list])
            self.assertEqual(len(tree[0]), 3)
            items = {item[0].astext().split(".")[0]: item for item in tree[0]}
            detailed = items["Changed behavior"]
            self.assertEqual(detailed[1].astext(), "Second paragraph.")
            self.assertIsInstance(detailed[2], nodes.bullet_list)
            self.assertIsInstance(detailed[3], nodes.literal_block)
            self.assertEqual(detailed[3].astext().strip(), "if ready:\n    run()")
            self.assertIsInstance(items["Migration"][1], nodes.table)
            for item, number in [(detailed, 124), (items["Migration"], 125)]:
                self.assertTrue(item[0].astext().endswith(f" (#{number})"))
                self.assertEqual(len(list(item.findall(nodes.reference))), 1)

    def test_new_series(self):
        news.prepare("v0.6.0")
        self.assertIn("# v0.6\n\n## v0.6.0", (self.notes / "v0.6.md").read_text())
        self.assertTrue(self.index.read_text().startswith("   release-notes/v0.6.md\n"))

    def test_ignored_fragment_is_never_deleted(self):
        (news.ROOT / ".gitignore").write_text("changes/456.fix.md")
        path = self.changes / "456.fix.md"
        path.write_text("Local only.")
        with self.assertRaises(ValueError):
            news.prepare("v0.5.1")
        self.assertTrue(path.exists())

    def test_invalid_or_uncommitted(self):
        for name, content in [("123.typo.md", "Oops"), ("123.docs.md", " "), ("123.docs.md", "Draft")]:
            with self.subTest(name=name, content=content):
                path = self.changes / name
                path.write_text(content)
                with self.assertRaises(ValueError):
                    news.prepare("v0.5.1")
                self.assertTrue(path.exists())
                path.unlink()
