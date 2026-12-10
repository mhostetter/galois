import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts import release_notes as notes


class ReleaseNotesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.fragments = self.root / notes.FRAGMENTS
        self.fragments.mkdir(parents=True)
        self.docs = self.root / notes.NOTES
        self.docs.mkdir(parents=True)
        (self.root / "docs/index.rst").write_text(
            "Release notes\n\n   release-notes/unreleased.md\n   release-notes/v0.4.md\n", encoding="utf-8"
        )

    def fragment(self, name, content):
        (self.fragments / name).write_text(content, encoding="utf-8")

    def git(self, *args):
        return subprocess.check_output(
            ["git", "-c", "commit.gpgsign=false", *args], cwd=self.root, text=True, stderr=subprocess.PIPE
        ).strip()

    def test_render_and_validate(self):
        self.fragment("12.fix.md", "Fix a bug.\nMore detail.")
        self.fragment("12.contributor.md", "- [@alice](https://github.com/alice)")
        self.fragment("13.contributor.md", "- [@alice](https://github.com/alice)")
        result = notes.unreleased(self.root)
        self.assertIn("### Fixes\n\n- Fix a bug.\n  More detail. ([#12]", result)
        self.assertEqual(result.count("- [@alice]"), 1)
        self.fragment("bad.md", "text")
        with self.assertRaisesRegex(ValueError, "Invalid fragment"):
            notes.read_fragments(self.root)

    def test_invalid_fragment_contents(self):
        for content in ("", "- already a list", "# heading"):
            self.fragment("12.fix.md", content)
            with self.assertRaises(ValueError):
                notes.read_fragments(self.root)
        (self.fragments / "12.fix.md").unlink()
        self.fragment("12.contributor.md", "Not a list item")
        with self.assertRaisesRegex(ValueError, "Contributor fragment"):
            notes.read_fragments(self.root)

    def test_prepare_extract_and_reject_duplicate(self):
        target = self.docs / "v0.4.md"
        target.write_text("# v0.4\n\n## v0.4.9\n\nOld.\n", encoding="utf-8")
        self.fragment("12.feature.md", "New feature.")
        self.fragment("13.fix.md", "Bug fix.")
        notes.prepare(self.root, "v0.4.10", "2026-12-08")
        section = notes.release_section(self.root, "v0.4.10")
        self.assertIn("*Released December 8, 2026*", section)
        self.assertIn("### Features", section)
        self.assertIn("### Fixes", section)
        self.assertNotIn("Old.", section)
        self.assertFalse(list(self.fragments.iterdir()))
        self.assertEqual(notes.release_section(self.root, "v0.4.9"), "## v0.4.9\n\nOld.\n")
        self.fragment("14.fix.md", "Another fix.")
        with self.assertRaisesRegex(ValueError, "already exists"):
            notes.prepare(self.root, "0.4.10", "2026-12-08")
        self.assertTrue((self.fragments / "14.fix.md").exists())

    def test_new_series_and_empty_fragments(self):
        self.fragment("12.breaking.md", "Breaking change.")
        notes.prepare(self.root, "1.0.0rc1", "2026-01-02")
        self.assertTrue((self.docs / "v1.0.md").exists())
        self.assertIn("## v1.0.0rc1", notes.release_section(self.root, "v1.0.0rc1"))
        index = (self.root / "docs/index.rst").read_text(encoding="utf-8")
        self.assertLess(index.index("release-notes/v1.0.md"), index.index("release-notes/v0.4.md"))
        self.fragments.rmdir()
        self.assertIn("No unreleased changes yet.", notes.unreleased(self.root))
        with self.assertRaisesRegex(ValueError, "No fragments"):
            notes.prepare(self.root, "1.0.1", "2026-01-02")

    def test_invalid_inputs_do_not_consume_fragments(self):
        self.fragment("12.fix.md", "A fix.")
        for version, date in [("v0.4", "2026-01-02"), ("v0.4.14", "not-a-date")]:
            with self.assertRaises(ValueError):
                notes.prepare(self.root, version, date)
        with self.assertRaises(FileNotFoundError):
            notes.release_section(self.root, "v0.4.14")
        self.assertTrue((self.fragments / "12.fix.md").exists())

    def test_pr_requires_own_change_or_explicit_opt_out(self):
        self.git("init", "-q")
        self.git("config", "user.email", "test@example.com")
        self.git("config", "user.name", "Test")
        self.fragment("11.fix.md", "Existing fix.")
        self.git("add", ".")
        self.git("commit", "-qm", "base")
        base = self.git("rev-parse", "HEAD")
        event = {"pull_request": {"number": 12, "base": {"sha": base}, "body": ""}}
        self.fragment("12.contributor.md", "- @alice")
        self.git("add", ".")
        self.git("commit", "-qm", "contributor")
        with self.assertRaisesRegex(ValueError, "Add a change fragment"):
            notes.check_pr(self.root, event)
        event["pull_request"]["body"] = "- [x] Not user-facing (no entry needed)"
        notes.check_pr(self.root, event)
        event["pull_request"]["body"] = ""
        self.fragment("12.fix.md", "A fix.")
        self.git("add", ".")
        self.git("commit", "-qm", "fix")
        notes.check_pr(self.root, event)
        self.fragment("oops.md", "bad")
        with self.assertRaisesRegex(ValueError, "Invalid fragment"):
            notes.check_pr(self.root, event)


if __name__ == "__main__":
    unittest.main()
