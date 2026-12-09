import hashlib
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.check_release_notes import changed_paths, validate_decision
from scripts.prepare_release import prepare_release, validate_version
from scripts.validate_release import release_body

ROOT = Path(__file__).resolve().parents[1]
HAS_FRAGMENT = "- [x] Added a release-note fragment\n- [ ] Not user-facing (no release note needed)"
NO_FRAGMENT = "- [ ] Added a release-note fragment\n- [x] Not user-facing (no release note needed)"


def git_commit(root, message):
    subprocess.run(
        [
            "git",
            "commit",
            "-qm",
            message,
            "-m",
            "Co-authored-by: copilot-swe-agent[bot] <198982749+Copilot@users.noreply.github.com>",
        ],
        cwd=root,
        check=True,
    )


class ReleaseNoteValidationTests(unittest.TestCase):
    def test_fragment_choice_accepts_multiple_categories_and_fragments(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fragments = root / "release-notes/fragments"
            fragments.mkdir(parents=True)
            names = [
                "123.breaking.md",
                "123.feature.1.md",
                "123.fix.md",
                "123.performance.md",
                "123.doc.md",
            ]
            for name in names:
                (fragments / name).write_text("A user-facing change.\n", encoding="utf-8")
            self.assertTrue(validate_decision(123, HAS_FRAGMENT, [f"release-notes/fragments/{n}" for n in names], root))

    def test_fragment_content_can_contain_multiline_markdown_and_code(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fragments = root / "release-notes/fragments"
            fragments.mkdir(parents=True)
            (fragments / "123.feature.md").write_text(
                "Add the new operation:\n\n```python\nfield.trace()\n```\n",
                encoding="utf-8",
            )
            self.assertTrue(validate_decision(123, HAS_FRAGMENT, ["release-notes/fragments/123.feature.md"], root))

    def test_empty_and_malformed_fragments_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fragments = root / "release-notes/fragments"
            fragments.mkdir(parents=True)
            empty = fragments / "123.fix.md"
            empty.write_text(" \n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "empty"):
                validate_decision(123, HAS_FRAGMENT, ["release-notes/fragments/123.fix.md"], root)
            (fragments / "123.unknown.md").write_text("Change.\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid release-note fragment name"):
                validate_decision(123, NO_FRAGMENT, ["release-notes/fragments/123.unknown.md"], root)

    def test_unrelated_pr_fragment_does_not_satisfy_requirement(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fragments = root / "release-notes/fragments"
            fragments.mkdir(parents=True)
            (fragments / "122.fix.md").write_text("Fix.\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "belongs to PR #122"):
                validate_decision(123, HAS_FRAGMENT, ["release-notes/fragments/122.fix.md"], root)

    def test_exactly_one_decision_is_required(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "exactly one"):
                validate_decision(123, HAS_FRAGMENT.replace("[ ] Not", "[x] Not"), [], temporary)
            with self.assertRaisesRegex(ValueError, "both release-note checkboxes"):
                validate_decision(123, "- [x] Added a release-note fragment", [], temporary)
            self.assertFalse(validate_decision(123, NO_FRAGMENT, [], temporary))

    def test_base_branch_advancing_does_not_count_its_fragment(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            subprocess.run(["git", "init", "-q", "-b", "develop"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
            subprocess.run(["git", "config", "commit.gpgsign", "false"], cwd=root, check=True)
            (root / "base.txt").write_text("base\n", encoding="utf-8")
            subprocess.run(["git", "add", "base.txt"], cwd=root, check=True)
            git_commit(root, "Base")
            base = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
            subprocess.run(["git", "switch", "-qc", "pull-request"], cwd=root, check=True)
            (root / "release-notes/fragments").mkdir(parents=True)
            (root / "release-notes/fragments/123.fix.md").write_text("PR change.\n", encoding="utf-8")
            subprocess.run(["git", "add", "release-notes"], cwd=root, check=True)
            git_commit(root, "PR change")
            head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
            subprocess.run(["git", "switch", "-q", "develop"], cwd=root, check=True)
            (root / "other.txt").write_text("unrelated base change\n", encoding="utf-8")
            subprocess.run(["git", "add", "other.txt"], cwd=root, check=True)
            git_commit(root, "Advanced base")
            advanced_base = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
            self.assertEqual(changed_paths(root, advanced_base, head), ["release-notes/fragments/123.fix.md"])
            self.assertNotEqual(base, advanced_base)


class ReleasePreparationTests(unittest.TestCase):
    def test_version_validation_and_maintenance_guard(self):
        self.assertEqual(validate_version("v0.5.0rc1", ["v0.4.13"]), "0.5.0rc1")
        with self.assertRaisesRegex(ValueError, "Invalid|supported version"):
            validate_version("0.4", ["v0.4.13"])
        with self.assertRaisesRegex(ValueError, "already exists"):
            validate_version("0.4.13", ["v0.4.13"])
        with self.assertRaisesRegex(ValueError, "older than the latest"):
            validate_version("0.4.14", ["v0.4.13", "v0.5.0"])
        self.assertEqual(
            validate_version("0.4.14", ["v0.4.13", "v0.5.0"], allow_maintenance=True),
            "0.4.14",
        )

    def test_preparation_consumes_fragments_and_carries_credits(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "release-notes/fragments").mkdir(parents=True)
            (root / "docs/release-notes").mkdir(parents=True)
            fragment = root / "release-notes/fragments/123.feature.md"
            fragment.write_text("Add the operation.\n", encoding="utf-8")
            unreleased = root / "docs/release-notes/unreleased.md"
            unreleased.write_text(
                "<!-- CONTRIBUTORS:START -->\n### Contributors\n\n- Example ([@example](https://github.com/example))\n"
                "<!-- CONTRIBUTORS:END -->\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
            subprocess.run(["git", "config", "commit.gpgsign", "false"], cwd=root, check=True)
            subprocess.run(["git", "add", "."], cwd=root, check=True)
            git_commit(root, "Initial release state")
            subprocess.run(["git", "tag", "v0.4.13"], cwd=root, check=True)

            def fake_towncrier(command, cwd, check, capture_output, text):
                version = command[command.index("--version") + 1]
                content = (
                    f"# v{version}\n\n*Released 2026-12-09*\n\n## Features\n\n"
                    "- Add the operation. ([#123](https://github.com/mhostetter/galois/pull/123))\n\n"
                    "## Contributors\n"
                )
                if "--draft" in command:
                    return subprocess.CompletedProcess(command, 0, stdout=content, stderr="")
                target = Path(cwd) / f"docs/release-notes/v{version}.md"
                target.write_text(content, encoding="utf-8")
                subprocess.run(
                    ["git", "rm", "release-notes/fragments/123.feature.md"],
                    cwd=cwd,
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
                return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

            with patch("scripts.prepare_release.shutil.which", return_value="/usr/bin/towncrier"):
                target = prepare_release(
                    root,
                    "0.4.14",
                    "2026-12-09",
                    runner=fake_towncrier,
                )
            self.assertIn("## Contributors", target.read_text(encoding="utf-8"))
            self.assertFalse(fragment.exists())
            self.assertNotIn("- Example", unreleased.read_text(encoding="utf-8"))

    @unittest.skipUnless(shutil.which("towncrier"), "Towncrier is not installed")
    def test_towncrier_to_release_page_to_github_body(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shutil.copy2(ROOT / "pyproject.toml", root / "pyproject.toml")
            (root / "release-notes").mkdir()
            shutil.copy2(ROOT / "release-notes/template.md", root / "release-notes/template.md")
            (root / "release-notes/fragments").mkdir()
            (root / "release-notes/fragments/123.feature.md").write_text(
                "Add the new operation:\n\n```python\nfield.trace()\n```\n",
                encoding="utf-8",
            )
            (root / "docs/release-notes").mkdir(parents=True)
            (root / "docs/release-notes/unreleased.md").write_text(
                "<!-- CONTRIBUTORS:START -->\n<!-- CONTRIBUTORS:END -->\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
            subprocess.run(["git", "config", "commit.gpgsign", "false"], cwd=root, check=True)
            subprocess.run(["git", "add", "."], cwd=root, check=True)
            git_commit(root, "Initial release state")
            subprocess.run(["git", "tag", "v0.4.13"], cwd=root, check=True)

            target = prepare_release(root, "0.4.14", "2026-12-09")
            body = release_body(root, "v0.4.14")
            self.assertEqual(target.read_text(encoding="utf-8"), body)
            self.assertIn("## Features", body)
            self.assertIn(
                "[#123](https://github.com/mhostetter/galois/pull/123)",
                body,
            )
            self.assertIn("field.trace()", body)
            self.assertIn("## Contributors", body)
            self.assertFalse((root / "release-notes/fragments/123.feature.md").exists())

    @unittest.skipUnless(shutil.which("towncrier"), "Towncrier is not installed")
    def test_empty_draft_renders_without_version_or_date(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shutil.copy2(ROOT / "pyproject.toml", root / "pyproject.toml")
            (root / "release-notes/fragments").mkdir(parents=True)
            shutil.copy2(ROOT / "release-notes/template.md", root / "release-notes/template.md")
            (root / "release-notes/fragments/README.md").write_text("Tracked directory.\n", encoding="utf-8")
            result = subprocess.run(
                [
                    shutil.which("towncrier"),
                    "build",
                    "--draft",
                    "--version",
                    "Unreleased",
                    "--date",
                    "",
                ],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("No unreleased changes.", result.stdout)
            self.assertNotIn("*Released", result.stdout)

    def test_invalid_input_does_not_modify_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            (root / "tracked").write_text("clean\n", encoding="utf-8")
            subprocess.run(["git", "add", "tracked"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
            subprocess.run(["git", "config", "commit.gpgsign", "false"], cwd=root, check=True)
            git_commit(root, "Initial")
            with self.assertRaises(ValueError):
                prepare_release(root, "not-a-version")
            self.assertEqual(subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True), "")


class ReleaseBodyTests(unittest.TestCase):
    def test_release_body_is_the_versioned_markdown(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            notes = root / "docs/release-notes/v0.4.14.md"
            notes.parent.mkdir(parents=True)
            contents = "# v0.4.14\n\n*Released 2026-12-09*\n\n## Fixes\n\n- Fix the operation.\n"
            notes.write_text(contents, encoding="utf-8")
            self.assertEqual(release_body(root, "v0.4.14"), contents)
            (root / "docs/release-notes/v0.4.13.md").write_text(
                contents.replace("# v0.4.14", "# v0.4.12", 1),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "first heading"):
                release_body(root, "v0.4.13")


class HistoricalMigrationTests(unittest.TestCase):
    def test_every_migrated_release_matches_its_migration_digest(self):
        manifest_path = ROOT / "docs/release-notes/migration-hashes.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for version, expected in manifest.items():
            contents = (ROOT / f"docs/release-notes/{version}.md").read_bytes()
            self.assertEqual(hashlib.sha256(contents).hexdigest(), expected, version)


if __name__ == "__main__":
    unittest.main()
