"""Render Towncrier fragments for Sphinx and prepare curated release notes."""

import re
import subprocess
import sys
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[1]
NOTES = ROOT / "docs/release-notes"
HEADER = "---\ntocdepth: 2\n---\n\n"


def fragments():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["towncrier"]
    categories = {item["directory"] for item in config["type"]}
    for path in sorted((ROOT / config["directory"]).iterdir()):
        if path.name in config["ignore"]:
            continue
        match = re.fullmatch(r"([1-9]\d*|\+[\w-]+)\.([a-z]+)\.md", path.name)
        if not match or match[2] not in categories or path.is_symlink() or not path.is_file():
            raise ValueError(f"Invalid news fragment: {path.name}")
        if not path.read_text(encoding="utf-8").strip():
            raise ValueError(f"Empty news fragment: {path.name}")
        yield path


def draft():
    return subprocess.check_output(
        [sys.executable, "-m", "towncrier", "build", "--draft", "--version", "unreleased"],
        cwd=ROOT,
        encoding="utf-8",
    ).strip()


def write_unreleased():
    body = draft() if list(fragments()) else "No changes yet."
    page = HEADER + "# Unreleased\n\n## Changes currently on `develop`\n\n" + body + "\n"
    path = NOTES / "unreleased.md"
    if not path.exists() or path.read_text(encoding="utf-8") != page:
        path.write_text(page, encoding="utf-8")
