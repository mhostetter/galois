"""Validate and print the release-note body for one GitHub release tag."""

import re
import sys
from pathlib import Path

TAG_PATTERN = re.compile(r"v\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?$")


def release_body(root, tag):
    if TAG_PATTERN.fullmatch(tag) is None:
        raise ValueError(f"Unsupported release tag: {tag}")
    path = Path(root) / f"docs/release-notes/{tag}.md"
    if not path.is_file():
        raise ValueError(f"Missing release-note file: {path.relative_to(root)}")
    content = path.read_text(encoding="utf-8")
    if content.startswith("---") or not content.strip():
        raise ValueError("Release notes are empty or contain Sphinx front matter.")
    if not content.startswith(f"# {tag}\n"):
        raise ValueError(f"The first heading in {path.name} must be '# {tag}'.")
    meaningful = [
        line.strip()
        for line in content.splitlines()[1:]
        if line.strip()
        and not line.startswith("#")
        and not line.startswith("*Released ")
        and "No historical release notes are available" not in line
    ]
    if not meaningful or not any(line.startswith("- ") for line in meaningful):
        raise ValueError(f"Release notes for {tag} contain no meaningful content.")
    return content


def main():
    try:
        print(release_body(Path(__file__).resolve().parent.parent, sys.argv[1]), end="")
    except (IndexError, OSError, ValueError) as error:
        print(f"Release preflight failed: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
