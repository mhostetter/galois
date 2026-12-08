#!/usr/bin/env python3
"""Validate, render, and prepare release notes from per-PR fragments."""

import argparse
import datetime
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRAGMENTS = Path("release-notes/fragments")
NOTES = Path("docs/release-notes")
CATEGORIES = {
    "breaking": "Breaking changes",
    "feature": "Features",
    "fix": "Fixes",
    "doc": "Documentation",
    "contributor": "Contributors",
}
NAME = re.compile(r"(?P<pr>[1-9]\d*)\.(?P<category>breaking|feature|fix|doc|contributor)(?:\.(?P<index>[1-9]\d*))?\.md")
VERSION = re.compile(r"v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)((?:a|b|rc)(?:0|[1-9]\d*))?")
OPT_OUT = re.compile(r"(?im)^\s*-\s*\[x\]\s*Not user-facing \(no entry needed\)\s*$")


def read_fragments(root):
    directory = root / FRAGMENTS
    fragments = []
    if not directory.exists():
        return fragments
    for path in sorted(directory.iterdir()):
        match = NAME.fullmatch(path.name)
        if not path.is_file() or not match:
            raise ValueError(f"Invalid fragment: {path}")
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError(f"Empty fragment: {path}")
        category = match["category"]
        if category == "contributor":
            if any(not line.startswith("- ") or not line[2:].strip() for line in text.splitlines()):
                raise ValueError(f"Contributor fragment must contain Markdown list items: {path}")
        elif text.startswith(("-", "*", "#")):
            raise ValueError(f"Write the note as text, not a list or heading: {path}")
        fragments.append((path, int(match["pr"]), category, text))
    return fragments


def render(fragments):
    sections = []
    for category, title in CATEGORIES.items():
        items = []
        seen = set()
        for _, pr, kind, text in fragments:
            if kind != category:
                continue
            if category == "contributor":
                for line in text.splitlines():
                    if line not in seen:
                        items.append(line)
                        seen.add(line)
            else:
                lines = text.splitlines()
                lines[-1] += f" ([#{pr}](https://github.com/mhostetter/galois/pull/{pr}))"
                items.append("- " + "\n  ".join(lines))
        if items:
            sections.append(f"### {title}\n\n" + "\n\n".join(items))
    return "\n\n".join(sections)


def unreleased(root=ROOT):
    content = render(read_fragments(root))
    return "---\ntocdepth: 2\n---\n\n# Unreleased\n\n## Changes currently on `develop`\n" + (
        "\n" + content + "\n" if content else "\nNo unreleased changes yet.\n"
    )


def parse_version(version):
    match = VERSION.fullmatch(version)
    if not match:
        raise ValueError(f"Expected a release version like v0.4.14, got {version!r}")
    return f"v{match[1]}.{match[2]}.{match[3]}{match[4] or ''}", f"v{match[1]}.{match[2]}"


def prepare(root, version, date):
    version, series = parse_version(version)
    release_date = datetime.date.fromisoformat(date)
    fragments = read_fragments(root)
    if not fragments:
        raise ValueError("No fragments to release")
    target = root / NOTES / f"{series}.md"
    index = root / "docs/index.rst"
    existing = target.read_text(encoding="utf-8") if target.exists() else f"---\ntocdepth: 2\n---\n\n# {series}\n"
    if re.search(rf"(?m)^## {re.escape(version)}\s*$", existing):
        raise ValueError(f"{version} already exists in {target}")
    rendered = render(fragments)
    if not any(kind != "contributor" for _, _, kind, _ in fragments):
        raise ValueError("A release needs at least one change fragment")
    date_text = f"{release_date.strftime('%B')} {release_date.day}, {release_date.year}"
    section = f"## {version}\n\n*Released {date_text}*\n\n{rendered}\n"
    if not target.exists():
        index_text = index.read_text(encoding="utf-8")
        marker = "   release-notes/unreleased.md\n"
        if index_text.count(marker) != 1:
            raise ValueError("Could not locate release notes navigation in docs/index.rst")
        index.write_text(index_text.replace(marker, marker + f"   release-notes/{series}.md\n"), encoding="utf-8")
    target.write_text(existing.rstrip() + "\n\n" + section, encoding="utf-8")
    for path, _, _, _ in fragments:
        path.unlink()


def release_section(root, version):
    version, series = parse_version(version)
    text = (root / NOTES / f"{series}.md").read_text(encoding="utf-8")
    matches = list(re.finditer(rf"(?m)^## {re.escape(version)}[ \t]*$", text))
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {version} section; found {len(matches)}")
    start = matches[0].start()
    following = re.search(r"(?m)^## \S", text[matches[0].end() :])
    end = matches[0].end() + following.start() if following else len(text)
    return text[start:end].strip() + "\n"


def check_pr(root, event):
    fragments = read_fragments(root)
    pr = event["pull_request"]
    number = int(pr["number"])
    changed = subprocess.check_output(
        ["git", "diff", "--name-only", "--diff-filter=AM", pr["base"]["sha"], "HEAD", "--", str(FRAGMENTS)],
        cwd=root,
        text=True,
    ).splitlines()
    relevant = {
        str(path.relative_to(root)) for path, owner, kind, _ in fragments if owner == number and kind != "contributor"
    }
    if not relevant.intersection(changed) and not OPT_OUT.search(pr.get("body") or ""):
        raise ValueError(
            f"Add a change fragment named for PR #{number}, or check 'Not user-facing (no entry needed)' in the PR body"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    commands.add_parser("check-pr").add_argument("event", type=Path)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("version")
    prepare_parser.add_argument("--date", required=True, help="release date, YYYY-MM-DD")
    commands.add_parser("extract").add_argument("version")
    args = parser.parse_args()
    try:
        if args.command == "check":
            read_fragments(ROOT)
        elif args.command == "check-pr":
            check_pr(ROOT, json.loads(args.event.read_text(encoding="utf-8")))
        elif args.command == "prepare":
            prepare(ROOT, args.version, args.date)
        else:
            print(release_section(ROOT, args.version), end="")
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"release notes: {error}\n")


if __name__ == "__main__":
    main()
