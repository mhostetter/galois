"""Render Towncrier fragments for Sphinx and prepare curated release notes."""

import argparse
import re
import subprocess
import sys
from datetime import datetime, timezone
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


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, encoding="utf-8").strip()


def contributors():
    """Suggest authors since the last reachable release without publishing emails."""
    previous = git("describe", "--tags", "--abbrev=0", "--match", "v[0-9]*.[0-9]*.[0-9]*")
    authors = git(
        "log", "--no-merges", "--format=%aN <%aE>%n%(trailers:key=Co-authored-by,valueonly)", f"{previous}..HEAD"
    )
    profiles = {}
    for page in NOTES.glob("v*.md"):
        for name, login in re.findall(
            r"^- (.+?) \(\[@([\w-]+)\]\(https://github.com/", page.read_text(encoding="utf-8"), re.M
        ):
            profiles[login.casefold()] = profiles[name.casefold()] = (name, login)
    people = {}
    for line in authors.splitlines():
        if " <" not in line:
            continue
        name, email = line.rsplit(" <", 1)
        match = re.fullmatch(r"(?:\d+\+)?([\w-]+)@users.noreply.github.com>", email)
        if "[bot]" in name or "[bot]" in email:
            continue
        key = match[1] if match else name
        name, login = profiles.get(key.casefold(), (name, match[1] if match else None))
        link = f" ([@{login}](https://github.com/{login}))" if login else ""
        people[(login or name).casefold()] = f"- {name}{link}"
    return "\n".join(people.values())


def release_path(version):
    if not re.fullmatch(r"v\d+\.\d+\.\d+", version):
        raise ValueError("Expected a release version like v0.5.1")
    return NOTES / (version.rsplit(".", 1)[0] + ".md")


def github_body(version):
    page = release_path(version)
    sections = re.split(r"^## ", page.read_text(encoding="utf-8"), flags=re.M)
    matches = [s.partition("\n")[2].strip() for s in sections[1:] if s.partition("\n")[0] == version]
    if len(matches) != 1 or not matches[0]:
        raise ValueError(f"Expected one nonempty section for {version} in {page.name}")
    body = matches[0]
    url = f"https://mhostetter.github.io/galois/{version}/release-notes/{page.stem}/#{version.replace('.', '-')}"
    return f"{body}\n\n[Full release notes]({url})"


def prepare(version):
    page = release_path(version)
    series = page.stem
    index = NOTES.parent / "index.rst"
    navigation = index.read_text(encoding="utf-8")
    if page.exists():
        content = page.read_text(encoding="utf-8")
        patches = re.findall(rf"^## {re.escape(series)}\.(\d+)$", content, re.M)
        if patches and int(version.split(".")[-1]) <= max(map(int, patches)):
            raise ValueError(f"{version} must follow the existing releases in {page.name}")
    else:
        content = HEADER + f"# {series}"
        marker = re.search(r"^   release-notes/v\d+\.\d+\.md$", navigation, re.M)
        if not marker:
            raise ValueError("Missing release notes in docs/index.rst")
        navigation = navigation.replace(marker[0], f"   release-notes/{page.name}\n{marker[0]}", 1)

    paths = list(fragments())
    tracked = set(git("ls-files", "-z", "--", "changes").split("\0"))
    committed = paths and all(path.relative_to(ROOT).as_posix() in tracked for path in paths)
    if not committed or git("status", "--porcelain", "--", "changes", page, index):
        raise ValueError("Commit fragments and any pending release notes or index edits before preparing a release")
    body = draft()
    if not body:
        raise ValueError("Towncrier produced no entries")
    today = datetime.now(tz=timezone.utc).date()
    stamp = f"{today:%B} {today.day}, {today.year}"
    entry = f"## {version}\n\n*Released {stamp}*\n\n{body}\n\n### Contributors\n\n{contributors()}"
    if not page.exists():
        index.write_text(navigation, encoding="utf-8")
    page.write_text(f"{content.rstrip()}\n\n{entry.rstrip()}\n", encoding="utf-8")
    for path in paths:
        path.unlink()
    write_unreleased()
    print(f"Review the date, entries and contributors in {page.name}, then commit with the fragment deletions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("--github", action="store_true", help="Print finalized Markdown for a tagged release")
    args = parser.parse_args()
    tag = "v" + args.version.removeprefix("v")
    if args.github:
        print(github_body(tag))
    else:
        prepare(tag)
