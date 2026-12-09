"""Validate the release-note choice and fragments changed by one pull request."""

import json
import re
import subprocess
import sys
from pathlib import Path

CATEGORIES = {"breaking", "feature", "fix", "performance", "doc"}
DECISIONS = {
    "Added a release-note fragment",
    "Not user-facing (no release note needed)",
}
FRAGMENT_NAME = re.compile(r"(?P<number>[1-9]\d*)\.(?P<category>[a-z]+)(?:\.(?P<part>[1-9]\d*))?\.md$")


def validate_decision(pr_number, body, changed_paths, root):
    checkbox_lines = re.findall(
        r"(?m)^\s*-\s+\[([ xX])\]\s+(.+?)\s*$",
        body or "",
    )
    decisions = [(checked.lower() == "x", label) for checked, label in checkbox_lines if label in DECISIONS]
    labels = [label for _, label in decisions]
    if len(decisions) != 2 or set(labels) != DECISIONS:
        raise ValueError("Include both release-note checkboxes from the PR template.")

    selected = [label for checked, label in decisions if checked]
    if len(selected) != 1:
        raise ValueError("Select exactly one release-note checkbox.")

    changed_fragments = []
    for changed_path in changed_paths:
        path = Path(changed_path)
        if path.parts[:2] != ("release-notes", "fragments"):
            continue
        if len(path.parts) != 3:
            raise ValueError(f"Fragments must be files directly under release-notes/fragments/: {path}")
        if path.name.lower() == "readme.md":
            continue
        match = FRAGMENT_NAME.fullmatch(path.name)
        if match is None or match.group("category") not in CATEGORIES:
            raise ValueError(f"Invalid release-note fragment name: {path.as_posix()}")
        if int(match.group("number")) != int(pr_number):
            raise ValueError(f"{path.name} belongs to PR #{match.group('number')}, not PR #{pr_number}.")
        content_path = Path(root) / path
        if content_path.exists():
            if not content_path.read_text(encoding="utf-8").strip():
                raise ValueError(f"Release-note fragment is empty: {path.as_posix()}")
            changed_fragments.append(path)

    if selected[0] == "Added a release-note fragment" and not changed_fragments:
        raise ValueError(
            f"Add a non-empty fragment named {pr_number}.<category>.md in "
            "release-notes/fragments/ (multiple fragments are supported)."
        )
    if selected[0] == "Not user-facing (no release note needed)" and changed_fragments:
        raise ValueError("A PR with a changed release-note fragment must select the fragment option.")
    return selected[0] == "Added a release-note fragment"


def changed_paths(root, base_sha, head_sha):
    merge_base = subprocess.check_output(
        ["git", "merge-base", base_sha, head_sha],
        cwd=root,
        text=True,
    ).strip()
    output = subprocess.check_output(
        ["git", "diff", "--name-only", "--diff-filter=ACMRT", merge_base, head_sha],
        cwd=root,
        text=True,
    )
    return [path for path in output.splitlines() if path]


def materialize_changed_fragments(root, head_sha, paths):
    for changed_path in paths:
        path = Path(changed_path)
        if path.parts[:2] != ("release-notes", "fragments") or len(path.parts) != 3:
            continue
        if path.name.lower() == "readme.md":
            continue
        exists = subprocess.run(
            ["git", "cat-file", "-e", f"{head_sha}:{path.as_posix()}"],
            cwd=root,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if exists.returncode:
            continue
        content = subprocess.check_output(
            ["git", "show", f"{head_sha}:{path.as_posix()}"],
            cwd=root,
        )
        destination = Path(root) / path
        if destination.is_symlink():
            destination.unlink()
        destination.write_bytes(content)


def main(event_path):
    event = json.loads(Path(event_path).read_text(encoding="utf-8"))
    pull_request = event["pull_request"]
    root = Path(__file__).resolve().parent.parent
    head_sha = pull_request["head"]["sha"]
    paths = changed_paths(root, pull_request["base"]["sha"], head_sha)
    materialize_changed_fragments(root, head_sha, paths)
    has_fragment = validate_decision(
        pull_request["number"],
        pull_request.get("body", ""),
        paths,
        root,
    )
    if has_fragment:
        subprocess.run(
            [
                "towncrier",
                "build",
                "--draft",
                "--version",
                "Unreleased",
                "--date",
                "",
            ],
            cwd=root,
            check=True,
        )


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except (KeyError, OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Release-note validation failed: {error}", file=sys.stderr)
        sys.exit(1)
