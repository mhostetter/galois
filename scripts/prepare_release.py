"""Prepare one versioned release-note file using Towncrier."""

import argparse
import datetime
import re
import shutil
import subprocess
import sys
from pathlib import Path

from packaging.version import InvalidVersion, Version

VERSION_PATTERN = re.compile(r"v?(\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?)$")
CONTRIBUTORS = re.compile(
    r"<!-- CONTRIBUTORS:START -->(.*?)<!-- CONTRIBUTORS:END -->",
    flags=re.DOTALL,
)


def normalize_version(value):
    match = VERSION_PATTERN.fullmatch(value)
    if match is None:
        raise ValueError("Use a supported version such as 0.4.14 or 0.5.0rc1.")
    try:
        version = Version(match.group(1))
    except InvalidVersion as error:
        raise ValueError(f"Invalid release version: {value}") from error
    return str(version)


def validate_version(value, tags, target_exists=False, allow_maintenance=False):
    version = normalize_version(value)
    if target_exists:
        raise ValueError(f"Release-note file already exists for v{version}.")
    parsed_tags = []
    for tag in tags:
        try:
            parsed_tags.append((Version(tag[1:] if tag.startswith("v") else tag), tag))
        except InvalidVersion:
            continue
    if any(tag == f"v{version}" for _, tag in parsed_tags):
        raise ValueError(f"Release tag v{version} already exists.")
    latest = max((candidate for candidate, _ in parsed_tags), default=None)
    parsed_version = Version(version)
    if latest is not None and parsed_version < latest:
        same_series = [candidate for candidate, _ in parsed_tags if candidate.release[:2] == parsed_version.release[:2]]
        if not allow_maintenance:
            raise ValueError(
                f"v{version} is older than the latest tag; use --allow-maintenance "
                "for an intentional maintenance release."
            )
        if not same_series:
            raise ValueError(f"No existing release series can be used to validate v{version}.")
        if parsed_version <= max(same_series):
            raise ValueError(f"v{version} is not newer than the existing release in its series.")
    return version


def _contributors(root):
    source = (root / "docs/release-notes/unreleased.md").read_text(encoding="utf-8")
    match = CONTRIBUTORS.search(source)
    if match is None:
        raise ValueError("Contributor section markers are missing from unreleased.md.")
    content = match.group(1).strip()
    if not content:
        return "", source
    content = re.sub(r"(?m)^### Contributors\s*", "", content).strip()
    return content, source


def _run(command, root, runner):
    return runner(command, cwd=root, check=True, capture_output=True, text=True)


def prepare_release(root, value, date=None, allow_maintenance=False, runner=subprocess.run):
    root = Path(root)
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True)
    if status.strip():
        raise ValueError("Release preparation requires a clean Git working tree.")

    release_date = date or datetime.datetime.now(datetime.timezone.utc).date().isoformat()
    try:
        release_date = datetime.date.fromisoformat(release_date).isoformat()
    except ValueError as error:
        raise ValueError("Release date must use YYYY-MM-DD.") from error

    version = normalize_version(value)
    target = root / f"docs/release-notes/v{version}.md"
    tags = subprocess.check_output(["git", "tag", "--list", "v*"], cwd=root, text=True).splitlines()
    version = validate_version(
        version,
        tags,
        target_exists=target.exists(),
        allow_maintenance=allow_maintenance,
    )
    executable = shutil.which("towncrier")
    if executable is None:
        raise ValueError("Towncrier is not installed; install the release tools with `pip install .[release]`.")

    preview = _run(
        [executable, "build", "--draft", "--version", version, "--date", release_date],
        root,
        runner,
    ).stdout
    if not re.search(r"(?m)^- ", preview):
        raise ValueError("Towncrier found no meaningful release-note fragments; no files were changed.")

    contributors, unreleased_source = _contributors(root)
    command = [executable, "build", "--yes", "--version", version, "--date", release_date]
    try:
        _run(command, root, runner)
        if not target.is_file() or f"# v{version}" not in target.read_text(encoding="utf-8"):
            raise ValueError("Towncrier did not create the expected versioned release-note page.")
        if contributors:
            with target.open("a", encoding="utf-8") as release_file:
                release_file.write("\n" + contributors + "\n")
        cleared_source = CONTRIBUTORS.sub(
            "<!-- CONTRIBUTORS:START -->\n\n<!-- CONTRIBUTORS:END -->",
            unreleased_source,
            count=1,
        )
        (root / "docs/release-notes/unreleased.md").write_text(cleared_source, encoding="utf-8")
    except Exception:
        subprocess.run(
            [
                "git",
                "restore",
                "--staged",
                "--worktree",
                "--",
                "release-notes/fragments",
                "docs/release-notes/unreleased.md",
            ],
            cwd=root,
            check=False,
        )
        if target.exists():
            target.unlink()
        raise
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="Release version (with or without the leading v)")
    parser.add_argument("--date", help="Release date in YYYY-MM-DD format (defaults to today)")
    parser.add_argument(
        "--allow-maintenance",
        action="store_true",
        help="Permit a version older than the latest tag when it advances its own major.minor series",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    try:
        target = prepare_release(
            root,
            args.version,
            args.date,
            allow_maintenance=args.allow_maintenance,
        )
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Release preparation failed: {error}", file=sys.stderr)
        sys.exit(1)
    print(f"Prepared {target.relative_to(root)}. Review and commit the generated changes.")


if __name__ == "__main__":
    main()
