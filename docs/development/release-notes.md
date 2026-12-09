# Release notes and releases

Release notes are stored as independent files in `release-notes/fragments/`.
Towncrier renders them into the development documentation and consumes them
when a maintainer prepares an individual release page. Contributors do not
edit shared release-note pages.

## Contributor workflow

Add a fragment when the change affects users of `galois`; otherwise select
**Not user-facing (no release note needed)** in the PR description. The
available categories are:

| Fragment suffix | Category |
| --- | --- |
| `.breaking.md` | Breaking changes |
| `.feature.md` | Features |
| `.fix.md` | Fixes |
| `.performance.md` | Performance |
| `.doc.md` | Documentation |

Name each file `<PR number>.<category>.md`, for example `123.feature.md`.
When a PR contains separate changes, make multiple fragments and add a distinct
numeric suffix before `.md`, such as `123.feature.1.md` and
`123.feature.2.md`.
Fragments are plain Markdown descriptions: do not add a bullet, category
heading, or PR link. Keep the text concise and user-facing. Multiline Markdown
and fenced code blocks are supported.

Create a fragment using Towncrier's CLI:

```console
towncrier create 123.feature.md
```

Or create `release-notes/fragments/123.feature.md` manually with an editor.
Before a PR number exists, use a temporary filename and rename it after opening
the PR. To create a fragment with content in one command:

```console
towncrier create --content "Add support for the new operation." 123.feature.md
```

Preview the fragments and validate them locally:

```console
towncrier build --draft --version Unreleased --date ""
towncrier check --compare-with origin/develop
sphinx-build -b dirhtml docs/ docs/build/
```

The rendered development page uses Towncrier's template without changing
tracked source files. It refreshes during incremental Sphinx builds. Stable
versioned documentation omits the unreleased link.

## Maintainer workflow

### Prepare and review a release boundary

Start from an up-to-date `develop` branch with a clean worktree. Choose the
release version, then run:

```console
git switch develop
git pull --ff-only origin develop
git fetch --tags origin
python scripts/prepare_release.py 0.4.14 --date 2026-12-09
```

The date is optional. The command validates the version, release notes,
existing tags, and clean worktree before Towncrier consumes the fragments.
It refuses an existing release file or an older release unless
`--allow-maintenance` is explicitly supplied. The generated page remains
unstaged so it can be reviewed and edited. It also carries forward the existing
unreleased contributor list; see the attribution limitation below.

Build and review the docs and the generated Markdown, then commit the release
preparation on a short-lived branch and merge that PR into `develop`. That
merge commit is the release boundary. Contributors can continue merging work
to `develop`; those later changes and their fragments are not part of the
prepared snapshot.

Create the release branch at the preparation PR's merge commit, not at the
current tip of `develop`, then open the release PR to `main`:

```console
git fetch origin
git switch -c release/0.4.14 <release-preparation-merge-commit>
git push -u origin release/0.4.14
```

After review, merge the release PR. Tag its merge commit on `main`:

```console
git switch main
git pull --ff-only origin main
git tag -a v0.4.14 <release-pr-merge-commit> -m "Release v0.4.14"
git push origin v0.4.14
```

The tag workflow validates the tag, versioned notes, package version, and
documentation before creating a GitHub **draft** release from
`docs/release-notes/v0.4.14.md`. Documentation is built but not deployed yet.
Review and publish that draft; only then does the release-published workflow
publish the package to TestPyPI and PyPI, followed by deploying the release
documentation.
Re-running the tag workflow updates the same draft rather than creating a
second release.

Finally synchronize the release merge back into development and remove the
short-lived release branch:

```console
git switch develop
git pull --ff-only origin develop
git merge origin/main
git push origin develop
git branch -d release/0.4.14
git push origin --delete release/0.4.14
```

The tag is created only after the release PR is merged; never tag the moving
`develop` branch. This keeps the code and notes at the same release boundary
while preserving later development work.

For a maintenance release behind the current `develop` version, do not prepare
it from the moving development branch: that could consume fragments intended
for a later release. Start from the chosen `main` release boundary, cherry-pick
only the maintenance fixes and their fragments, then prepare the release with
`--allow-maintenance`:

```console
git fetch origin --tags
git switch -c release/0.4.14 origin/main
git cherry-pick <maintenance-fix-commit>
python scripts/prepare_release.py 0.4.14 --allow-maintenance
```

Review and merge that branch through the release PR to `main`, tag the merge
commit, publish it through the reviewed GitHub draft, and then merge `main`
back into `develop` as above.

### Contributor credits and recovery

The existing unreleased contributor credits are carried into the first
Towncrier release during migration. Towncrier does not derive GitHub usernames
or co-authors, and doing that reliably requires GitHub API queries and extra
identity rules. To keep ordinary builds credential-free, maintainers review
the PR contributors and edit the generated `## Contributors` section before
committing the release preparation. No separate contributor fragment is
required.

If preparation fails, the script restores tracked fragments and removes any
partially generated release page. If a later manual edit must be discarded,
inspect `git status` first and restore only the release page and fragments.
After a publication failure, rerun the failed release-published workflow; the
workflow checks existing package versions to avoid duplicate publication.
