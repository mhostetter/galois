# Release notes

User-facing changes are recorded as independent files in `release-notes/fragments/`, not by editing
`docs/release-notes/unreleased.md`. The development documentation renders the fragments on that page.

## Contributing a note

After opening a PR, add a UTF-8 Markdown file named `<PR number>.<type>.md`, for example
`1234.fix.md`. The allowed types are `breaking`, `feature`, `fix`, and `doc`. Write a concise,
user-facing description as plain Markdown text, without a list marker or heading; the renderer adds
the bullet and PR link. Use multiple files such as `1234.fix.1.md` and `1234.fix.2.md` if needed.
Before the PR number is assigned, use a temporary name and rename it after opening the PR.
Create the `release-notes/fragments/` directory if the preceding release consumed all fragments.

To add contributor credits, also add `<PR number>.contributor.md` with one Markdown list item per
person, for example `- Name ([@handle](https://github.com/handle))`. Credits are deduplicated when
rendered. Maintainers should review the final contributor list before release; it is not inferred
automatically. The migrated contributor list preserves the previous unreleased page and should be
reviewed for the next release.

For changes that do not need a user-facing note, check **Not user-facing (no entry needed)** in the
PR description. CI validates every fragment and requires either a changed note for that PR or this
explicit opt-out. Contributor-only fragments do not satisfy the note requirement. Validate locally
with `python scripts/release_notes.py check`.

## Preparing a release

1. On a branch based on `develop`, run
   `python scripts/release_notes.py prepare v0.4.14 --date 2026-12-08`, substituting the intended
   version and release date. This appends the grouped notes to the appropriate series page, adds a
   new series to the documentation navigation if necessary, and deletes the included fragments.
   The command refuses an existing version or a release without a change fragment.
2. Review and edit the versioned notes and contributor credits, build the docs, and merge the
   preparation PR into `develop`. Mark that PR as not user-facing in its description.
3. Create a release branch **at the merge commit of the preparation PR**, and open the release PR
   from that branch to `main`. Do not include later `develop` commits: their fragments belong to the
   next release. Resolve any intervening changes to `main` before tagging. Tag the release commit
   on `main` after merging; sync `main` back into `develop` if needed.
4. The tag workflow extracts the matching version section from the tagged series page into the
   GitHub draft release. Review and publish the draft; the workflow publishes the package separately.

Only the release-preparation PR edits the shared versioned page. If a change must be excluded from a
release, leave its fragment out of the preparation commit and ensure that commit does not include
the corresponding change.
