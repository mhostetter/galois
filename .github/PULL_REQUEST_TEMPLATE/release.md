## Release PR (develop or release/* → main)

### Version

- Target tag: `vX.Y.Z`
- Release type:
  - [ ] Patch (0.5.x)
  - [ ] Minor/Major (0.6.0)

### Release notes

- [ ] Ran `python scripts/prepare_release.py X.Y.Z` on the release branch
- [ ] Reviewed the appended notes, date, contributor links and fragment deletions
- [ ] Docs build looks good (dev + versioned)

### Checks

- [ ] CI is green on `develop`
- [ ] CI is green on this PR

### Merge into `main`

Choose **Create a merge commit** to preserve the history shared with `develop`.
Do not squash or rebase a release PR.

### Post-merge steps

- [ ] Tag `vX.Y.Z` on `main` and push tag
- [ ] Bring the release commit back into `develop`. Fast-forward if possible, otherwise open a `main` → `develop` PR with `skip-news` and use **Create a merge commit**.
- [ ] Verify GitHub draft release created (automation)
- [ ] Review the generated GitHub release body and publish
- [ ] Verify docs published for `vX.Y.Z` and `latest` points to it
- [ ] Verify new version published to PyPI
