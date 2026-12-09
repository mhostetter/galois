## Release PR (prepared release commit → main)

### Version

- Target tag: `vX.Y.Z` (prepared from a merged release-preparation commit on `develop`)

### Release notes

- [ ] Prepared notes with `python scripts/prepare_release.py X.Y.Z [--date YYYY-MM-DD]`
- [ ] Reviewed the generated `docs/release-notes/vX.Y.Z.md`, including contributor credits
- [ ] This branch starts at the release-preparation merge commit and excludes later `develop` commits
- [ ] Docs build looks good

### Checks

- [ ] CI is green on `develop`
- [ ] CI is green on this PR

### Post-merge steps

- [ ] Tag the release PR merge commit on `main` as `vX.Y.Z` and push the tag
- [ ] Review and publish the generated GitHub draft release
- [ ] Confirm the release-published workflow published the package to TestPyPI and PyPI
- [ ] Verify docs published for `vX.Y.Z` and `latest` points to it
- [ ] Merge `main` back into `develop` to synchronize the release merge
