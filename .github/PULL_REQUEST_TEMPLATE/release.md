## Release PR (develop → main)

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

### Post-merge steps

- [ ] Tag `vX.Y.Z` on `main` and push tag
- [ ] Verify GitHub draft release created (automation)
- [ ] Review the generated GitHub release body and publish
- [ ] Verify docs published for `vX.Y.Z` and `latest` points to it
- [ ] Verify new version published to PyPI
