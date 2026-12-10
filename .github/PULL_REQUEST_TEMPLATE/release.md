## Release PR (prepared release commit → main)

### Version

- Target tag: `vX.Y.Z`
- Release type:
  - [ ] Patch (0.4.x)
  - [ ] Minor/Major (0.5.0)

### Release notes

- [ ] Prepared and reviewed release notes on `develop` with `python scripts/release_notes.py prepare vX.Y.Z --date YYYY-MM-DD`
- [ ] Created this release branch at the prepared commit, excluding later changes on `develop`
- [ ] Docs build looks good (dev + versioned)

### Checks

- [ ] CI is green on `develop`
- [ ] CI is green on this PR

### Post-merge steps

- [ ] Tag `vX.Y.Z` on `main` and push tag
- [ ] Verify GitHub draft release contains the versioned notes and publish it
- [ ] Verify docs published for `vX.Y.Z` and `latest` points to it
- [ ] Verify new version published to PyPI
- [ ] Merge `main` back into `develop` if needed
