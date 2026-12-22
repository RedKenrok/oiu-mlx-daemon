---
name: release
description: Cut, follow or retry an oiu release by pushing a version tag. Use only when the user explicitly asks to release, tag or retry a release; never tag or publish on your own initiative.
---

# Releasing oiu

The workflow `.github/workflows/release.yml` does the work. `docs/technical/development.md` describes it under "Continuous integration and releases". The first release has more steps, in `docs/plans/release-acceptance.md`.

## Before the tag

1. Confirm the version with the user. Use `vMAJOR.MINOR.PATCH`. Add `-rc.N` for a prerelease, which does not reach the Homebrew tap. A security fix gets a patch release.
2. Check that `main` is clean and pushed (`git fetch`, `git status -sb`). `m vendor/...` in the status is normal, because the patches are applied there. Check that CI passed on the last commit: `gh run list --branch main --workflow ci.yml --limit 1`.
3. Run `make check`. CI does not run the engine tests on tiny checkpoints or the fuzzing.
4. When a change since the last release can alter the model's output, check that it passed on a real model (the `correctness-checks` skill).
5. Try the packaging locally, so a packaging error does not cost a tag:

   ```sh
   make build VERSION=X.Y.Z REVISION="$(git rev-parse HEAD)"
   make smoke
   make package VERSION=X.Y.Z REVISION="$(git rev-parse HEAD)" BASE_URL=https://github.com/RedKenrok/oiu-mlx-daemon/releases/download/vX.Y.Z
   (cd dist && shasum -a 256 -c SHA256SUMS)
   ```

6. Read the notes. They list the subject of every commit since the previous tag, so a tag that does not exist yet needs a look at `git log --format='- %s' PREVIOUS_TAG..main`.

## Release

```sh
git tag vX.Y.Z main
git push origin vX.Y.Z
gh run watch "$(gh run list --workflow release.yml --limit 1 --json databaseId --jq '.[0].databaseId')"
```

Afterwards, check that the release page has the archive, its manifest, `SHA256SUMS`, `oiu.rb` and the notes. For a final version, also check the commit in `RedKenrok/homebrew-tap`.

## When a job fails

- **Only the formula check or the tap update failed.** Fix the cause, then run `gh workflow run release.yml -f tag=vX.Y.Z`. This repeats those two jobs from the published release, without a new build.
- **The build or the publish step failed, or a prerelease is wrong.** Ask the user before deleting anything. Then run `gh release delete vX.Y.Z --cleanup-tag` when a release exists, or `git push origin :refs/tags/vX.Y.Z` when only the tag exists, and `git tag -d vX.Y.Z`. Fix the cause on `main` and tag again.
- **A final release is wrong.** Never move or delete its tag, because users may have installed it. Release a new patch version.
- **GitHub does not start the jobs.** Ask the user whether to release by hand with the packaging commands above and `gh release create`. Such a release has no build attestation, and the tap needs a manual update.
