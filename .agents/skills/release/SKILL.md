---
name: release
description: Publish or retry an oiu release from this Mac with `make publish`. Use only when the user explicitly asks to release or retry a release; never tag or publish on your own initiative.
---

# Releasing oiu

`make publish` does the work. `docs/technical/development.md` describes it under "Releases". The first release has more steps, in `docs/plans/release-acceptance.md`.

## Before

1. Confirm the version with the user. Use `X.Y.Z`. Add `-rc.N` for a prerelease, which does not reach the Homebrew tap. A security fix gets a patch release.
2. Commit and push `main`. `m vendor/...` in the status is normal, because the patches are applied there.
3. When a change since the last release can alter the model's output, check that it passed on a real model (the `correctness-checks` skill).
4. Read the subjects of the commits since the previous release, because they become the notes: `git log --format='- %s' PREVIOUS_TAG..main`.
5. Stop other model programs first, because the checks run small models on the GPU.

## Release

```sh
make publish VERSION=X.Y.Z
```

Afterwards, check that the release page has the archive, its manifest, `SHA256SUMS`, `oiu.rb` and the notes. For a final version, also check the commit in `RedKenrok/homebrew-tap`.

## When it fails

- **Before the release exists.** Nothing is on GitHub. Fix the cause, commit, push, and run the same command again.
- **Only the tap update failed.** Run `make publish-tap VERSION=X.Y.Z`.
- **A prerelease is wrong.** Publish the next `-rc.N`.
- **A final release is wrong.** Never move or delete its tag, because users may have installed it. Release a new patch version.
