# Release acceptance

The first public release is `v0.1.0`. The version command, the packaging, the release notes, the Homebrew formula and the release workflow exist already ([releases](../technical/development.md#continuous-integration-and-releases)). This plan holds the remaining steps. `uio` can be released first, because it does not need oiu.

No [open check](remaining-checks.md), feature plan or investigation blocks the release. HTTPS from a second device works, and the Qwen4 correctness and memory checks are done.

## 1. Get CI to pass

The repository and `RedKenrok/homebrew-tap` are public, and a security report can be filed privately. GitHub starts CI now, but a macOS runner can take more than 15 minutes, and GitHub then cancels the job. Start it again in that case.

If the runners stay unavailable, `make check` on a Mac takes the place of CI, and the release is made by hand with `make package` and `gh release create`. Such a release has no build attestation, and the tap needs a manual update.

**Accepted when:** CI passes on `main`.

## 2. Publish and check v0.1.0-rc.1

Push the tag only when explicitly authorised, and follow the `release` skill in `.agents/skills/`. A prerelease never reaches the tap. Check that:

- the prerelease holds the archive, its manifest, `SHA256SUMS`, `oiu.rb` and the notes, and the tap is unchanged;
- the formula job passes, and `gh attestation verify` accepts the archive;
- the archive works on a Mac without Xcode, the Metal toolchain or a checkout, including the quarantine step in [getting started](../getting-started.md) after a browser download.

Then follow [getting started](../getting-started.md) on that Mac:

- `oiu install` starts the daemon on the first request, and the daemon exits when it is idle;
- `uio` finds oiu through its discovery file and finishes a small task with tool calls;
- a second `oiu install` replaces the running program, as the formula's caveat describes;
- `oiu uninstall` removes the LaunchAgent.

**Accepted when:** a clean Mac completes these steps without help. Fix every failure on `main` and publish a new candidate.

## 3. Publish v0.1.0

Push the final tag on the accepted commit. Check that:

- the tap holds `Formula/oiu.rb`;
- `brew install RedKenrok/tap/oiu` installs the program, the completions, the man page and the documentation;
- `brew test oiu` passes, and `oiu` finds its Metal shaders when it serves a model.

Never move or delete a published final tag. Publish corrections as a new patch release.

**Accepted when:** a new user can install oiu with Homebrew, serve a model and remove oiu again by following the guide.

## 4. Work after the release

Stop committing directly to `main`. Work on a branch, run the local checks, and merge finished work, so that CI runs once per merge.
