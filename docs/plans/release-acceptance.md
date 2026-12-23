# Release acceptance

The first public release is `v0.1.0`. `make publish` checks, builds and publishes a release from a Mac ([releases](../technical/development.md#releases)). This plan holds the remaining steps. `uio` can be released first, because it does not need oiu.

No [open check](remaining-checks.md), feature plan or investigation blocks the release. HTTPS from a second device works, and the Qwen4 correctness and memory checks are done.

## 1. Publish and check a release candidate

Publish only when explicitly authorised, and follow the `release` skill in `.agents/skills/`. The tag `v0.1.0-rc.1` was never published, so the first candidate is `v0.1.0-rc.2`. A prerelease never reaches the tap. Check that:

- the prerelease holds the archive, its manifest, `SHA256SUMS`, `oiu.rb` and the notes, and the tap is unchanged;
- the archive works on a Mac without Xcode, the Metal toolchain or a checkout, including the quarantine step in [getting started](../getting-started.md) after a browser download.

Then follow [getting started](../getting-started.md) on that Mac:

- `oiu install` starts the daemon on the first request, and the daemon exits when it is idle;
- `uio` finds oiu through its discovery file and finishes a small task with tool calls;
- a second `oiu install` replaces the running program, as the formula's caveat describes;
- `oiu uninstall` removes the LaunchAgent.

**Accepted when:** a clean Mac completes these steps without help. Fix every failure on `main` and publish a new candidate.

## 2. Publish v0.1.0

Run `make publish VERSION=0.1.0` on the accepted commit. Check that:

- the tap holds `Formula/oiu.rb`;
- `brew install RedKenrok/tap/oiu` installs the program, the completions, the man page and the documentation;
- `brew test oiu` passes, and `oiu` finds its Metal shaders when it serves a model.

Never move or delete a published final tag. Publish corrections as a new patch release.

**Accepted when:** a new user can install oiu with Homebrew, serve a model and remove oiu again by following the guide.

## 3. Work after the release

Stop committing directly to `main`. Work on a branch, run the local checks, and merge finished work.
