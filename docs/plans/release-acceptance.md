# Release acceptance

`v0.1.0` is published as a GitHub Release and in the `RedKenrok/homebrew-tap` repository. `make publish` makes the next releases ([releases](../technical/development.md#releases)). Never move or delete a published final tag. Publish corrections as a new patch release.

## 1. Check the Homebrew installation

The release check installed and tested the formula from the local archive. Homebrew also accepts the published formula and downloads its archive with the right checksum. A real installation from the tap is still open. Follow the [getting started guide](../getting-started.md) and check that:

- Homebrew installs the program, the completions, the man page and the documentation;
- `brew test oiu` passes, and `oiu` finds its Metal shaders when it serves a model.

**Accepted when:** a new user can install oiu with Homebrew, use it and remove it again by following the guide.

## 2. Work after the release

Stop committing directly to `main`. Work on a branch, run the local checks, and merge finished work.
