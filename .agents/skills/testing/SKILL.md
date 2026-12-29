---
name: testing
description: Use after a code change, before a push, after a rebase, before a long measurement, when a check fails or takes long, and when you add a test.
---

# Testing oiu

`docs/technical/development.md` lists the commands under "Build, test and lint", and says which change needs which test. Read that section first. Most of the time goes to compiling, and only a small part to the tests, so one run less saves more than one test less.

## Which checks, and when

| Moment | Run |
|---|---|
| While you work | `make lint` and the tests of the changed part |
| Before a commit | Nothing by hand: the hook runs `make lint` and `make test`, or only `make check-docs` for Markdown files |
| Before you push a pull request | The full list below, once, on the code that you push |
| After review fixes | The checks of the changed part |
| After a rebase that leaves the files the same (`git diff OLD NEW` prints nothing) | Nothing |
| After a rebase with other changes or small conflicts | `make lint` and the tests of the changed part |
| After a rebase where both sides changed the engine, the caches or the patches | The full list |

To run one suite, pass its name to `xcodebuild`, with the same settings as `make test`, because other settings compile all of MLX again:

```sh
xcodebuild -scheme oiu-Package -destination platform=macOS -derivedDataPath .build/xcode-tests -skipPackagePluginValidation -skipMacroValidation GCC_OPTIMIZATION_LEVEL=2 test -only-testing:OIUConfigTests
```

## The full list

Stop at the first failure, fix it, and continue from there:

```sh
make format
make PATCH_SET=required test  # only after a change in patches/ or in code that depends on the patch set
make vendor                   # puts the full patch set back
make docs                     # only after a change of a setting or a command; it also builds
make check
```

A change of only documentation needs `make check-docs` and nothing else.

## Order

1. Run the checks before a long measurement or a test with a real checkpoint, so that a merge does not wait for a benchmark.
2. Never compile while a measurement runs, because it changes the numbers.
3. Do not edit `Sources/`, `Tests/` or `vendor/`, and do not switch branches, while a build or a test runs. Prepare the next change in a worktree.
4. Run a long list as one background command with its output in a file. Then read that file: an exit code of 0 can come from the last command and hide an earlier failure.

## Adding a test

- Add a test for each bug that you fix.
- A test that cannot run must show up as skipped, with the reason in `.enabled(if:)`. A test that returns early counts as passed.
- Do not wait for a fixed time. Wait for the event, with a generous limit, because a busy Mac can pause any test.
- A change that can alter the model's output also needs the `correctness-checks` skill. A speed or memory claim needs the `benchmark` skill.

## Lessons from mistakes

Add a line after a mistake that can happen again in other work. Write the rule first and then the reason, in one or two sentences, without dates, pull requests or the story. Improve an existing line before you add one. When a script or a test can catch the mistake, build that, and remove the line.

- Run a new regression test on the old code first, and read the error. A test that fails for another reason, such as a wrong setting in the test itself, proves nothing about the fix.
- Compare the raw files of two runs that should differ, before you trust that both pass. Equal files mean that a switch did not work. In a script for `sh`, `NAME=1 some_function` keeps `NAME` set for all later commands, so call the program itself or use `env`.
- After you stop a script that started a server, check with `pgrep -lx 'oiu|oiud'` that the server is gone too. `oiu serve` runs on as `oiud`, so a search for `oiu` alone misses it.

## Reporting

Say which checks ran on which commit, and which ones you left out and why. Show the output of a failure.
