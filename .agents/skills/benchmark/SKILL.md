---
name: benchmark
description: Use before any run that measures the speed or memory of oiu, or compares it with oMLX or another build, and before you write a speed or memory number in the docs or a pull request.
---

# Measuring oiu

`docs/technical/development.md` describes the tools and the rules under "Comparison tools". Read that section first.

## Before

1. Check that no other model program runs. This prints nothing when the Mac is ready:
   ```sh
   pgrep -x oiu; pgrep -x oiud; pgrep -x oiu-compare; pgrep -fl 'omlx|mlx_lm'
   ```
   Stop only a program that you started. Ask the user about any other one. After `kill PID`, wait until `kill -0 PID` fails. A closed port does not mean that the process has freed its memory.
2. Note `uptime` and `sysctl vm.swapusage`, because other work makes the numbers unreliable.
3. Run `make build`. To compare two builds, keep a copy of the old products folder, and pass its program as `OIU_BINARY`.

## Run

```sh
comparisons/readme-bench.sh MODEL oiu|oiu-baseline|omlx [RUNS]
```

- `MODEL` is a folder name in `~/Code/_models`.
- The script starts and stops the servers itself. It gives oMLX a random API key, so never read `.env` and never ask for a key.
- Compare programs one after another, never at the same time. Set `OUT_FILE` for each build, because the default name does not tell two builds apart.
- Run a long measurement in the background, with its output in a file under `comparisons/out/`. Read that file to follow it, and check soon after the start that it really does something.
- For a new kind of measurement, extend a script in `comparisons/` instead of writing a temporary one.

## After

- Judge a run by comparing it with other runs. Do not reject it because of a limit that nobody asked for. Report gains and costs side by side, and let the user decide.
- Put the full results, also of settings that lost, in the pull request, with the setup (Mac, commits, versions). Raw output stays in `comparisons/out/`, without prompt or answer text.
- Update the documentation only where the advice changes. The gain of a patch goes into its note, and what a setting gains and costs goes into its section of `docs/reference/configuration.md`, both in relative terms.
- Do not change single cells of the table in `README.md`. Measure the whole table again with one build, or leave it.
- Check that every program that you started has exited.
