# A performance table in the README

The project's README should show in one table how fast oiu is. The table compares oiu, oiu without its speed patches, and oMLX, on three models: Inkling-2-Mini-oQ4e-mtp, Qwen4-35B-A3B-oQ4e-mtp, and Qwen3.8-27B-OptiQ-4bit. Each model except Inkling 2 drafts with the MTP head that ships in its own checkpoint. For Qwen3.8 that is `optiq/mtp.safetensors`. oMLX cannot load that head, because it only looks for `mtp.*` weights in the main files, so its Qwen3.8 row runs without drafts ([performance](../technical/performance.md#qwen38-27b-on-the-mac-mini-m6-32-gb)). Say so below the table. The separate drafter `Qwen3.8-27B-MTP-4bit` is not part of the table: it only showed that another drafter works. A reader then sees what oiu gains, and where the gain comes from.

On Inkling 2, oiu drafts only with `mtp = true`, because the head makes decoding slower ([performance](../technical/performance.md#inkling-2-on-the-mac-mini-m6-32-gb)). So its row uses oiu's default, without drafts, and the text below the table says so. Record `iogpu.wired_limit_mb` in the setup.

## The table

One row per model and program. The columns:

- **Decode**, in tokens per second, on the story, paragraph and edit prompts that [performance](../technical/performance.md) already uses.
- **Prefill**, in tokens per second, for a prompt of about 21,000 tokens.
- **Agent turn**, the time to the first token of the second turn of the six-turn session in `Tests/Fixtures/qwen4-session/`. It shows what the turn cache saves.
- **Memory**, the footprint while a long prompt runs.

Below the table: the Mac, the date, the commits and versions, the settings (temperature 0, MTP on with the checkpoint's own head, and INT8 activation prefill off on oMLX), and a link to the full numbers in [performance](../technical/performance.md).

## The pitch

Above the table, one line says what no other local server does: no oiu process runs while nobody uses the model (launchd holds the socket), and the turn cache survives a restart through the SSD cache, so an agent resumes a long conversation right after a cold start. Check the current behaviour of Ollama, LM Studio and oMLX before writing it.

## Steps

### 1. Baseline patch set (`PATCH_SET=required`)

The `Makefile` already supports `make PATCH_SET=required build` (building into `.build/xcode-required` with `-DOIU_REQUIRED_PATCHES_ONLY`), which applies only `patches/mlx-swift-lm/required/` (and `patches/mlx/`) and leaves out all `patches/mlx-swift-lm/speed/` patches. Confirm this baseline choice before the first measurement.

### 2. One script for all three programs (done)

`comparisons/readme-bench.sh MODEL PROGRAM [RUNS]` runs `oiu`, `oiu-baseline` (`PATCH_SET=required`), or `omlx` on any checkpoint folder, sets `a8_prefill_enabled: false` for oMLX unless `OMLX_MODEL_SETTINGS` says otherwise (backing up and restoring `~/.omlx/` settings), restarts the server between runs, waits for exit before starting the next run, and writes JSON lines for decode (`story`, `paragraph`, `edit`), agent turn 2 TTFT (`1-change` -> `2-test`), cold ~21,000-token prefill, and `phys_footprint` to `comparisons/out/readme-bench/<MODEL>-<PROGRAM>.jsonl`. The temporary oMLX server gets a random API key, so the script needs no stored key.

### 3. Measure and write the table

Run all nine combinations on the Mac mini (M6, 32 GB) in one session, with the Mac idle and on power. Put the table in `README.md`, and record the full numbers and the setup in [performance](../technical/performance.md) (raw output stays local in the git-ignored `comparisons/out/` folder).

## Done when

- The README has the table, with the setup and a link to the full numbers in [performance](../technical/performance.md).
- `docs/technical/development.md` explains how to run the script again after a release.
