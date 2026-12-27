# Remaining checks

Everything in this checklist is already implemented, documented, and covered by automated tests. Each item below holds only a check that still needs something: a Gemma checkpoint on the Mac mini (M6, 32 GB), an M1 to M4 Mac with enough memory for Qwen4, a Mac with Tailscale, or a second Wi-Fi network. As each item finishes, record its numbers in [performance](../technical/performance.md) (or [correctness](../technical/correctness.md) / [models and memory](../technical/models-and-memory.md)) and remove it from this checklist.

## 1. Gemma

- **Scaled pixel check on Gemma 4.** Compare scaled versus original pixels against `mlx_vlm`, as done for [Inkling 2](../technical/performance.md#image-answers-against-omlx).
- **Real Gemma 3 or Gemma 4 parity.** Compare rendered prompts token for token with Python `transformers`, run teacher forcing against `mlx-lm`, and record speed and memory in [performance](../technical/performance.md).
- **8-bit KV cache drift.** Run `TEST_RUNNER_OIU_TEST_MODEL=<dir> make test` on Gemma, and add the row to the table in [configuration](../reference/configuration.md#8-bit-kv-cache-kv_bits--8).

## 2. Request preparation at long context

- **Optional `OrderedJSON.parse` versus `yyjson` comparison.** A Qwen4 request of 112,915 tokens took 0.55 to 0.61 s to prepare. Measure how much of that is JSON parsing, and compare the two parsers only when it is a noticeable share.

## 3. Qwen4 with an 8-bit cache on M1 to M4

- **Speed of the `simdgroup_matrix` kernel.** Its 8-bit version (`speed/0022`) passes its tests on an M6, but its speed is not measured on M1 to M4. Time long prompts with `kv_bits` 8 and 16. This needs an older Mac with enough memory for the checkpoint.

## 4. `tailscale serve` and Wi-Fi switching

- **Check `tailscale serve`.** On a Mac running Tailscale, check whether `tailscale serve` forwards HTTPS directly to `unix:/path` (or only TCP), streams SSE without buffering, and wakes a LaunchAgent daemon on demand. If all three work, document it in [remote-access.md](../remote-access.md) and consider `oiu remote enable --tailscale-serve`.
- **Wi-Fi switch.** From a LAN device, verify that `oiu remote enable --lan --bonjour` keeps working after the Mac switches Wi-Fi networks, without reinstalling.
