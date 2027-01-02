# Privacy

oiu runs local MLX models on your Mac and never sends prompts, answers, or telemetry to any external service.

## What stays on your Mac

- **Model loading.** oiu loads checkpoints from local folders only. It refuses to download models or files from the network at run time.
- **No prompt, image or answer logging.** Operational logs go to the macOS unified log (`os_log`, subsystem `local.oiu`) and, when running `oiu serve` by hand, to standard error. They record only timing, token counts, cache decisions, HTTP status codes, error codes and short random request IDs (`req=ID`). Prompt text, answer text, image bytes, tool call payloads and client-supplied strings are never written to logs.

## What is written to disk

Everything oiu writes for its own operation lives in `cache_directory` (`~/Library/Caches/oiu` by default) with directory permissions `0700` and file permissions `0600`, readable only by your user account:

- **Disk prompt cache (`prompts/`).** When `disk_cache` is above 0 (`"5GB"` by default), oiu stores token IDs and KV-cache tensors for recent conversations of at least 4,000 tokens, so that the next request or daemon start can reuse them. They stay until the space is needed or no model can use them any more, without an age limit. Token IDs decode straight back to the conversation text with the model's tokenizer, so treat `prompts/` as storing conversation text on disk. Set `disk_cache_encryption = true` to [encrypt them](#encryption-of-saved-conversations), set `disk_cache = 0` to disable disk persistence, or run `oiu cache clear` to remove cached files.
- **Daemon status (`daemon.json`).** Holds process state, memory usage, active model name, prompt token count and operational counters for `oiu status`. It contains no prompt or answer text.
- **Discovery file (`~/Library/Application Support/oiu/endpoint.json`).** Written with mode `0600` on `oiu install` and daemon startup, and removed on `oiu uninstall`. It holds only listener paths/URLs, supported API names and API key file paths (never the API key itself and never model names).
- **Recorded requests (`requests/`).** Written only when you explicitly enable `record_requests = true` for local replay and benchmarking. It is off by default. Recordings are automatically pruned after 7 days and capped at 1 GB (oldest first), reported by `oiu status` and `oiu cache list`, and removed by `oiu cache clear`.
- **Derived tokenizers (`tokenizers/`).** For checkpoints that ship `tiktoken.model` without `tokenizer.json`, oiu caches the derived `tokenizer.json` here (it contains only vocabulary data, never conversation content). `oiu cache list` counts it and `oiu cache clear` removes it.

## Encryption of saved conversations

`disk_cache_encryption = true` encrypts the disk prompt cache with a key that the Secure Enclave of your Mac protects. It is off by default.

| Situation | Protected |
| --- | --- |
| Someone copies the cache folder to another Mac or disk, or a sync or backup program does | Yes |
| Someone reads old data from free space on the SSD or from an APFS snapshot, on another Mac | Yes |
| The same on this Mac, after `oiu cache clear` | No. Clearing deletes the key file too, but a snapshot or free space can still hold it |
| The Mac is stolen while it is off | Yes. FileVault, the disk encryption of macOS, protects against this as well |
| Another program that runs as your user | No, because it can use the same key |
| An administrator of the running Mac | No |

Token counts, file sizes and times stay readable, and so do recorded requests (`requests/`). Data in free space from before you turned the encryption on is not protected.

## Access control

- **Local Unix socket.** Created with mode `0600` inside a `0700` directory so only your macOS user account can connect.
- **Optional HTTPS and plain HTTP listeners.** Off by default. When enabled, every request must carry the configured API key (`Authorization: Bearer KEY`, or `x-api-key: KEY` on Anthropic endpoints), checked on the request headers before reading the request body, using constant-time comparison. Plain HTTP listeners also refuse browser `Origin` headers with HTTP 403, and loopback plain HTTP listeners refuse non-loopback `Host` headers (DNS rebinding) with HTTP 403. See [Network and remote access](remote-access.md).
